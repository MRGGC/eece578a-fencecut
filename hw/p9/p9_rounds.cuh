// P9 timing harness, the C++ side (hw/p9/README.md, sections 1, 3, 4): the spec file, the driver-API
// helpers, and the round loop that every C++ host of P9 shares (hw/p9/gemm_time.cu, the CUTLASS GEMM
// timer; hw/p9/toy_time.cu, the laptop spike). Host-only; needs <cuda.h> and links against libcuda.
//
// The measurement of one case (README section 1):
//   check before (one launch per variant on a reset output, compared)
//   -> warm-up (round-robin batches until warmup_s has passed; one `warmup` record)
//   -> rounds r = 0, 1, ...: a seeded shuffle of the variants; a primer batch of the round's first
//      variant (pos -1, primer true), then one batch per variant (pos 0, 1, ...); round 0 is recorded
//   -> stop after a whole round once `rounds` counted rounds (r >= 1) are done, or once
//      time_budget_s has passed since the case started
//   -> check after.
// A batch = L launches back to back on one stream between two events: `ms` is the elapsed time of
// the pair, `enqueue_ms` the host wall time from before the first launch call to after the last.
// Records are buffered and appended to the records file between rounds (at most every
// kFlushSeconds) and at the end, never inside a round. A `case` record always ends the case, also
// when it fails (ok false, error set).
#pragma once

#include <cuda.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace p9 {

struct Error : std::runtime_error {
    using std::runtime_error::runtime_error;
};

inline void cu_check(CUresult r, const char *what)
{
    if (r == CUDA_SUCCESS)
        return;
    const char *name = nullptr, *text = nullptr;
    cuGetErrorName(r, &name);
    cuGetErrorString(r, &text);
    throw Error(std::string(what) + ": " + (name ? name : "?") + " (" + (text ? text : "") + ")");
}

#define P9_CU(call) ::p9::cu_check((call), #call)

using Clock = std::chrono::steady_clock;

inline double seconds_since(Clock::time_point t0)
{
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

// ------------------------------------------------------------------------------------------ JSON

inline std::string jstr(const std::string &s)
{
    std::string o = "\"";
    for (unsigned char c : s) {
        switch (c) {
        case '"': o += "\\\""; break;
        case '\\': o += "\\\\"; break;
        case '\n': o += "\\n"; break;
        case '\r': o += "\\r"; break;
        case '\t': o += "\\t"; break;
        default:
            if (c < 0x20) {
                char b[8];
                snprintf(b, sizeof b, "\\u%04x", c);
                o += b;
            } else {
                o += char(c);
            }
        }
    }
    return o + "\"";
}

// A double as a JSON number with full precision (round-trips); null if not finite.
inline std::string jnum(double x)
{
    if (!std::isfinite(x))
        return "null";
    char b[40];
    for (int prec = 15; prec <= 17; prec++) {   // the shortest of %.15g..%.17g that reads back exactly
        snprintf(b, sizeof b, "%.*g", prec, x);
        if (strtod(b, nullptr) == x)
            break;
    }
    return b;
}

inline std::string jint(long long x) { return std::to_string(x); }
inline std::string jbool(bool x) { return x ? "true" : "false"; }

inline std::string jlist(const std::vector<std::string> &raw)
{
    std::string o = "[";
    for (size_t i = 0; i < raw.size(); i++)
        o += (i ? ", " : "") + raw[i];
    return o + "]";
}

inline std::string jints(const std::vector<long long> &v)
{
    std::vector<std::string> raw;
    for (long long x : v)
        raw.push_back(jint(x));
    return jlist(raw);
}

// A JSON object built in key order: add(key, raw JSON value).
struct Obj {
    std::string body;
    Obj &add(const std::string &key, const std::string &raw)
    {
        body += (body.empty() ? "" : ", ") + jstr(key) + ": " + raw;
        return *this;
    }
    std::string str() const { return "{" + body + "}"; }
};

// ------------------------------------------------------------------------------------------ spec

// README section 4: one `key value...` per line; `variant NAME EXPECT PATH|-` lines in order.
struct VariantSpec {
    std::string name, expect, path;   // path "-": built in (gemm: native)
    bool builtin() const { return path == "-"; }
};

struct Spec {
    std::map<std::string, std::string> kv;
    std::vector<VariantSpec> variants;
    std::string file;

    bool has(const std::string &k) const { return kv.count(k) != 0; }

    const std::string &get(const std::string &k) const
    {
        auto it = kv.find(k);
        if (it == kv.end())
            throw Error("spec " + file + ": missing key '" + k + "'");
        return it->second;
    }

    long long get_int(const std::string &k) const
    {
        const std::string &v = get(k);
        char *end = nullptr;
        long long x = strtoll(v.c_str(), &end, 10);
        if (v.empty() || *end)
            throw Error("spec: key '" + k + "' is not an integer: " + v);
        return x;
    }

    unsigned long long get_uint(const std::string &k) const
    {
        const std::string &v = get(k);
        char *end = nullptr;
        unsigned long long x = strtoull(v.c_str(), &end, 10);
        if (v.empty() || *end || v[0] == '-')
            throw Error("spec: key '" + k + "' is not an unsigned integer: " + v);
        return x;
    }

    double get_double(const std::string &k) const
    {
        const std::string &v = get(k);
        char *end = nullptr;
        double x = strtod(v.c_str(), &end);
        if (v.empty() || *end)
            throw Error("spec: key '" + k + "' is not a number: " + v);
        return x;
    }
};

inline Spec read_spec(const std::string &path)
{
    std::ifstream in(path);
    if (!in)
        throw Error("cannot open spec " + path);
    Spec s;
    s.file = path;
    std::string line;
    int no = 0;
    while (std::getline(in, line)) {
        no++;
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ' || line.back() == '\t'))
            line.pop_back();
        size_t a = line.find_first_not_of(" \t");
        if (a == std::string::npos || line[a] == '#')
            continue;
        line = line.substr(a);
        size_t sp = line.find_first_of(" \t");
        std::string key = line.substr(0, sp);
        std::string rest = sp == std::string::npos ? "" : line.substr(line.find_first_not_of(" \t", sp));
        if (key == "variant") {
            std::istringstream ws(rest);
            VariantSpec v;
            std::string extra;
            if (!(ws >> v.name >> v.expect >> v.path) || (ws >> extra))
                throw Error("spec " + path + ":" + std::to_string(no) + ": want 'variant NAME EXPECT PATH|-'");
            if (v.expect != "exact" && v.expect != "any")
                throw Error("spec: variant " + v.name + ": expect must be exact or any, not " + v.expect);
            for (auto &o : s.variants)
                if (o.name == v.name)
                    throw Error("spec: variant " + v.name + " twice");
            s.variants.push_back(v);
        } else {
            if (s.kv.count(key))
                throw Error("spec " + path + ":" + std::to_string(no) + ": key '" + key + "' twice");
            s.kv[key] = rest;
        }
    }
    if (s.variants.empty())
        throw Error("spec " + path + ": no variant");
    return s;
}

inline std::vector<char> read_file(const std::string &path)
{
    std::ifstream in(path, std::ios::binary);
    if (!in)
        throw Error("cannot open " + path);
    return std::vector<char>((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

// ------------------------------------------------------------------------------------------ CLI

struct Cli {
    std::string spec, records;
};

inline Cli parse_cli(int argc, char **argv)
{
    Cli c;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--spec" && i + 1 < argc)
            c.spec = argv[++i];
        else if (a == "--records" && i + 1 < argc)
            c.records = argv[++i];
        else
            throw Error("usage: " + std::string(argv[0]) + " --spec SPEC_FILE --records OUT_JSONL (bad argument '" +
                        a + "')");
    }
    if (c.spec.empty() || c.records.empty())
        throw Error("usage: " + std::string(argv[0]) + " --spec SPEC_FILE --records OUT_JSONL");
    return c;
}

// ------------------------------------------------------------------------------------------ driver helpers

inline std::string gpu_uuid(CUdevice dev)
{
    CUuuid u;
    P9_CU(cuDeviceGetUuid(&u, dev));
    const unsigned char *b = reinterpret_cast<const unsigned char *>(u.bytes);
    char s[64];
    snprintf(s, sizeof s, "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x", b[0], b[1], b[2],
             b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]);
    return s;
}

// The parameter list of a kernel: (offset, size) of each parameter, from cuFuncGetParamInfo.
inline std::vector<std::pair<size_t, size_t>> param_info(CUfunction f)
{
    std::vector<std::pair<size_t, size_t>> out;
    for (size_t i = 0; i < 64; i++) {
        size_t off = 0, size = 0;
        CUresult r = cuFuncGetParamInfo(f, i, &off, &size);
        if (r == CUDA_ERROR_INVALID_VALUE)
            break;
        cu_check(r, "cuFuncGetParamInfo");
        out.push_back({off, size});
    }
    return out;
}

// Fails unless the kernel takes exactly one parameter of `want` bytes (the by-value Params struct).
// The offset is not checked: ptxas may pad before an `.align 128` parameter so its constant-bank
// address is 128-aligned (coop_c1 sm_90a: offset 0x70, param area 0x770 = 0x70 + 1792; found by the
// P9 pilot on H100), and with kernelParams the driver copies each parameter to its own offset.
inline void require_one_param(CUfunction f, size_t want, const std::string &who)
{
    auto p = param_info(f);
    if (p.size() != 1 || p[0].second != want) {
        std::string got;
        for (auto &x : p)
            got += (got.empty() ? "" : ", ") + std::string("(offset ") + std::to_string(x.first) + ", size " +
                   std::to_string(x.second) + ")";
        throw Error(who + ": entry parameters [" + got + "] are not one parameter of sizeof(Params) = " +
                    std::to_string(want) + " bytes");
    }
}

// A kernel loaded from a cubin, launched with cuLaunchKernelEx: kernelParams = {params}.
struct Launch {
    unsigned grid[3] = {1, 1, 1}, block[3] = {1, 1, 1}, cluster[3] = {1, 1, 1};
    unsigned smem = 0;

    std::string json() const
    {
        return Obj()
            .add("grid", jints({grid[0], grid[1], grid[2]}))
            .add("block", jints({block[0], block[1], block[2]}))
            .add("cluster", jints({cluster[0], cluster[1], cluster[2]}))
            .add("smem", jint(smem))
            .str();
    }
    bool clustered() const { return cluster[0] * cluster[1] * cluster[2] > 1; }
};

struct ModuleKernel {
    CUmodule module = nullptr;
    CUfunction func = nullptr;
};

// Load `cubin` as its own module and get `entry`; check its parameter size; set the max dynamic
// shared memory (and, for a cluster launch, allow a non-portable cluster size, as CUTLASS's
// ClusterLauncher::init does for its kernel).
inline ModuleKernel load_kernel(const std::string &cubin, const std::string &entry, size_t params_bytes,
                                const Launch &launch, const std::string &who)
{
    std::vector<char> image = read_file(cubin);
    ModuleKernel k;
    cu_check(cuModuleLoadData(&k.module, image.data()), ("cuModuleLoadData(" + cubin + ")").c_str());
    cu_check(cuModuleGetFunction(&k.func, k.module, entry.c_str()), ("cuModuleGetFunction(" + who + ")").c_str());
    require_one_param(k.func, params_bytes, who);
    if (launch.smem >= (48u << 10))
        P9_CU(cuFuncSetAttribute(k.func, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, int(launch.smem)));
    if (launch.clustered())
        P9_CU(cuFuncSetAttribute(k.func, CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1));
    return k;
}

inline void launch_ex(CUfunction f, const Launch &l, CUstream s, void *params)
{
    CUlaunchConfig cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.gridDimX = l.grid[0];
    cfg.gridDimY = l.grid[1];
    cfg.gridDimZ = l.grid[2];
    cfg.blockDimX = l.block[0];
    cfg.blockDimY = l.block[1];
    cfg.blockDimZ = l.block[2];
    cfg.sharedMemBytes = l.smem;
    cfg.hStream = s;
    CUlaunchAttribute attr[1];
    memset(attr, 0, sizeof attr);
    if (l.clustered()) {   // only the cluster-2 configs: CUTLASS's ClusterLauncher sets this attribute alone
        attr[0].id = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
        attr[0].value.clusterDim.x = l.cluster[0];
        attr[0].value.clusterDim.y = l.cluster[1];
        attr[0].value.clusterDim.z = l.cluster[2];
        cfg.attrs = attr;
        cfg.numAttrs = 1;
    }
    void *kernel_params[] = {params};
    P9_CU(cuLaunchKernelEx(&cfg, f, kernel_params, nullptr));
}

// ------------------------------------------------------------------------------------------ order

// splitmix64: the harness's own generator for the seeded round order.
inline uint64_t splitmix64(uint64_t &x)
{
    uint64_t z = (x += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

inline uint64_t fnv1a64(const std::string &s)
{
    uint64_t h = 1469598103934665603ull;
    for (unsigned char c : s)
        h = (h ^ c) * 1099511628211ull;
    return h;
}

// The order of n variants in round r: Fisher-Yates driven by splitmix64 seeded with
// (order_seed, FNV-1a of the case name, r). Unbiased draws (rejection sampling).
inline std::vector<size_t> round_order(size_t n, uint64_t order_seed, const std::string &case_name, uint64_t r)
{
    uint64_t state = order_seed;
    state = splitmix64(state) ^ fnv1a64(case_name);
    state = splitmix64(state) ^ r;
    std::vector<size_t> v(n);
    for (size_t i = 0; i < n; i++)
        v[i] = i;
    for (size_t i = n; i > 1; i--) {
        uint64_t bound = i, limit = UINT64_MAX - UINT64_MAX % bound, x;
        do
            x = splitmix64(state);
        while (x >= limit);
        std::swap(v[i - 1], v[size_t(x % bound)]);
    }
    return v;
}

// ------------------------------------------------------------------------------------------ the case

struct Variant {
    std::string name, expect;
    std::function<void(CUstream)> launch;   // one launch, enqueued on the stream; throws on error
};

// What a check returns: the comparison's result and a JSON object for `detail`.
struct CheckResult {
    bool ok;
    std::string detail;
};

struct CaseInfo {
    std::string job, case_name, harness, kernel, arch, gpu_uuid;
    std::string shape;   // raw JSON list, e.g. [4096, 4096, 64]
    long long data_seed = 0;
    int L = 1;
    long long rounds = 1;
    double warmup_s = 0, time_budget_s = 0;
    uint64_t order_seed = 0;
    std::string launch;   // raw JSON object of the launch configuration ("null" until known)
};

constexpr double kFlushSeconds = 5.0;

class Case {
  public:
    // t0: when the case started (the time budget and t_s count from it).
    Case(CaseInfo info, std::string records_path, Clock::time_point t0)
        : info_(std::move(info)), path_(std::move(records_path)), t0_(t0)
    {
        if (info_.launch.empty())
            info_.launch = "null";
        if (info_.shape.empty())
            info_.shape = "[]";
    }

    CaseInfo &info() { return info_; }

    // Runs section 1 steps 2-7. `check(variant, stream)` resets the output, launches the variant once
    // and compares. Returns the process exit code: 0 ok, 2 an `exact` check failed, 1 an error. The
    // `case` record is always written.
    int run(std::vector<Variant> &variants, const std::function<CheckResult(Variant &, CUstream)> &check, CUstream s)
    {
        for (auto &v : variants)
            names_.push_back(v.name);
        try {
            if (info_.L < 1)
                throw Error("L must be >= 1");
            if (info_.rounds < 1)
                throw Error("rounds must be >= 1");
            P9_CU(cuEventCreate(&ev0_, CU_EVENT_DEFAULT));
            P9_CU(cuEventCreate(&ev1_, CU_EVENT_DEFAULT));
            do_checks(variants, check, s, "before");
            flush();
            warmup(variants, s);
            flush();
            rounds(variants, s);
            flush();
            do_checks(variants, check, s, "after");
        } catch (const std::exception &e) {
            error_ = e.what();
        }
        bool ok = error_.empty() && failed_exact_.empty();
        std::string err = error_;
        if (err.empty() && !failed_exact_.empty()) {
            err = "exact check failed:";
            for (auto &f : failed_exact_)
                err += " " + f;
        }
        case_record(ok, err);
        flush();
        return !error_.empty() ? 1 : (failed_exact_.empty() ? 0 : 2);
    }

    // For a host that fails before run() (bad spec, a cubin whose parameters do not match): writes
    // the records gathered so far and a failed `case` record.
    int fail(const std::string &error, const std::vector<std::string> &names = {})
    {
        if (names_.empty())
            names_ = names;
        error_ = error;
        case_record(false, error);
        flush();
        return 1;
    }

  private:
    CaseInfo info_;
    std::string path_;
    Clock::time_point t0_;
    CUevent ev0_ = nullptr, ev1_ = nullptr;
    std::vector<std::string> buf_, names_, failed_exact_;
    std::string error_, stopped_by_ = "error";
    long long rounds_done_ = 0;
    Clock::time_point last_flush_ = Clock::now();

    Obj head(const char *rec) const
    {
        return Obj().add("rec", jstr(rec)).add("job", jstr(info_.job)).add("case", jstr(info_.case_name));
    }

    void flush()
    {
        last_flush_ = Clock::now();
        if (buf_.empty())
            return;
        FILE *f = fopen(path_.c_str(), "a");
        if (!f)
            throw Error("cannot append to " + path_);
        for (auto &line : buf_)
            fprintf(f, "%s\n", line.c_str());
        if (fclose(f) != 0)
            throw Error("write failed: " + path_);
        buf_.clear();
    }

    void do_checks(std::vector<Variant> &variants, const std::function<CheckResult(Variant &, CUstream)> &check,
                   CUstream s, const char *phase)
    {
        for (auto &v : variants) {
            CheckResult r = check(v, s);
            if (!r.ok && v.expect == "exact")
                failed_exact_.push_back(v.name + "(" + phase + ")");
            buf_.push_back(head("check")
                               .add("variant", jstr(v.name))
                               .add("phase", jstr(phase))
                               .add("expect", jstr(v.expect))
                               .add("ok", jbool(r.ok))
                               .add("detail", r.detail.empty() ? "null" : r.detail)
                               .add("gpu_uuid", jstr(info_.gpu_uuid))
                               .str());
        }
    }

    // One batch: L launches between two events. Returns (ms, enqueue_ms).
    std::pair<double, double> batch(Variant &v, CUstream s)
    {
        P9_CU(cuEventRecord(ev0_, s));
        auto t = Clock::now();
        for (int i = 0; i < info_.L; i++)
            v.launch(s);
        double enqueue_ms = std::chrono::duration<double, std::milli>(Clock::now() - t).count();
        P9_CU(cuEventRecord(ev1_, s));
        P9_CU(cuEventSynchronize(ev1_));
        float ms = 0;
        P9_CU(cuEventElapsedTime(&ms, ev0_, ev1_));
        return {double(ms), enqueue_ms};
    }

    void warmup(std::vector<Variant> &variants, CUstream s)
    {
        auto t = Clock::now();
        long long batches = 0;
        do {
            for (auto &v : variants) {
                batch(v, s);
                batches++;
            }
        } while (seconds_since(t) < info_.warmup_s);
        buf_.push_back(head("warmup")
                           .add("seconds", jnum(seconds_since(t)))
                           .add("batches", jint(batches))
                           .add("gpu_uuid", jstr(info_.gpu_uuid))
                           .str());
    }

    void record_batch(const Variant &v, long long r, long long pos, bool primer, double t_s,
                      std::pair<double, double> t)
    {
        buf_.push_back(head("batch")
                           .add("harness", jstr(info_.harness))
                           .add("kernel", jstr(info_.kernel))
                           .add("arch", jstr(info_.arch))
                           .add("shape", info_.shape)
                           .add("data_seed", jint(info_.data_seed))
                           .add("variant", jstr(v.name))
                           .add("round", jint(r))
                           .add("pos", jint(pos))
                           .add("primer", jbool(primer))
                           .add("L", jint(info_.L))
                           .add("ms", jnum(t.first))
                           .add("enqueue_ms", jnum(t.second))
                           .add("gpu_uuid", jstr(info_.gpu_uuid))
                           .add("t_s", jnum(t_s))
                           .str());
    }

    void rounds(std::vector<Variant> &variants, CUstream s)
    {
        for (long long r = 0;; r++) {
            std::vector<size_t> order = round_order(variants.size(), info_.order_seed, info_.case_name, uint64_t(r));
            double t_s = seconds_since(t0_);
            record_batch(variants[order[0]], r, -1, true, t_s, batch(variants[order[0]], s));
            for (size_t p = 0; p < order.size(); p++) {
                t_s = seconds_since(t0_);
                record_batch(variants[order[p]], r, (long long)p, false, t_s, batch(variants[order[p]], s));
            }
            rounds_done_ = r;   // counted rounds (r >= 1) done
            if (r >= info_.rounds) {
                stopped_by_ = "rounds";
                return;
            }
            if (seconds_since(t0_) >= info_.time_budget_s) {
                stopped_by_ = "time_budget";
                return;
            }
            if (std::chrono::duration<double>(Clock::now() - last_flush_).count() >= kFlushSeconds)
                flush();   // between rounds only
        }
    }

    void case_record(bool ok, const std::string &err)
    {
        std::vector<std::string> names;
        for (auto &n : names_)
            names.push_back(jstr(n));
        buf_.push_back(head("case")
                           .add("harness", jstr(info_.harness))
                           .add("kernel", jstr(info_.kernel))
                           .add("arch", jstr(info_.arch))
                           .add("shape", info_.shape)
                           .add("data_seed", jint(info_.data_seed))
                           .add("L", jint(info_.L))
                           .add("rounds_done", jint(rounds_done_))
                           .add("stopped_by", jstr(stopped_by_))
                           .add("elapsed_s", jnum(seconds_since(t0_)))
                           .add("launch", info_.launch)
                           .add("variants", jlist(names))
                           .add("ok", jbool(ok))
                           .add("error", err.empty() ? "null" : jstr(err))
                           .add("gpu_uuid", jstr(info_.gpu_uuid))
                           .str());
    }
};

// Fills the common CaseInfo fields from a spec (job, case, data_seed, L, rounds, warmup_s,
// time_budget_s, order_seed).
inline void info_from_spec(CaseInfo &c, const Spec &s)
{
    c.job = s.get("job");
    c.case_name = s.get("case");
    c.data_seed = s.get_int("data_seed");
    c.L = int(s.get_int("L"));
    c.rounds = s.get_int("rounds");
    c.warmup_s = s.get_double("warmup_s");
    c.time_budget_s = s.get_double("time_budget_s");
    c.order_seed = s.get_uint("order_seed");
}

// The spec's variant list must name its baseline.
inline void require_baseline(const Spec &s)
{
    const std::string &b = s.get("baseline");
    for (auto &v : s.variants)
        if (v.name == b)
            return;
    throw Error("spec: baseline '" + b + "' is not a variant");
}

}   // namespace p9
