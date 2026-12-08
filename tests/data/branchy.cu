// Control-flow test kernel for the editor: loops, if/else chains, early return.
// Compiled to PTX for the local GPU by tests/test_edit.py.
extern "C" __global__ void branchy(const int *in, int *out, unsigned limit)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int x = in[i];
    if (x <= 0) {
        out[i] = -1;
        return;
    }
    int steps = 0;
    while (x != 1 && steps < (int)limit) {      // Collatz steps, capped
        x = (x & 1) ? 3 * x + 1 : x / 2;
        steps++;
    }
    int score = 0;
    for (int k = 0; k < steps % 7; k++) {
        if (k & 1)
            score += k * steps;
        else
            score -= k;
    }
    if (steps > 100)
        out[i] = score + 1000000;
    else if (steps > 20)
        out[i] = score;
    else
        out[i] = -score - 1;
}
