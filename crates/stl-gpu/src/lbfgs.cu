
// ---------------------------------------------------------------------------
// L-BFGS vector operations (lbfgs.rs).  Element-wise expressions are those
// of stl_core::lbfgs::Host (fma for the fused ones; --fmad=false keeps the
// others unfused); reductions go by a fixed grid of LB_BLOCKS blocks of 256
// threads (grid-stride sums, then a shared-memory tree), one partial per
// block, which the host adds in block order: deterministic for a given n.
// ---------------------------------------------------------------------------

// mode 0: partial[b] = sum a[i] b[i]; 1: sum |a[i]|; 2: max |a[i]| (0 if empty).
extern "C" __global__ void lb_reduce(const double* a, const double* b, long long n, int mode, double* partial) {
    __shared__ double sh[256];
    double acc = 0.0;
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n; i += stride) {
        if (mode == 0) {
            double p = a[i] * b[i];
            acc = acc + p;
        } else if (mode == 1) {
            acc = acc + fabs(a[i]);
        } else {
            acc = fmax(acc, fabs(a[i]));
        }
    }
    sh[threadIdx.x] = acc;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sh[threadIdx.x] = mode == 2 ? fmax(sh[threadIdx.x], sh[threadIdx.x + s]) : sh[threadIdx.x] + sh[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) partial[blockIdx.x] = sh[0];
}

// out[i] = fma(u[i], alpha, p[i]): p += alpha u (out == p) or a line point.
extern "C" __global__ void lb_fma(double* out, const double* u, double alpha, const double* p, long long n) {
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = fma(u[i], alpha, p[i]);
}

// out[i] = a[i] * s.
extern "C" __global__ void lb_scale(double* out, const double* a, double s, long long n) {
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = a[i] * s;
}

// out[i] = a[i] - b[i].
extern "C" __global__ void lb_sub(double* out, const double* a, const double* b, long long n) {
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = a[i] - b[i];
}
