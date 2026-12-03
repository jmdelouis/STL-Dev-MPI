//! L-BFGS on the device: the vectors of `stl_core::lbfgs::minimize_in`
//! (variable, gradients, `(s, y)` history, direction, line points) as
//! device buffers of one rank's slice, so that an iteration moves no map
//! between host and device; only the scalars of the reductions come back.
//!
//! Element-wise operations are the host's to the bit (`lbfgs.cu`: `fma` for
//! `p += alpha u` and the line points, unfused products and differences
//! otherwise, `--fmad=false`).  A reduction runs on a fixed grid of
//! [`BLOCKS`] blocks (grid-stride sums, then a tree in shared memory) and
//! the host adds the blocks' partials in order: the result depends on the
//! slice's length only, so runs are deterministic, and it differs from the
//! host's chunked sums in the last bits.  Under MPI the partial sums of the
//! ranks are reduced by the caller's `Reduce`, as on the host.

use crate::device::{Arg, Gpu};
use cudarc::driver::{CudaSlice, PinnedHostSlice};
use std::cell::RefCell;
use std::sync::Arc;
use stl_core::lbfgs::Space;

/// Blocks of a reduction (each of 256 threads), hence partials per reduction.
pub const BLOCKS: usize = 1024;

/// The device vectors of L-BFGS on one rank's device.
pub struct DeviceSpace {
    gpu: Arc<Gpu>,
    /// Partials of the last reduction, on the device and in page-locked
    /// host memory.
    partial: RefCell<(CudaSlice<f64>, PinnedHostSlice<f64>)>,
}

impl DeviceSpace {
    /// The vector space of `gpu`.
    pub fn new(gpu: Arc<Gpu>) -> Self {
        let dev = gpu.zeros::<f64>(BLOCKS);
        let host = unsafe { gpu.ctx.alloc_pinned_with_flags::<f64>(BLOCKS, 0) }.expect("page-locked host allocation");
        DeviceSpace { gpu, partial: RefCell::new((dev, host)) }
    }

    /// The device.
    pub fn gpu(&self) -> &Arc<Gpu> {
        &self.gpu
    }

    /// Partials of `lb_reduce` (mode, see `lbfgs.cu`), copied to the host.
    fn reduce(&self, a: &CudaSlice<f64>, b: Option<&CudaSlice<f64>>, mode: i32) -> Vec<f64> {
        let g = &self.gpu;
        let mut p = self.partial.borrow_mut();
        let (dev, host) = &mut *p;
        let n = a.len();
        let (pa, pb) = if n == 0 { (Arg::Ptr(0), Arg::Ptr(0)) } else { (g.a(a), b.map_or(Arg::Ptr(0), |b| g.a(b))) };
        g.launch("lb_reduce", (BLOCKS as u32, 1), 256, &[pa, pb, Arg::I64(n as i64), Arg::I32(mode), g.a(dev)]);
        g.stream.memcpy_dtoh(dev, host).expect("device to host copy");
        g.sync();
        host.as_slice().unwrap().to_vec()
    }

    fn new_vec(&self, n: usize) -> CudaSlice<f64> {
        self.gpu.uninit(n)
    }
}

impl Space for DeviceSpace {
    type V = CudaSlice<f64>;

    fn dot(&self, a: &CudaSlice<f64>, b: &CudaSlice<f64>) -> f64 {
        assert_eq!(a.len(), b.len());
        self.reduce(a, Some(b), 0).into_iter().sum()
    }

    fn abs_max(&self, a: &CudaSlice<f64>) -> f64 {
        self.reduce(a, None, 2).into_iter().fold(0f64, f64::max)
    }

    fn abs_sum(&self, a: &CudaSlice<f64>) -> f64 {
        self.reduce(a, None, 1).into_iter().sum()
    }

    fn axpy(&self, p: &mut CudaSlice<f64>, alpha: f64, u: &CudaSlice<f64>) {
        assert_eq!(p.len(), u.len());
        let g = &self.gpu;
        let n = p.len();
        g.launch1("lb_fma", n, &[g.a(p), g.a(u), Arg::F64(alpha), g.a(p), Arg::I64(n as i64)]);
    }

    fn scale(&self, a: &CudaSlice<f64>, s: f64) -> CudaSlice<f64> {
        let g = &self.gpu;
        let n = a.len();
        let out = self.new_vec(n);
        g.launch1("lb_scale", n, &[g.a(&out), g.a(a), Arg::F64(s), Arg::I64(n as i64)]);
        out
    }

    fn sub(&self, a: &CudaSlice<f64>, b: &CudaSlice<f64>) -> CudaSlice<f64> {
        assert_eq!(a.len(), b.len());
        let g = &self.gpu;
        let n = a.len();
        let out = self.new_vec(n);
        g.launch1("lb_sub", n, &[g.a(&out), g.a(a), g.a(b), Arg::I64(n as i64)]);
        out
    }

    fn line(&self, x: &CudaSlice<f64>, t: f64, d: &CudaSlice<f64>) -> CudaSlice<f64> {
        let mut out = self.new_vec(x.len());
        self.line_into(&mut out, x, t, d);
        out
    }

    fn line_into(&self, out: &mut CudaSlice<f64>, x: &CudaSlice<f64>, t: f64, d: &CudaSlice<f64>) {
        assert!(out.len() == x.len() && x.len() == d.len());
        let g = &self.gpu;
        let n = x.len();
        g.launch1("lb_fma", n, &[g.a(out), g.a(d), Arg::F64(t), g.a(x), Arg::I64(n as i64)]);
    }

    fn copy(&self, a: &CudaSlice<f64>) -> CudaSlice<f64> {
        self.gpu.copy(a)
    }
}

/// Bytes of the L-BFGS state of [`DeviceSpace`] for `len` values per vector
/// and a history of `history_size` pairs (`stl_core::lbfgs::live_vectors`).
pub fn state_bytes(len: usize, history_size: usize) -> usize {
    stl_core::lbfgs::live_vectors(history_size) * len * 8
}

#[cfg(test)]
mod tests {
    use super::*;
    use stl_core::lbfgs::{minimize_in, Host, LbfgsOptions, Local};

    fn device() -> Option<Arc<Gpu>> {
        match Gpu::new(0) {
            Ok(g) => Some(Arc::new(g)),
            Err(e) => {
                eprintln!("no device, test skipped: {e}");
                None
            }
        }
    }

    fn vector(n: usize, seed: u64) -> Vec<f64> {
        let mut s = seed | 1;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5
            })
            .collect()
    }

    /// Element-wise operations bit for bit with the host's, reductions to
    /// rounding and identical from call to call, on lengths around the grid.
    #[test]
    fn operations_match_host() {
        let Some(gpu) = device() else { return };
        let sp = DeviceSpace::new(gpu.clone());
        for n in [0usize, 1, 255, 1000, BLOCKS * 256 + 7, 3 * 65536 + 11] {
            let (a, b) = (vector(n, 3 + n as u64), vector(n, 7 + 2 * n as u64));
            let (da, db) = (gpu.upload(&a), gpu.upload(&b));
            let close = |x: f64, y: f64, scale: f64| (x - y).abs() <= 1e-14 * scale.max(1e-300);
            let scale = n as f64;
            assert!(close(sp.dot(&da, &db), Host.dot(&a, &b), scale), "dot n={n}");
            assert_eq!(sp.dot(&da, &db), sp.dot(&da, &db));
            assert!(close(sp.abs_sum(&da), Host.abs_sum(&a), scale), "abs_sum n={n}");
            assert_eq!(sp.abs_max(&da), Host.abs_max(&a), "abs_max n={n}");
            let down = |v: &CudaSlice<f64>| gpu.download(v);
            assert_eq!(down(&sp.scale(&da, -0.37)), Host.scale(&a, -0.37));
            assert_eq!(down(&sp.sub(&da, &db)), Host.sub(&a, &b));
            assert_eq!(down(&sp.line(&da, 0.731, &db)), Host.line(&a, 0.731, &b));
            let (mut p, mut dp) = (a.clone(), gpu.upload(&a));
            Host.axpy(&mut p, -1.3e-3, &b);
            sp.axpy(&mut dp, -1.3e-3, &db);
            assert_eq!(down(&dp), p);
            Host.line_into(&mut p, &b, 2.5, &a);
            sp.line_into(&mut dp, &db, 2.5, &da);
            assert_eq!(down(&dp), p);
        }
    }

    /// L-BFGS on the device follows the host's iterates on an
    /// ill-conditioned quadratic (separable, with coupled neighbours), to
    /// rounding, and repeats itself to the bit.
    #[test]
    fn quadratic_trajectory() {
        let Some(gpu) = device() else { return };
        let n = 3 * 65536 + 5;
        let star = vector(n, 11);
        let c: Vec<f64> = (0..n).map(|i| 10f64.powf(-3.0 * (i % 97) as f64 / 96.0)).collect();
        // f = sum c_i (x_i - x*_i)^2 + 0.1 sum (x_i - x_{i+1})^2
        let host_f = |p: &[f64]| {
            let e: Vec<f64> = p.iter().zip(&star).map(|(a, b)| a - b).collect();
            let mut loss = 0.0;
            let mut g = vec![0.0; n];
            for i in 0..n {
                loss += c[i] * e[i] * e[i];
                g[i] += 2.0 * c[i] * e[i];
                if i + 1 < n {
                    let d = p[i] - p[i + 1];
                    loss += 0.1 * d * d;
                    g[i] += 0.2 * d;
                    g[i + 1] -= 0.2 * d;
                }
            }
            (loss, g)
        };
        let opts = LbfgsOptions { max_iter: 60, history_size: 7, ..Default::default() };
        let x0 = vector(n, 5);
        let mut host_hist = Vec::new();
        let mut xh = x0.clone();
        minimize_in(&Host, &mut xh, &opts, &Local, &mut |p: &Vec<f64>| {
            let out = host_f(p);
            host_hist.push(out.0);
            out
        }, None);
        let run = || {
            let sp = DeviceSpace::new(gpu.clone());
            let mut hist = Vec::new();
            let mut xd = gpu.upload(&x0);
            minimize_in(&sp, &mut xd, &opts, &Local, &mut |p: &CudaSlice<f64>| {
                let (l, g) = host_f(&gpu.download(p));
                hist.push(l);
                (l, gpu.upload(&g))
            }, None);
            (hist, gpu.download(&xd))
        };
        let (dev_hist, xd) = run();
        assert_eq!(run().0, dev_hist, "device L-BFGS not deterministic");
        assert_eq!(dev_hist.len(), host_hist.len());
        let worst = dev_hist.iter().zip(&host_hist).fold(0f64, |m, (a, b)| m.max((a - b).abs() / b.abs()));
        let dx = xd.iter().zip(&xh).fold(0f64, |m, (a, b)| m.max((a - b).abs()));
        eprintln!("{} evaluations, loss {:.3e} -> {:.3e}, max relative loss difference {worst:.1e}, max |x_dev - x_host| {dx:.1e}", dev_hist.len(), dev_hist[0], dev_hist.last().unwrap());
        assert!(worst <= 1e-9, "{worst:e}");
    }
}
