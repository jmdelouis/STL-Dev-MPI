//! L-BFGS with the strong Wolfe line search, a line-by-line port of
//! `torch.optim.LBFGS` (torch 2.14, `line_search_fn="strong_wolfe"`) as
//! `STL_main.LossOptim.PyramidLBFGS` drives it, so that loss trajectories
//! can be compared with STL-Dev.
//!
//! The variable is distributed: every process holds a slice of `x`, and
//! every reduction (dot products, norms) goes through a [`Reduce`] so that
//! all processes take identical decisions.  `p += alpha * u` is a fused
//! multiply-add as in torch's vectorised `add_(u, alpha=...)`.  The vector
//! operations run on the host threads by chunks of `CHUNK` elements; a
//! local sum adds the chunks' sums in chunk order (independent of the
//! number of threads; sequential for a slice of one chunk).

/// Global reductions over the processes sharing the variable.
pub trait Reduce {
    /// Sum of the local values, identical on every process.
    fn sum(&self, local: f64) -> f64;
    /// Maximum of the local values, identical on every process.
    fn max(&self, local: f64) -> f64;
}

/// A symmetric positive-definite operator `P` for the initial inverse
/// Hessian of the two-loop recursion, `H0 = h P` (`h = s.y / y.Py` of the
/// last pair) instead of torch's `H0 = (s.y / y.y) I`: L-BFGS in the metric
/// `P^-1`.  The first direction is `-P g` (step `min(1, 1 / |P g|_1) lr`).
/// See `crate::precond`.
pub trait Preconditioner {
    /// `P g` on the local slice.
    fn apply(&self, g: &[f64]) -> Vec<f64>;
    /// A new pair `(s, y)` was accepted: an adaptive operator updates itself.
    fn update(&mut self, _r: &dyn Reduce, _s: &[f64], _y: &[f64]) {}
    /// `H0 = h P` with the scalar `h` (true), or `H0 = P` (an operator that
    /// carries its own scaling).
    fn scaled(&self) -> bool {
        true
    }
}

/// One process holding the whole variable.
pub struct Local;

impl Reduce for Local {
    fn sum(&self, local: f64) -> f64 {
        local
    }
    fn max(&self, local: f64) -> f64 {
        local
    }
}

/// `torch.optim.LBFGS` settings (`PyramidLBFGS` defaults).
#[derive(Clone, Debug)]
pub struct LbfgsOptions {
    /// Learning rate: scale of the step along the L-BFGS direction.
    pub lr: f64,
    /// Maximum number of iterations per call.
    pub max_iter: usize,
    /// Default `max_iter * 5 / 4`.
    pub max_eval: Option<usize>,
    /// Stop when the largest absolute gradient component is at most this.
    pub tolerance_grad: f64,
    /// Stop when the step, the directional derivative or the loss change
    /// falls below this.
    pub tolerance_change: f64,
    /// Number of `(s, y)` pairs kept in the history.
    pub history_size: usize,
}

impl Default for LbfgsOptions {
    fn default() -> Self {
        LbfgsOptions {
            lr: 1.0,
            max_iter: 20,
            max_eval: None,
            tolerance_grad: 1e-12,
            tolerance_change: 1e-15,
            history_size: 10,
        }
    }
}

/// Elements per chunk of the vector operations: chunks are spread over the
/// host threads, and the partial sums of a reduction are added in chunk
/// order whatever the number of threads (a vector of one chunk is summed
/// sequentially).  Element-wise operations give the same values threaded or
/// not.
const CHUNK: usize = 1 << 16;

/// Host threads of the vector operations: `STL_THREADS`, else the CPUs
/// available to the process.
pub(crate) fn threads() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("STL_THREADS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()))
            .max(1)
    })
}

/// `f(lo, hi)` for every chunk `[lo, hi)` of `0..n`, results in chunk order.
fn chunked<R: Send>(n: usize, f: impl Fn(usize, usize) -> R + Sync) -> Vec<R> {
    let chunks = n.div_ceil(CHUNK).max(1);
    let run = |c0: usize, c1: usize| (c0..c1).map(|c| f(c * CHUNK, ((c + 1) * CHUNK).min(n))).collect::<Vec<R>>();
    let t = threads().min(chunks);
    if t == 1 {
        return run(0, chunks);
    }
    let per = chunks.div_ceil(t);
    std::thread::scope(|s| {
        let handles: Vec<_> = (0..t).map(|k| s.spawn(move || run((k * per).min(chunks), ((k + 1) * per).min(chunks)))).collect();
        handles.into_iter().flat_map(|h| h.join().unwrap()).collect()
    })
}

/// `out[i] = f(i)` over chunks of `out` on the host threads.
fn fill(out: &mut [f64], f: impl Fn(usize) -> f64 + Sync) {
    let n = out.len();
    let t = threads().min(n.div_ceil(CHUNK).max(1));
    if t == 1 {
        out.iter_mut().enumerate().for_each(|(i, o)| *o = f(i));
        return;
    }
    let per = n.div_ceil(t).div_ceil(CHUNK) * CHUNK;
    std::thread::scope(|s| {
        for (k, part) in out.chunks_mut(per).enumerate() {
            let f = &f;
            s.spawn(move || part.iter_mut().enumerate().for_each(|(i, o)| *o = f(k * per + i)));
        }
    });
}

/// A new vector `f(i)`, `i < n`.
fn build(n: usize, f: impl Fn(usize) -> f64 + Sync) -> Vec<f64> {
    let mut out = vec![0.0; n];
    fill(&mut out, f);
    out
}

#[cfg(test)]
fn dot(r: &dyn Reduce, a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let parts = chunked(a.len(), |lo, hi| a[lo..hi].iter().zip(&b[lo..hi]).map(|(x, y)| x * y).sum::<f64>());
    r.sum(parts.into_iter().sum())
}

#[cfg(test)]
fn abs_max(r: &dyn Reduce, a: &[f64]) -> f64 {
    let parts = chunked(a.len(), |lo, hi| a[lo..hi].iter().fold(0f64, |m, v| m.max(v.abs())));
    r.max(parts.into_iter().fold(0f64, f64::max))
}

/// `p += alpha * u` (torch `add_(u, alpha=alpha)`, fused).
fn axpy(p: &mut [f64], alpha: f64, u: &[f64]) {
    assert_eq!(p.len(), u.len());
    let n = p.len();
    let t = threads().min(n.div_ceil(CHUNK).max(1));
    if t == 1 {
        p.iter_mut().zip(u).for_each(|(p, &u)| *p = u.mul_add(alpha, *p));
        return;
    }
    let per = n.div_ceil(t).div_ceil(CHUNK) * CHUNK;
    std::thread::scope(|s| {
        for (pp, uu) in p.chunks_mut(per).zip(u.chunks(per)) {
            s.spawn(move || pp.iter_mut().zip(uu).for_each(|(p, &u)| *p = u.mul_add(alpha, *p)));
        }
    });
}

/// A copy of `a` (threaded).
fn copy(a: &[f64]) -> Vec<f64> {
    build(a.len(), |i| a[i])
}

/// `_cubic_interpolate` of torch (polyinterp.lua): minimiser of the cubic
/// through `(x1, f1, g1)` and `(x2, f2, g2)`, clamped to `bounds`.
pub fn cubic_interpolate(x1: f64, f1: f64, g1: f64, x2: f64, f2: f64, g2: f64, bounds: Option<(f64, f64)>) -> f64 {
    let (xmin, xmax) = bounds.unwrap_or(if x1 <= x2 { (x1, x2) } else { (x2, x1) });
    let d1 = g1 + g2 - 3.0 * (f1 - f2) / (x1 - x2);
    let d2_square = d1 * d1 - g1 * g2;
    if d2_square >= 0.0 {
        let d2 = d2_square.sqrt();
        let min_pos = if x1 <= x2 {
            x2 - (x2 - x1) * ((g2 + d2 - d1) / (g2 - g1 + 2.0 * d2))
        } else {
            x1 - (x1 - x2) * ((g1 + d2 - d1) / (g1 - g2 + 2.0 * d2))
        };
        min_pos.max(xmin).min(xmax)
    } else {
        (xmin + xmax) / 2.0
    }
}

/// Python's `min(a, b)` / `max(a, b)`: the first argument on ties.
fn py_min(a: f64, b: f64) -> f64 {
    if b < a {
        b
    } else {
        a
    }
}

fn py_max(a: f64, b: f64) -> f64 {
    if b > a {
        b
    } else {
        a
    }
}

/// Objective: loss (identical on every process) and local gradient slice.
pub type Objective<'f> = dyn FnMut(&[f64]) -> (f64, Vec<f64>) + 'f;

/// Where the vectors of L-BFGS live and how they are combined: the host
/// ([`Host`], `Vec<f64>`) or a device (`stl_gpu::lbfgs::DeviceSpace`).  The
/// reductions return this process's part; [`minimize_in`] reduces them over
/// the processes with its [`Reduce`].  Element-wise operations must give the
/// host's values to the bit (`p += alpha u` and the line points as fused
/// multiply-adds); the local sums may add in another fixed order.
pub trait Space {
    /// A vector (this process's slice).
    type V;
    /// Local `sum_i a_i b_i`.
    fn dot(&self, a: &Self::V, b: &Self::V) -> f64;
    /// Local `max_i |a_i|` (0 for an empty slice).
    fn abs_max(&self, a: &Self::V) -> f64;
    /// Local `sum_i |a_i|`.
    fn abs_sum(&self, a: &Self::V) -> f64;
    /// `p += alpha u` (fused).
    fn axpy(&self, p: &mut Self::V, alpha: f64, u: &Self::V);
    /// A new vector `a s`.
    fn scale(&self, a: &Self::V, s: f64) -> Self::V;
    /// A new vector `a - b`.
    fn sub(&self, a: &Self::V, b: &Self::V) -> Self::V;
    /// A new vector `x + t d` (fused `d t + x`).
    fn line(&self, x: &Self::V, t: f64, d: &Self::V) -> Self::V;
    /// `out = x + t d` (fused), in place.
    fn line_into(&self, out: &mut Self::V, x: &Self::V, t: f64, d: &Self::V);
    /// A copy of `a`.
    fn copy(&self, a: &Self::V) -> Self::V;
}

/// The host's vectors, operated on by the host threads in chunks (see the
/// module documentation): the reference of every other [`Space`].
pub struct Host;

impl Space for Host {
    type V = Vec<f64>;
    fn dot(&self, a: &Vec<f64>, b: &Vec<f64>) -> f64 {
        assert_eq!(a.len(), b.len());
        chunked(a.len(), |lo, hi| a[lo..hi].iter().zip(&b[lo..hi]).map(|(x, y)| x * y).sum::<f64>()).into_iter().sum()
    }
    fn abs_max(&self, a: &Vec<f64>) -> f64 {
        chunked(a.len(), |lo, hi| a[lo..hi].iter().fold(0f64, |m, v| m.max(v.abs()))).into_iter().fold(0f64, f64::max)
    }
    fn abs_sum(&self, a: &Vec<f64>) -> f64 {
        chunked(a.len(), |lo, hi| a[lo..hi].iter().map(|v| v.abs()).sum::<f64>()).into_iter().sum()
    }
    fn axpy(&self, p: &mut Vec<f64>, alpha: f64, u: &Vec<f64>) {
        axpy(p, alpha, u)
    }
    fn scale(&self, a: &Vec<f64>, s: f64) -> Vec<f64> {
        build(a.len(), |i| a[i] * s)
    }
    fn sub(&self, a: &Vec<f64>, b: &Vec<f64>) -> Vec<f64> {
        assert_eq!(a.len(), b.len());
        build(a.len(), |i| a[i] - b[i])
    }
    fn line(&self, x: &Vec<f64>, t: f64, d: &Vec<f64>) -> Vec<f64> {
        build(x.len(), |i| d[i].mul_add(t, x[i]))
    }
    fn line_into(&self, out: &mut Vec<f64>, x: &Vec<f64>, t: f64, d: &Vec<f64>) {
        fill(out, |i| d[i].mul_add(t, x[i]))
    }
    fn copy(&self, a: &Vec<f64>) -> Vec<f64> {
        copy(a)
    }
}

/// The initial inverse Hessian of [`minimize_in`] on the vectors of a
/// [`Space`] (see [`Preconditioner`], its host form).
pub trait SpacePreconditioner<S: Space> {
    /// `P g`.
    fn apply(&self, space: &S, g: &S::V) -> S::V;
    /// A new pair `(s, y)` was accepted.
    fn update(&mut self, space: &S, r: &dyn Reduce, s: &S::V, y: &S::V);
    /// `H0 = h P` (true) or `H0 = P`.
    fn scaled(&self) -> bool;
}

/// A host [`Preconditioner`] as a [`SpacePreconditioner`] of [`Host`].
struct HostPreconditioner<'p>(&'p mut dyn Preconditioner);

impl SpacePreconditioner<Host> for HostPreconditioner<'_> {
    fn apply(&self, _: &Host, g: &Vec<f64>) -> Vec<f64> {
        self.0.apply(g)
    }
    fn update(&mut self, _: &Host, r: &dyn Reduce, s: &Vec<f64>, y: &Vec<f64>) {
        self.0.update(r, s, y)
    }
    fn scaled(&self) -> bool {
        self.0.scaled()
    }
}

/// Objective on the vectors of a [`Space`]: loss (identical on every
/// process) and local gradient.
pub type SpaceObjective<'f, V> = dyn FnMut(&V) -> (f64, V) + 'f;

/// Objective along the line: `phi(t) = f(x + t d)` and its gradient.
struct Line<'a, 'f, S: Space> {
    space: &'a S,
    x: &'a S::V,
    d: &'a S::V,
    f: &'a mut SpaceObjective<'f, S::V>,
    evals: usize,
}

impl<S: Space> Line<'_, '_, S> {
    fn eval(&mut self, t: f64) -> (f64, S::V) {
        let p = self.space.line(self.x, t, self.d);
        self.evals += 1;
        (self.f)(&p)
    }
}

/// `_strong_wolfe` of torch (lswolfe.lua) with its default `c1 = 1e-4`,
/// `c2 = 0.9`, `tolerance_change = 1e-9`.  Returns `(f, g, t)`.
#[allow(clippy::too_many_arguments)]
fn strong_wolfe<S: Space>(r: &dyn Reduce, line: &mut Line<S>, mut t: f64, f: f64, g: &S::V, gtd: f64, max_ls: usize) -> (f64, S::V, f64) {
    let sp = line.space;
    let dot = |a: &S::V, b: &S::V| r.sum(sp.dot(a, b));
    let (c1, c2, tolerance_change) = (1e-4, 0.9, 1e-9);
    let d_norm = r.max(sp.abs_max(line.d));
    let (mut f_new, mut g_new) = line.eval(t);
    let mut gtd_new = dot(&g_new, line.d);

    let (mut t_prev, mut f_prev, mut g_prev, mut gtd_prev) = (0.0, f, sp.copy(g), gtd);
    let mut done = false;
    let mut ls_iter = 0;
    let mut bracket: Vec<f64> = Vec::new();
    let mut bracket_f: Vec<f64> = Vec::new();
    let mut bracket_g: Vec<S::V> = Vec::new();
    let mut bracket_gtd: Vec<f64> = Vec::new();
    while ls_iter < max_ls {
        if f_new > (f + c1 * t * gtd) || (ls_iter > 1 && f_new >= f_prev) {
            bracket = vec![t_prev, t];
            bracket_f = vec![f_prev, f_new];
            bracket_g = vec![sp.copy(&g_prev), sp.copy(&g_new)];
            bracket_gtd = vec![gtd_prev, gtd_new];
            break;
        }
        if gtd_new.abs() <= -c2 * gtd {
            bracket = vec![t];
            bracket_f = vec![f_new];
            bracket_g = vec![sp.copy(&g_new)];
            done = true;
            break;
        }
        if gtd_new >= 0.0 {
            bracket = vec![t_prev, t];
            bracket_f = vec![f_prev, f_new];
            bracket_g = vec![sp.copy(&g_prev), sp.copy(&g_new)];
            bracket_gtd = vec![gtd_prev, gtd_new];
            break;
        }
        let min_step = t + 0.01 * (t - t_prev);
        let max_step = t * 10.0;
        let tmp = t;
        t = cubic_interpolate(t_prev, f_prev, gtd_prev, t, f_new, gtd_new, Some((min_step, max_step)));
        t_prev = tmp;
        f_prev = f_new;
        // g_prev = g_new; the next evaluation replaces g_new (torch clones).
        (f_new, g_prev) = {
            let (f_next, g_next) = line.eval(t);
            (f_next, std::mem::replace(&mut g_new, g_next))
        };
        gtd_prev = gtd_new;
        gtd_new = dot(&g_new, line.d);
        ls_iter += 1;
    }
    if ls_iter == max_ls {
        bracket = vec![0.0, t];
        bracket_f = vec![f, f_new];
        bracket_g = vec![sp.copy(g), sp.copy(&g_new)];
    }
    drop(g_prev);

    // Zoom phase.
    let mut insuf_progress = false;
    let (mut low, mut high) = if bracket_f[0] <= *bracket_f.last().unwrap() { (0, 1) } else { (1, 0) };
    while !done && ls_iter < max_ls {
        if (bracket[1] - bracket[0]).abs() * d_norm < tolerance_change {
            break;
        }
        t = cubic_interpolate(bracket[0], bracket_f[0], bracket_gtd[0], bracket[1], bracket_f[1], bracket_gtd[1], None);
        let (bmax, bmin) = (py_max(bracket[0], bracket[1]), py_min(bracket[0], bracket[1]));
        let eps = 0.1 * (bmax - bmin);
        if py_min(bmax - t, t - bmin) < eps {
            if insuf_progress || t >= bmax || t <= bmin {
                t = if (t - bmax).abs() < (t - bmin).abs() { bmax - eps } else { bmin + eps };
                insuf_progress = false;
            } else {
                insuf_progress = true;
            }
        } else {
            insuf_progress = false;
        }
        (f_new, g_new) = line.eval(t);
        gtd_new = dot(&g_new, line.d);
        ls_iter += 1;
        if f_new > (f + c1 * t * gtd) || f_new >= bracket_f[low] {
            bracket[high] = t;
            bracket_f[high] = f_new;
            bracket_g[high] = sp.copy(&g_new);
            bracket_gtd[high] = gtd_new;
            (low, high) = if bracket_f[0] <= bracket_f[1] { (0, 1) } else { (1, 0) };
        } else {
            if gtd_new.abs() <= -c2 * gtd {
                done = true;
            } else if gtd_new * (bracket[high] - bracket[low]) >= 0.0 {
                bracket[high] = bracket[low];
                bracket_f[high] = bracket_f[low];
                bracket_g[high] = sp.copy(&bracket_g[low]);
                bracket_gtd[high] = bracket_gtd[low];
            }
            bracket[low] = t;
            bracket_f[low] = f_new;
            bracket_g[low] = sp.copy(&g_new);
            bracket_gtd[low] = gtd_new;
        }
    }
    let low = low.min(bracket.len() - 1);
    (bracket_f[low], bracket_g.swap_remove(low), bracket[low])
}

/// One `LBFGS.step(closure)` on the local slice `x` (updated in place):
/// `f(x)` returns the loss (identical on every process) and the local slice
/// of its gradient.  Returns the number of evaluations.
pub fn minimize(x: &mut [f64], opts: &LbfgsOptions, r: &dyn Reduce, f: &mut Objective) -> usize {
    minimize_preconditioned(x, opts, r, f, None)
}

/// [`minimize`] with the initial inverse Hessian `H0` of `precond` (None:
/// torch's, the same operations as [`minimize`]).
pub fn minimize_preconditioned(
    x: &mut [f64],
    opts: &LbfgsOptions,
    r: &dyn Reduce,
    f: &mut Objective,
    precond: Option<&mut dyn Preconditioner>,
) -> usize {
    let mut v = copy(x);
    let mut g = |p: &Vec<f64>| f(p);
    let mut hp = precond.map(HostPreconditioner);
    let n = minimize_in(&Host, &mut v, opts, r, &mut g, hp.as_mut().map(|p| p as &mut dyn SpacePreconditioner<Host>));
    fill(x, |i| v[i]);
    n
}

/// Vectors of `len` values that [`minimize_in`] holds at most at once with
/// a history of `history_size` pairs: the pairs, the variable and its start
/// on the line, the direction, the gradient and its previous value, the
/// line point and the line search's gradients (with the objective's own
/// gradient), and a margin.
pub fn live_vectors(history_size: usize) -> usize {
    2 * history_size + 12
}

/// [`minimize_preconditioned`] on the vectors of `space`: the same
/// decisions and element-wise values; the local sums in the order of
/// `space`.
pub fn minimize_in<S: Space>(
    space: &S,
    x: &mut S::V,
    opts: &LbfgsOptions,
    r: &dyn Reduce,
    f: &mut SpaceObjective<S::V>,
    mut precond: Option<&mut dyn SpacePreconditioner<S>>,
) -> usize {
    let sp = space;
    let dot = |a: &S::V, b: &S::V| r.sum(sp.dot(a, b));
    let max_eval = opts.max_eval.unwrap_or(opts.max_iter * 5 / 4);
    let (mut loss, mut flat_grad) = f(x);
    let mut current_evals = 1;
    if r.max(sp.abs_max(&flat_grad)) <= opts.tolerance_grad {
        return current_evals;
    }
    let mut d: Option<S::V> = None;
    let mut t = 0.0;
    let mut old_dirs: std::collections::VecDeque<S::V> = Default::default();
    let mut old_stps: std::collections::VecDeque<S::V> = Default::default();
    let mut ro: std::collections::VecDeque<f64> = Default::default();
    let mut h_diag = 1.0;
    let mut prev_flat_grad: Option<S::V> = None;
    let mut al = vec![0.0; opts.history_size];
    let mut n_iter = 0;
    while n_iter < opts.max_iter {
        n_iter += 1;
        let dir = if n_iter == 1 {
            match &precond {
                None => sp.scale(&flat_grad, -1.0),
                Some(p) => sp.scale(&p.apply(sp, &flat_grad), -1.0),
            }
        } else {
            let y = sp.sub(&flat_grad, prev_flat_grad.as_ref().unwrap());
            let s = sp.scale(d.as_ref().unwrap(), t);
            let ys = dot(&y, &s);
            if ys > 1e-10 {
                if old_dirs.len() == opts.history_size {
                    old_dirs.pop_front();
                    old_stps.pop_front();
                    ro.pop_front();
                }
                h_diag = match precond.as_deref_mut() {
                    None => ys / dot(&y, &y),
                    Some(p) => {
                        p.update(sp, r, &s, &y);
                        if p.scaled() {
                            ys / dot(&y, &p.apply(sp, &y))
                        } else {
                            1.0
                        }
                    }
                };
                old_dirs.push_back(y);
                old_stps.push_back(s);
                ro.push_back(1.0 / ys);
            }
            d = None;
            let num_old = old_dirs.len();
            let mut q = sp.scale(&flat_grad, -1.0);
            for i in (0..num_old).rev() {
                al[i] = dot(&old_stps[i], &q) * ro[i];
                sp.axpy(&mut q, -al[i], &old_dirs[i]);
            }
            let mut dn = match &precond {
                None => sp.scale(&q, h_diag),
                Some(p) => sp.scale(&p.apply(sp, &q), h_diag),
            };
            drop(q);
            for i in 0..num_old {
                let be_i = dot(&old_dirs[i], &dn) * ro[i];
                sp.axpy(&mut dn, al[i] - be_i, &old_stps[i]);
            }
            dn
        };
        let d = d.insert(dir);
        // The gradient of this point is kept as the previous one: the line
        // search returns a new gradient (torch clones it).
        let prev_loss = loss;

        t = if n_iter == 1 {
            let first = r.sum(if precond.is_some() { sp.abs_sum(d) } else { sp.abs_sum(&flat_grad) });
            py_min(1.0, 1.0 / first) * opts.lr
        } else {
            opts.lr
        };
        let gtd = dot(&flat_grad, d);
        if gtd > -opts.tolerance_change {
            break;
        }
        let x_init = sp.copy(x);
        let mut line = Line { space: sp, x: &x_init, d, f, evals: 0 };
        let (l, g, step) = strong_wolfe(r, &mut line, t, loss, &flat_grad, gtd, max_eval - current_evals);
        let ls_func_evals = line.evals;
        prev_flat_grad = Some(std::mem::replace(&mut flat_grad, g));
        (loss, t) = (l, step);
        sp.line_into(x, &x_init, t, d);
        drop(x_init);
        let opt_cond = r.max(sp.abs_max(&flat_grad)) <= opts.tolerance_grad;
        current_evals += ls_func_evals;

        if n_iter == opts.max_iter || current_evals >= max_eval || opt_cond {
            break;
        }
        // max |d_i t| = fl(max |d_i| |t|): rounding is monotone and symmetric.
        if r.max(sp.abs_max(d)) * t.abs() <= opts.tolerance_change {
            break;
        }
        if (loss - prev_loss).abs() < opts.tolerance_change {
            break;
        }
    }
    current_evals
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The threaded operations on a vector of several chunks: element-wise
    /// results bit for bit, a dot product as the sum of its chunks' sums in
    /// order.
    #[test]
    fn threaded_vector_operations() {
        let n = 5 * CHUNK + 123;
        let a: Vec<f64> = (0..n).map(|i| ((i * 7919) % 1000) as f64 / 37.0 - 13.0).collect();
        let b: Vec<f64> = (0..n).map(|i| ((i * 104729) % 997) as f64 / 101.0 - 4.0).collect();
        let want: f64 = a.chunks(CHUNK).zip(b.chunks(CHUNK)).map(|(x, y)| x.iter().zip(y).map(|(p, q)| p * q).sum::<f64>()).sum();
        assert_eq!(dot(&Local, &a, &b), want);
        assert_eq!(abs_max(&Local, &a), a.iter().fold(0f64, |m, v| m.max(v.abs())));
        let mut p = a.clone();
        axpy(&mut p, 0.3, &b);
        assert!(p.iter().zip(&a).zip(&b).all(|((p, a), b)| *p == b.mul_add(0.3, *a)));
        assert_eq!(copy(&a), a);
        let mut q = vec![0.0; n];
        fill(&mut q, |i| b[i].mul_add(-0.7, a[i]));
        assert!(q.iter().enumerate().all(|(i, v)| *v == b[i].mul_add(-0.7, a[i])));
    }

    /// The identity as a preconditioner reproduces the unpreconditioned
    /// trajectory to the bit; a band preconditioner converges on an
    /// ill-conditioned quadratic whose scales are the Haar bands.
    #[test]
    fn preconditioned_lbfgs() {
        struct Identity;
        impl Preconditioner for Identity {
            fn apply(&self, g: &[f64]) -> Vec<f64> {
                g.to_vec()
            }
        }
        let n = 4 * 64;
        // f = sum_j c_j |B_j (x - x*)|^2 with c_j = 4^-2j: large scales flat.
        let bands = crate::precond::Bands::power_law(3, 0.0);
        let star: Vec<f64> = (0..n).map(|i| ((i * 37) % 11) as f64 / 3.0 - 1.5).collect();
        let quad = |p: &[f64]| {
            let e: Vec<f64> = p.iter().zip(&star).map(|(a, b)| a - b).collect();
            let curv = crate::precond::Bands { depth: 3, alpha: (0..4).map(|j| 4f64.powi(-2 * j)).collect(), ..bands.clone() };
            let ce = curv.apply(&e);
            (e.iter().zip(&ce).map(|(a, b)| a * b).sum::<f64>(), ce.iter().map(|v| 2.0 * v).collect::<Vec<_>>())
        };
        let opts = LbfgsOptions { max_iter: 30, ..Default::default() };
        let run = |p: Option<&mut dyn Preconditioner>| {
            let mut x = vec![0.0; n];
            let mut hist = Vec::new();
            let mut f = |p: &[f64]| {
                let out = quad(p);
                hist.push(out.0);
                out
            };
            minimize_preconditioned(&mut x, &opts, &Local, &mut f, p);
            hist
        };
        let plain = run(None);
        assert_eq!(run(Some(&mut Identity)), plain);
        let mut flat = crate::precond::Bands::power_law(3, 0.0);
        assert_eq!(run(Some(&mut flat)), plain);
        let mut matched = crate::precond::Bands::power_law(3, 2.0);
        let pre = run(Some(&mut matched));
        assert!(pre.last().unwrap() < &(1e-20), "{pre:?}");
        assert!(pre.last().unwrap() < plain.last().unwrap());
    }

    /// Rosenbrock from torch's own LBFGS test: converges to (1, 1).
    #[test]
    fn rosenbrock() {
        let mut x = vec![-1.5, 2.0];
        let opts = LbfgsOptions { max_iter: 100, tolerance_grad: 1e-12, tolerance_change: 1e-15, ..Default::default() };
        let mut f = |p: &[f64]| {
            let (a, b) = (p[0], p[1]);
            let loss = (1.0 - a).powi(2) + 100.0 * (b - a * a).powi(2);
            (loss, vec![-2.0 * (1.0 - a) - 400.0 * a * (b - a * a), 200.0 * (b - a * a)])
        };
        minimize(&mut x, &opts, &Local, &mut f);
        assert!((x[0] - 1.0).abs() < 1e-6 && (x[1] - 1.0).abs() < 1e-6, "{x:?}");
    }
}
