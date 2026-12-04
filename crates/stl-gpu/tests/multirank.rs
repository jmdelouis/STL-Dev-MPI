//! Several ranks (threads, each driving a device; one device may serve
//! several ranks) against the fixtures and against one rank (CLAUDE.md
//! validation 4).  Under MPI: `STL_CHECK_GPU=1 tools/mpi_check.sh 2 3`.

use num_complex::Complex64;
use std::path::PathBuf;
use stl_core::engine::{EngineConfig, LocalEngine};
use stl_core::local::LocalGeometry;
use stl_core::plan::{build_plan, Family};
use stl_core::stencil::Gauge;
use stl_gpu::{Gpu, GpuOptions};
use stl_mpi::check::{assemble, compare, run_problem_gpu, Assembled, Fixture};
use stl_mpi::threads::run_ranks;

fn have_device() -> bool {
    match Gpu::count() {
        Ok(n) if n > 0 => true,
        r => {
            eprintln!("no device, test skipped: {r:?}");
            false
        }
    }
}

fn fixtures() -> Vec<Fixture> {
    let root = match std::env::var_os("STL_FIXTURES") {
        Some(p) => PathBuf::from(p),
        None => PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures"),
    }
    .join("stats");
    let index: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(root.join("index.json")).unwrap()).unwrap();
    index.as_array().unwrap().iter().map(|m| Fixture::open(root.join(m["name"].as_str().unwrap()))).collect()
}

fn run(fx: &Fixture, size: usize, unit: Option<i64>, opts: &GpuOptions) -> Assembled {
    let rows = (fx.int("batch") * fx.int("channels")) as usize;
    let (geo, cfg, plan) = (fx.geometry(), fx.config(), fx.plan());
    let (map0, gradient) = (fx.f64("map0"), fx.complex("gradient"));
    let (b, c) = (fx.int("batch") as usize, fx.int("channels") as usize);
    assemble(&run_ranks(size, |comm| run_problem_gpu(&geo, &cfg, &plan, &map0, &gradient, b, c, comm, unit, opts)), rows)
}

#[test]
fn ranks_agree_with_fixtures_and_each_other() {
    if !have_device() {
        return;
    }
    for fx in fixtures() {
        let mut reference: Option<Assembled> = None;
        for (size, block_rows) in [(1usize, 0usize), (2, 0), (4, 0), (4, 97)] {
            let opts = GpuOptions { block_rows, ..Default::default() };
            let a = run(&fx, size, None, &opts);
            let report = compare(&fx, &a, reference.as_ref());
            eprintln!(
                "{} P={size} blocks of {block_rows}: stats {:.1e} x tol, gradients {:.1e} x tol, vs P=1 {:?}",
                fx.name(),
                report.stats_ratio,
                report.gradient_ratio,
                report.other_diff
            );
            assert!(report.passed(), "{} with {size} ranks: {report:?}", fx.name());
            reference.get_or_insert(a);
        }
    }
}

/// Fields in float (`real32`) on 1, 2 and 4 ranks (the halo and ghost
/// exchanges through the host in doubles): the statistics within 1e-5 of
/// the fixtures relative to their largest value, and the ranks
/// within 1e-5 of one rank (relative to the largest value), gradients too.
#[test]
fn float_fields_on_several_ranks() {
    if !have_device() {
        return;
    }
    let rel = |a: &[f64], b: &[f64]| {
        let scale = b.iter().fold(0f64, |m, v| m.max(v.abs())).max(1e-300);
        a.iter().zip(b).fold(0f64, |m, (x, y)| m.max((x - y).abs())) / scale
    };
    let flat = |v: &[Complex64]| v.iter().flat_map(|c| [c.re, c.im]).collect::<Vec<f64>>();
    for fx in fixtures() {
        let mut reference: Option<Assembled> = None;
        for size in [1usize, 2, 4] {
            let opts = GpuOptions { real32: true, ..Default::default() };
            let a = run(&fx, size, None, &opts);
            let stats = rel(&flat(&a.values), &flat(&fx.complex("values")));
            let grad = (0..a.maps_gradient.len())
                .map(|d| rel(&a.maps_gradient[d], &fx.f64(&format!("maps_gradient{d}"))))
                .fold(0f64, f64::max);
            let ranks = reference.as_ref().map(|r| {
                let mut m = rel(&flat(&a.values), &flat(&r.values));
                for (x, y) in a.maps_gradient.iter().zip(&r.maps_gradient) {
                    m = m.max(rel(x, y));
                }
                m
            });
            eprintln!("{} f32 P={size}: statistics {stats:.1e}, gradients {grad:.1e} (relative to max), vs P=1 {ranks:?}", fx.name());
            assert!(stats <= 1e-5 && grad <= 1e-4, "{} f32 with {size} ranks", fx.name());
            assert!(ranks.is_none_or(|m| m <= 1e-5), "{} f32: {size} ranks vs 1", fx.name());
            reference.get_or_insert(a);
        }
    }
}

#[test]
fn misaligned_ranges() {
    if !have_device() {
        return;
    }
    let fx = fixtures().into_iter().find(|f| f.name().contains("C2_B2_full_b64")).unwrap();
    let opts = GpuOptions::default();
    let reference = run(&fx, 1, None, &opts);
    for (size, unit) in [(3usize, 1i64), (5, 4), (7, 1)] {
        let a = run(&fx, size, Some(unit), &opts);
        let report = compare(&fx, &a, Some(&reference));
        eprintln!("{} P={size} unit={unit}: vs P=1 {:?}", fx.name(), report.other_diff);
        assert!(report.passed(), "P={size} unit={unit}: {report:?}");
    }
}

/// A larger synthetic problem (nside `STL_TEST_NSIDE`, default 128, J =
/// log2(nside) - 1, L = 2): statistics and gradient with 1, 2 and 3 ranks.
#[test]
fn larger_map_rank_counts() {
    if !have_device() {
        return;
    }
    let nside: i64 = std::env::var("STL_TEST_NSIDE").ok().and_then(|v| v.parse().ok()).unwrap_or(128);
    let j = (63 - nside.leading_zeros() as usize).saturating_sub(1);
    let geo = LocalGeometry::new(nside, 5, 2, Gauge::Cosmo, 16384);
    let cfg = EngineConfig::new(j, false);
    let plan = build_plan(j, 2, &cfg.j_to_dg, 1, None, &Family::ALL);
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    };
    let map0: Vec<f64> = (0..geo.pixels(0)).map(|_| next()).collect();
    let gradient: Vec<Complex64> = plan.iter().map(|_| Complex64::new(next(), next())).collect();
    let opts = GpuOptions::default();
    let run = |p: usize| assemble(&run_ranks(p, |c| run_problem_gpu(&geo, &cfg, &plan, &map0, &gradient, 1, 1, c, None, &opts)), 1);
    let one = run(1);
    let scale = |v: &[f64]| v.iter().fold(0f64, |m, x| m.max(x.abs()));
    for p in [2usize, 3] {
        let a = run(p);
        let dv = a.values.iter().zip(&one.values).fold(0f64, |m, (x, y)| m.max((x - y).norm() / y.norm().max(1e-300)));
        let dg = (0..one.maps_gradient.len())
            .map(|d| {
                let g = &one.maps_gradient[d];
                a.maps_gradient[d].iter().zip(g).fold(0f64, |m, (x, y)| m.max((x - y).abs())) / scale(g).max(1e-300)
            })
            .fold(0f64, f64::max);
        let db = a.bands[0].iter().zip(&one.bands[0]).fold(0f64, |m, (x, y)| m.max((x - y).abs())) / scale(&one.bands[0]);
        eprintln!("nside {nside}, {} coefficients, P={p} vs P=1: statistics {dv:.1e} relative, map cotangents {dg:.1e}, level-0 gradient {db:.1e} (relative to max)", plan.len());
        assert!(dv <= 1e-12 && dg <= 1e-12 && db <= 1e-12);
    }
}

/// More ranks than cells at the coarsest level (nside 8, J = 3: 48 coarse
/// cells, 52 ranks), against the CPU engine.
#[test]
fn more_ranks_than_coarse_cells() {
    if !have_device() {
        return;
    }
    let geo = LocalGeometry::new(8, 3, 2, Gauge::Cosmo, 64);
    let cfg = EngineConfig::new(3, false);
    let plan = build_plan(3, 2, &cfg.j_to_dg, 1, None, &Family::ALL);
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    };
    let map0: Vec<f64> = (0..geo.pixels(0)).map(|_| next()).collect();
    let gradient: Vec<Complex64> = plan.iter().map(|_| Complex64::new(next(), next())).collect();
    let mut engine = LocalEngine::new(&geo, &cfg, map0.clone(), 1, 1);
    let values = engine.forward(&plan);
    let mg = engine.reverse(&plan, &gradient);
    let (_, bands) = engine.analysis_vjp(mg.clone());
    let opts = GpuOptions { threads: 1, ..Default::default() };
    let results = run_ranks(52, |c| run_problem_gpu(&geo, &cfg, &plan, &map0, &gradient, 1, 1, c, None, &opts));
    let empty = results.iter().filter(|r| r.owned[2].0 == r.owned[2].1).count();
    let a = assemble(&results, 1);
    let diff = |x: &[f64], y: &[f64]| x.iter().zip(y).fold(0f64, |m, (a, b)| m.max((a - b).abs()));
    let dv = a.values.iter().zip(&values).fold(0f64, |m, (x, y)| m.max((x - y).norm()));
    let dg = (0..3).map(|d| diff(&a.maps_gradient[d], &mg[d]).max(diff(&a.bands[d], &bands[d]))).fold(0f64, f64::max);
    eprintln!("52 ranks, {empty} without coarse cells: statistics {dv:.1e}, gradients {dg:.1e} (vs CPU)");
    assert!(empty > 0);
    assert!(dv <= 1e-13 && dg <= 1e-13, "{dv:e} {dg:e}");
}
