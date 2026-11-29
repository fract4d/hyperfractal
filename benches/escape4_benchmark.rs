//! Benchmarks reference Rust and scalar/SIMD JIT four-point escape kernels.

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use std::{hint::black_box, sync::atomic::AtomicU32};

// Cargo sets cfg(test) for benches, but the custom harness omits included #[test] functions.
#[cfg_attr(test, allow(unused_imports))]
#[path = "..\\src\\escape.rs"]
mod escape;
// Reuse the scalar IR generator, not its single-pixel callable wrapper.
#[allow(dead_code)]
#[cfg_attr(test, allow(unused_imports))]
#[path = "..\\src\\jit.rs"]
mod jit;
#[cfg_attr(test, allow(unused_imports))]
#[path = "..\\src\\jit4.rs"]
mod jit4;

use escape::{escape4, Counts, Points};
use jit4::JitEscape4;

fn grid(first: [f64; 2], last: [f64; 2], size: [u32; 2]) -> Vec<Points> {
    assert_eq!(size[0] % 4, 0);
    let mut batches = Vec::with_capacity((size[0] * size[1] / 4) as usize);
    for y in 0..size[1] {
        for x in (0..size[0]).step_by(4) {
            batches.push(std::array::from_fn(|lane| {
                [
                    first[0]
                        + (f64::from(x) + lane as f64 + 0.5) * (last[0] - first[0])
                            / f64::from(size[0]),
                    first[1] + (f64::from(y) + 0.5) * (last[1] - first[1]) / f64::from(size[1]),
                ]
            }));
        }
    }
    batches
}

fn run(function: impl Fn(&Points) -> Counts, batches: &[Points]) -> u64 {
    let function = black_box(function);
    let mut checksum = 0u64;
    for points in batches {
        let counts = black_box(function(black_box(points))).expect("Benchmark was cancelled");
        for count in counts {
            checksum = checksum.wrapping_add(u64::from(count));
        }
    }
    black_box(checksum)
}

fn benchmark_escape4(c: &mut Criterion) {
    let flag = AtomicU32::new(0);
    let initial = grid([-2.25, 1.3125], [1.25, -1.3125], [1024, 768]);
    let interior = grid([-0.2, -0.2], [0.2, 0.2], [64, 64]);
    let exterior = grid([2.5, -0.5], [3.5, 0.5], [128, 128]);
    let divergent = vec![[[3.0, 0.0], [0.0, 0.0], [2.0, 0.0], [-1.0, 0.0]]; 1024];
    for opt_level in ["none", "speed"] {
        let compiled = JitEscape4::new(escape::Fractal::Mandelbrot, opt_level)
            .expect("Failed to compile escape4 JIT benchmarks");
        let scalar = compiled.evaluator(false);
        let simd = compiled.evaluator(true);
        let mut group = c.benchmark_group(format!("escape4/{opt_level}"));
        for (label, batches, limit) in [
            ("initial_1000", initial.as_slice(), 1000),
            ("initial_100", initial.as_slice(), 100),
            ("interior", interior.as_slice(), 1000),
            ("immediate_escape", exterior.as_slice(), 1000),
            ("divergent", divergent.as_slice(), 1000),
        ] {
            for points in batches {
                let expected = escape4(points, limit, &flag);
                assert_eq!(scalar(points, limit, &flag), expected);
                assert_eq!(simd(points, limit, &flag), expected);
            }
            group.throughput(Throughput::Elements((batches.len() * 4) as u64));
            group.bench_function(BenchmarkId::new("rust", label), |b| {
                b.iter(|| {
                    run(
                        |p| escape4(p, black_box(limit), black_box(&flag)),
                        black_box(batches),
                    )
                });
            });
            group.bench_function(BenchmarkId::new("scalar_jit", label), |b| {
                b.iter(|| {
                    run(
                        |p| scalar(p, black_box(limit), black_box(&flag)),
                        black_box(batches),
                    )
                });
            });
            group.bench_function(BenchmarkId::new("simd_jit", label), |b| {
                b.iter(|| {
                    run(
                        |p| simd(p, black_box(limit), black_box(&flag)),
                        black_box(batches),
                    )
                });
            });
        }
        group.finish();
    }
}

criterion_group!(benches, benchmark_escape4);
criterion_main!(benches);
