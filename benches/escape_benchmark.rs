use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use std::{hint::black_box, sync::atomic::AtomicU32};

// Cargo sets cfg(test) for benches, but the custom harness omits included #[test] functions.
#[cfg_attr(test, allow(unused_imports))]
#[path = "..\\src\\escape.rs"]
mod escape;
#[cfg_attr(test, allow(unused_imports))]
#[path = "..\\src\\jit.rs"]
mod jit;

fn run<F: Fn(f64, f64, u32, &AtomicU32) -> escape::Orbit>(
    function: &F,
    points: &[[f64; 2]],
    limit: u32,
    cancelled: &AtomicU32,
) -> i64 {
    let function = black_box(function);
    let cancelled = black_box(cancelled);
    let mut checksum = 0i64;
    for &[real, imaginary] in points {
        let result = function(
            black_box(real),
            black_box(imaginary),
            black_box(limit),
            cancelled,
        );
        checksum = checksum.wrapping_add(match result {
            escape::Orbit::Interior => 0,
            escape::Orbit::Escaped(iteration) => i64::from(iteration),
            escape::Orbit::Cancelled => panic!("Benchmark was cancelled"),
        });
    }
    black_box(checksum)
}

fn grid(first: [f64; 2], last: [f64; 2], size: [u32; 2]) -> Vec<[f64; 2]> {
    let mut points = Vec::with_capacity((size[0] * size[1]) as usize);
    for y in 0..size[1] {
        for x in 0..size[0] {
            points.push([
                first[0] + (f64::from(x) + 0.5) * (last[0] - first[0]) / f64::from(size[0]),
                first[1] + (f64::from(y) + 0.5) * (last[1] - first[1]) / f64::from(size[1]),
            ]);
        }
    }
    points
}

fn benchmark_escape(c: &mut Criterion) {
    let compiled = jit::JitEscape::new(false).expect("Failed to compile scalar JIT benchmark");
    let cancelled = AtomicU32::new(0);
    let native =
        |real, imaginary, limit, flag: &AtomicU32| escape::escape(real, imaginary, limit, flag);
    let pointer = black_box(escape::escape as fn(f64, f64, u32, &AtomicU32) -> escape::Orbit);
    let indirect = |real, imaginary, limit, flag: &AtomicU32| pointer(real, imaginary, limit, flag);
    let generated =
        |real, imaginary, limit, flag: &AtomicU32| compiled.call(real, imaginary, limit, flag);

    let initial = grid([-2.25, 1.3125], [1.25, -1.3125], [1024, 768]);
    let interior = grid([-0.2, -0.2], [0.2, 0.2], [64, 64]);
    let exterior = grid([2.5, -0.5], [3.5, 0.5], [128, 128]);
    let mut group = c.benchmark_group("escape");
    for (label, points, limit) in [
        ("initial_1000", initial.as_slice(), 1000),
        ("initial_100", initial.as_slice(), 100),
        ("interior", interior.as_slice(), 1000),
        ("immediate_escape", exterior.as_slice(), 1000),
    ] {
        for &[real, imaginary] in points {
            let expected = native(real, imaginary, limit, &cancelled);
            assert_eq!(
                expected,
                generated(real, imaginary, limit, &cancelled),
                "point ({real}, {imaginary}), limit {limit}",
            );
            assert_eq!(indirect(real, imaginary, limit, &cancelled), expected);
        }
        group.throughput(Throughput::Elements(points.len() as u64));
        group.bench_function(BenchmarkId::new("rust", label), |b| {
            b.iter(|| {
                run(
                    &native,
                    black_box(points),
                    black_box(limit),
                    black_box(&cancelled),
                )
            });
        });
        group.bench_function(BenchmarkId::new("rust_indirect", label), |b| {
            b.iter(|| {
                run(
                    &indirect,
                    black_box(points),
                    black_box(limit),
                    black_box(&cancelled),
                )
            });
        });
        group.bench_function(BenchmarkId::new("jit_none", label), |b| {
            b.iter(|| {
                run(
                    &generated,
                    black_box(points),
                    black_box(limit),
                    black_box(&cancelled),
                )
            });
        });
    }
    group.finish();
}

criterion_group!(benches, benchmark_escape);
criterion_main!(benches);
