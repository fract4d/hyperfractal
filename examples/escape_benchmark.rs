use std::{
    hint::black_box,
    sync::atomic::AtomicU32,
    time::{Duration, Instant},
};

#[path = "jit_escape.rs"]
mod jit;

fn measure<F: Fn(f64, f64, u32, &AtomicU32) -> i64>(
    function: &F,
    points: &[[f64; 2]],
    limit: u32,
    cancelled: &AtomicU32,
    repeats: usize,
) -> (Duration, i64) {
    let function = black_box(function);
    let cancelled = black_box(cancelled);
    let started = Instant::now();
    let mut checksum = 0i64;
    for _ in 0..repeats {
        for &[real, imaginary] in points {
            checksum = checksum.wrapping_add(function(
                black_box(real),
                black_box(imaginary),
                black_box(limit),
                cancelled,
            ));
        }
    }
    black_box(checksum);
    (started.elapsed(), checksum)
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

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let compiled = jit::JitEscape::new()?;
    let cancelled = AtomicU32::new(0);
    let native =
        |real, imaginary, limit, flag: &AtomicU32| jit::native_escape(real, imaginary, limit, flag);
    let pointer = black_box(jit::native_escape as fn(f64, f64, u32, &AtomicU32) -> i64);
    let indirect = |real, imaginary, limit, flag: &AtomicU32| pointer(real, imaginary, limit, flag);
    let generated =
        |real, imaginary, limit, flag: &AtomicU32| compiled.call(real, imaginary, limit, flag);

    for (real, imaginary, limit, expected) in jit::CASES {
        assert_eq!(native(real, imaginary, limit, &cancelled), expected);
        assert_eq!(generated(real, imaginary, limit, &cancelled), expected);
    }

    let initial = grid([-2.25, 1.3125], [1.25, -1.3125], [1024, 768]);
    let interior = grid([-0.2, -0.2], [0.2, 0.2], [64, 64]);
    let exterior = grid([2.5, -0.5], [3.5, 0.5], [128, 128]);
    println!("Kernel-only timings; compilation and point generation excluded.");
    println!("Both kernels poll the same zero atomic flag every 64 iterations.");
    println!("Nine samples, rotating execution order; times are median ms per full pass.");
    for (label, points, limit) in [
        ("Initial view", initial.as_slice(), 1000),
        ("Initial view, low limit", initial.as_slice(), 100),
        ("Interior", interior.as_slice(), 1000),
        ("Immediate escape", exterior.as_slice(), 1000),
    ] {
        for &[real, imaginary] in points {
            assert_eq!(
                native(real, imaginary, limit, &cancelled),
                generated(real, imaginary, limit, &cancelled),
                "point ({real}, {imaginary}), limit {limit}",
            );
        }
        let calibration = measure(&native, points, limit, &cancelled, 1)
            .0
            .as_secs_f64();
        assert!(calibration > 0.0, "Benchmark calibration was too short");
        let repeats = (0.1 / calibration).ceil().clamp(1.0, 100_000.0) as usize;
        let run_native = || measure(&native, points, limit, &cancelled, repeats);
        let run_indirect = || measure(&indirect, points, limit, &cancelled, repeats);
        let run_jit = || measure(&generated, points, limit, &cancelled, repeats);
        let mut native_times = Vec::with_capacity(9);
        let mut indirect_times = Vec::with_capacity(9);
        let mut jit_times = Vec::with_capacity(9);
        for sample in 0..9 {
            let (native_result, indirect_result, jit_result) = match sample % 3 {
                0 => (run_native(), run_indirect(), run_jit()),
                1 => {
                    let jit_result = run_jit();
                    (run_native(), run_indirect(), jit_result)
                }
                _ => {
                    let indirect_result = run_indirect();
                    let jit_result = run_jit();
                    (run_native(), indirect_result, jit_result)
                }
            };
            assert_eq!(native_result.1, jit_result.1);
            assert_eq!(indirect_result.1, jit_result.1);
            native_times.push(native_result.0.as_secs_f64() * 1000.0 / repeats as f64);
            indirect_times.push(indirect_result.0.as_secs_f64() * 1000.0 / repeats as f64);
            jit_times.push(jit_result.0.as_secs_f64() * 1000.0 / repeats as f64);
        }
        native_times.sort_by(f64::total_cmp);
        indirect_times.sort_by(f64::total_cmp);
        jit_times.sort_by(f64::total_cmp);
        println!(
            "{label}: {} points, limit={limit}, batches={repeats}\n\
             native={:.4} ms, native indirect={:.4} ms, JIT={:.4} ms, JIT/native time={:.3}x\n\
             native range={:.4}..{:.4} ms, JIT range={:.4}..{:.4} ms",
            points.len(),
            native_times[4],
            indirect_times[4],
            jit_times[4],
            jit_times[4] / native_times[4],
            native_times[0],
            native_times[8],
            jit_times[0],
            jit_times[8],
        );
    }
    Ok(())
}
