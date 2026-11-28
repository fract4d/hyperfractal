use std::{
    hint::black_box,
    sync::atomic::AtomicU32,
    time::{Duration, Instant},
};

#[path = "..\\src\\escape.rs"]
mod escape;
// Only the scalar IR definition is used outside tests, not its single-pixel wrapper.
#[cfg_attr(not(test), allow(dead_code))]
#[path = "..\\src\\jit.rs"]
mod jit;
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

fn measure(
    function: impl Fn(&Points) -> Counts,
    batches: &[Points],
    repeats: usize,
) -> (Duration, u64) {
    let function = black_box(function);
    let started = Instant::now();
    let mut checksum = 0u64;
    for _ in 0..repeats {
        for points in batches {
            let counts = black_box(function(black_box(points))).expect("Benchmark was cancelled");
            for count in counts {
                checksum = checksum.wrapping_add(u64::from(count));
            }
        }
    }
    black_box(checksum);
    (started.elapsed(), checksum)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let flag = AtomicU32::new(0);
    let initial = grid([-2.25, 1.3125], [1.25, -1.3125], [1024, 768]);
    let interior = grid([-0.2, -0.2], [0.2, 0.2], [64, 64]);
    let exterior = grid([2.5, -0.5], [3.5, 0.5], [128, 128]);
    let divergent = vec![[[3.0, 0.0], [0.0, 0.0], [2.0, 0.0], [-1.0, 0.0]]; 1024];
    println!("escape4: zero = interior; cancellation discards the whole batch.");
    println!("Four neighboring horizontal pixels per batch, except the divergent workload.");
    println!("Kernel-only release timings; nine rotating samples, median ms per pass.");
    for opt_level in ["none", "speed"] {
        let compiled = JitEscape4::new(opt_level)?;
        println!("\nCranelift opt_level={opt_level}");
        for (label, batches, limit) in [
            ("Initial view", initial.as_slice(), 1000),
            ("Initial view, low limit", initial.as_slice(), 100),
            ("Interior", interior.as_slice(), 1000),
            ("Immediate escape", exterior.as_slice(), 1000),
            ("Divergent lanes", divergent.as_slice(), 1000),
        ] {
            for points in batches {
                let expected = escape4(points, limit, &flag);
                assert_eq!(compiled.call(false, points, limit, &flag), expected);
                assert_eq!(compiled.call(true, points, limit, &flag), expected);
            }
            let calibration = measure(
                |p| escape4(p, black_box(limit), black_box(&flag)),
                batches,
                1,
            )
            .0
            .as_secs_f64();
            assert!(calibration > 0.0, "Benchmark calibration was too short");
            let repeats = (0.1 / calibration).ceil().clamp(1.0, 100_000.0) as usize;
            let mut times: [Vec<f64>; 3] = std::array::from_fn(|_| Vec::with_capacity(9));
            for sample in 0..9 {
                let mut checksums = [0; 3];
                for offset in 0..3 {
                    let implementation = (sample + offset) % 3;
                    let (duration, checksum) = match implementation {
                        0 => measure(
                            |p| escape4(p, black_box(limit), black_box(&flag)),
                            batches,
                            repeats,
                        ),
                        1 => measure(
                            |p| compiled.call(false, p, black_box(limit), black_box(&flag)),
                            batches,
                            repeats,
                        ),
                        _ => measure(
                            |p| compiled.call(true, p, black_box(limit), black_box(&flag)),
                            batches,
                            repeats,
                        ),
                    };
                    times[implementation].push(duration.as_secs_f64() * 1000.0 / repeats as f64);
                    checksums[implementation] = checksum;
                }
                assert_eq!(checksums[0], checksums[1]);
                assert_eq!(checksums[0], checksums[2]);
            }
            for samples in &mut times {
                samples.sort_by(f64::total_cmp);
            }
            println!(
                "{label}: {} points, limit={limit}, repeats={repeats}\n\
                 Rust={:.4} ms, scalar JIT={:.4} ms, SIMD JIT={:.4} ms\n\
                 SIMD speedup: Rust/SIMD={:.3}x, scalar JIT/SIMD={:.3}x\n\
                 ranges: Rust={:.4}..{:.4}, scalar={:.4}..{:.4}, SIMD={:.4}..{:.4} ms",
                batches.len() * 4,
                times[0][4],
                times[1][4],
                times[2][4],
                times[0][4] / times[2][4],
                times[1][4] / times[2][4],
                times[0][0],
                times[0][8],
                times[1][0],
                times[1][8],
                times[2][0],
                times[2][8],
            );
        }
    }
    Ok(())
}
