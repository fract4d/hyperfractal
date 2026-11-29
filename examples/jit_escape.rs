//! Demonstrates scalar JIT escape compilation and checks results against Rust kernels.

use std::sync::atomic::{AtomicU32, Ordering};

#[path = "..\\src\\escape.rs"]
mod escape;
#[path = "..\\src\\jit.rs"]
mod jit;

use escape::{Fractal, Orbit};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let kernel = jit::JitEscape::new(Fractal::Mandelbrot, true)?;
    let cancelled = AtomicU32::new(0);
    for (real, imaginary, limit, expected) in [
        (0.0, 0.0, 1000, Orbit::Interior),
        (-1.0, 0.0, 1000, Orbit::Interior),
        (2.0, 0.0, 0, Orbit::Interior),
        (2.0, 0.0, 1, Orbit::Interior),
        (2.0, 0.0, 2, Orbit::Escaped(2)),
        (1.0, 1.0, 100, Orbit::Escaped(2)),
        (2.0, 0.0, u32::MAX, Orbit::Escaped(2)),
    ] {
        let actual = kernel.call(real, imaginary, limit, &cancelled);
        assert_eq!(actual, expected);
        assert_eq!(actual, escape::escape(real, imaginary, limit, &cancelled));
        println!("escape({real}, {imaginary}, {limit}) = {actual:?}");
    }
    cancelled.store(1, Ordering::Relaxed);
    assert_eq!(
        kernel.call(0.0, 0.0, u32::MAX, &cancelled),
        Orbit::Cancelled
    );
    println!("escape with cancellation requested = Cancelled");
    println!("Native JIT calls matched all expected results.");
    Ok(())
}
