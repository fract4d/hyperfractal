//! Reference Mandelbrot and Burning Ship escape kernels for tests and benchmarks.

use std::sync::atomic::{AtomicU32, Ordering};

pub(crate) type Points = [[f64; 2]; 4];
pub(crate) type Counts = Option<[u32; 4]>;
pub(crate) type EscapeFn = fn(f64, f64, u32, &AtomicU32) -> Orbit;
pub(crate) type Escape4Fn = fn(&Points, u32, &AtomicU32) -> Counts;

/// Selects the recurrence used by native and generated escape kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Fractal {
    Mandelbrot,
    BurningShip,
}

// Supplies stable choices and display names for fractal selection.
#[allow(dead_code)] // Headless examples and benchmarks do not use selector metadata.
impl Fractal {
    pub(crate) const ALL: [Self; 2] = [Self::Mandelbrot, Self::BurningShip];

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Mandelbrot => "Mandelbrot",
            Self::BurningShip => "Burning Ship",
        }
    }

    pub(crate) fn escape(self) -> EscapeFn {
        match self {
            Self::Mandelbrot => escape,
            Self::BurningShip => burning_ship_escape,
        }
    }

    pub(crate) fn escape4(self) -> Escape4Fn {
        match self {
            Self::Mandelbrot => escape4,
            Self::BurningShip => burning_ship_escape4,
        }
    }
}

/// Distinguishes escaping, non-escaping, and cancelled calculations.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Orbit {
    Interior,
    Escaped(u32),
    Cancelled,
}

#[inline]
#[allow(dead_code)] // Retained as the native reference for examples and tests.
pub(crate) fn escape(real: f64, imaginary: f64, limit: u32, cancelled: &AtomicU32) -> Orbit {
    let (mut zr, mut zi) = (0.0_f64, 0.0_f64);
    for iteration in 0..limit {
        if iteration % 64 == 0 && cancelled.load(Ordering::Relaxed) != 0 {
            return Orbit::Cancelled;
        }
        (zr, zi) = (zr * zr - zi * zi + real, 2.0 * zr * zi + imaginary);
        if zr * zr + zi * zi > 4.0 {
            return Orbit::Escaped(iteration + 1);
        }
    }
    Orbit::Interior
}

#[inline]
pub(crate) fn burning_ship_escape(
    real: f64,
    imaginary: f64,
    limit: u32,
    cancelled: &AtomicU32,
) -> Orbit {
    let (mut zr, mut zi) = (0.0_f64, 0.0_f64);
    for iteration in 0..limit {
        if iteration % 64 == 0 && cancelled.load(Ordering::Relaxed) != 0 {
            return Orbit::Cancelled;
        }
        (zr, zi) = (zr.abs(), zi.abs());
        (zr, zi) = (zr * zr - zi * zi + real, 2.0 * zr * zi + imaginary);
        if zr * zr + zi * zi > 4.0 {
            return Orbit::Escaped(iteration + 1);
        }
    }
    Orbit::Interior
}

#[allow(dead_code)] // Retained as the batch reference for examples and tests.
pub(crate) fn escape4(points: &Points, limit: u32, cancelled: &AtomicU32) -> Counts {
    batch_escape(points, limit, cancelled, escape)
}

pub(crate) fn burning_ship_escape4(points: &Points, limit: u32, cancelled: &AtomicU32) -> Counts {
    batch_escape(points, limit, cancelled, burning_ship_escape)
}

fn batch_escape(
    points: &Points,
    limit: u32,
    cancelled: &AtomicU32,
    escape: impl Fn(f64, f64, u32, &AtomicU32) -> Orbit,
) -> Counts {
    let mut counts = [0; 4];
    for (point, count) in points.iter().zip(&mut counts) {
        match escape(point[0], point[1], limit, cancelled) {
            Orbit::Interior => {}
            Orbit::Escaped(iteration) => *count = iteration,
            Orbit::Cancelled => return None,
        }
    }
    Some(counts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{sync::mpsc, thread, time::Duration};

    #[test]
    fn known_points_and_escape_on_last_iteration() {
        let cancelled = AtomicU32::new(0);
        assert_eq!(escape(0.0, 0.0, 100, &cancelled), Orbit::Interior);
        assert_eq!(escape(-1.0, 0.0, 100, &cancelled), Orbit::Interior);
        assert_eq!(escape(2.0, 0.0, 2, &cancelled), Orbit::Escaped(2));
        assert_eq!(escape(1.0, 1.0, 100, &cancelled), Orbit::Escaped(2));
    }

    #[test]
    fn burning_ship_known_points_and_iteration_boundary() {
        let cancelled = AtomicU32::new(0);
        let points = [[-1.0, -1.0], [-1.0, 1.0], [-1.5, -0.5], [3.0, 0.0]];
        assert_eq!(
            burning_ship_escape4(&points, 100, &cancelled),
            Some([0, 2, 3, 1])
        );
        assert_eq!(escape(-1.0, -1.0, 100, &cancelled), Orbit::Escaped(3));
        assert_eq!(
            burning_ship_escape(-1.5, -0.5, 2, &cancelled),
            Orbit::Interior
        );
    }

    #[test]
    fn observes_cancellation_before_computing_but_preserves_zero_limit() {
        let cancelled = AtomicU32::new(1);
        for fractal in Fractal::ALL {
            let escape = fractal.escape();
            let escape4 = fractal.escape4();
            assert_eq!(escape(3.0, 0.0, 1, &cancelled), Orbit::Cancelled);
            assert_eq!(escape(0.0, 0.0, 0, &cancelled), Orbit::Interior);
            assert_eq!(escape4(&[[0.0; 2]; 4], 1, &cancelled), None);
            assert_eq!(escape4(&[[0.0; 2]; 4], 0, &cancelled), Some([0; 4]));
        }
    }

    #[test]
    fn cancels_inside_a_non_escaping_pixel() {
        for fractal in Fractal::ALL {
            let escape = fractal.escape();
            let cancelled = AtomicU32::new(0);
            let (started, starting) = mpsc::sync_channel(0);
            let (finished, result) = mpsc::sync_channel(1);
            thread::scope(|scope| {
                scope.spawn(|| {
                    started.send(()).unwrap();
                    finished
                        .send(escape(0.0, 0.0, u32::MAX, &cancelled))
                        .unwrap();
                });
                starting.recv_timeout(Duration::from_secs(5)).unwrap();
                thread::sleep(Duration::from_millis(10));
                cancelled.store(1, Ordering::Relaxed);
                assert_eq!(
                    result.recv_timeout(Duration::from_secs(2)).unwrap(),
                    Orbit::Cancelled
                );
            });
        }
    }
}
