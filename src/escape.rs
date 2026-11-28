use std::sync::atomic::{AtomicU32, Ordering};

pub(crate) type Points = [[f64; 2]; 4];
pub(crate) type Counts = Option<[u32; 4]>;

/// Distinguishes escaping, non-escaping, and cancelled Mandelbrot calculations.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Orbit {
    Interior,
    Escaped(u32),
    Cancelled,
}

#[inline]
#[allow(dead_code)] // Retained as the native reference for examples and tests.
pub(crate) fn escape(real: f64, imaginary: f64, limit: u32, cancelled: &AtomicU32) -> Orbit {
    let (mut zr, mut zi) = (0.0, 0.0);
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

#[allow(dead_code)] // Retained as the batch reference for examples and tests.
pub(crate) fn escape4(points: &Points, limit: u32, cancelled: &AtomicU32) -> Counts {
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
    fn observes_cancellation_before_computing_but_preserves_zero_limit() {
        let cancelled = AtomicU32::new(1);
        assert_eq!(escape(3.0, 0.0, 1, &cancelled), Orbit::Cancelled);
        assert_eq!(escape(0.0, 0.0, 0, &cancelled), Orbit::Interior);
    }

    #[test]
    fn cancels_inside_a_non_escaping_pixel() {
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
