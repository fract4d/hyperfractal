use std::io;

pub const MAX_DIMENSION: u32 = 4096;
pub const TILE_SIDE: u32 = 64;

/// Immutable image dimensions and Mandelbrot parameters shared by render workers.
#[derive(Clone, Debug)]
pub struct RenderSpec {
    width: u32,
    height: u32,
    byte_len: usize,
    center: [f64; 2],
    span: f64,
    iterations: u32,
}

/// Pixel bounds of a rectangular image tile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TileRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

// Validates render settings, maps pixels to complex coordinates, and computes cancellable RGBA tiles.
impl RenderSpec {
    pub fn new(
        width: u32,
        height: u32,
        center: [f64; 2],
        span: f64,
        iterations: u32,
    ) -> io::Result<Self> {
        if width == 0 || height == 0 || width > MAX_DIMENSION || height > MAX_DIMENSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("Image dimensions must be between 1 and {MAX_DIMENSION}"),
            ));
        }
        let vertical_span = span * f64::from(height) / f64::from(width);
        if iterations == 0
            || !span.is_finite()
            || span <= 0.0
            || !vertical_span.is_finite()
            || center.iter().any(|value| !value.is_finite())
            || !(center[0] - span / 2.0).is_finite()
            || !(center[0] + span / 2.0).is_finite()
            || !(center[1] - vertical_span / 2.0).is_finite()
            || !(center[1] + vertical_span / 2.0).is_finite()
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Fractal bounds must be finite, the span positive, and the iteration limit nonzero",
            ));
        }
        let byte_len = (width as usize)
            .checked_mul(height as usize)
            .and_then(|pixels| pixels.checked_mul(4))
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "Image size overflow"))?;
        Ok(Self {
            width,
            height,
            byte_len,
            center,
            span,
            iterations,
        })
    }

    pub fn mandelbrot() -> Self {
        Self::new(1024, 768, [-0.5, 0.0], 3.5, 1000)
            .expect("default Mandelbrot parameters are valid")
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn byte_len(&self) -> usize {
        self.byte_len
    }

    pub fn tile_count(&self) -> usize {
        (self.width.div_ceil(TILE_SIDE) * self.height.div_ceil(TILE_SIDE)) as usize
    }

    pub fn tile(&self, index: usize) -> Option<TileRect> {
        if index >= self.tile_count() {
            return None;
        }
        let columns = self.width.div_ceil(TILE_SIDE) as usize;
        let x = (index % columns) as u32 * TILE_SIDE;
        let y = (index / columns) as u32 * TILE_SIDE;
        Some(TileRect {
            x,
            y,
            width: TILE_SIDE.min(self.width - x),
            height: TILE_SIDE.min(self.height - y),
        })
    }

    fn coordinate(&self, x: u32, y: u32) -> [f64; 2] {
        let step = self.span / f64::from(self.width);
        [
            self.center[0] + (f64::from(x) + 0.5 - f64::from(self.width) / 2.0) * step,
            self.center[1] - (f64::from(y) + 0.5 - f64::from(self.height) / 2.0) * step,
        ]
    }

    pub fn compute_tile(
        &self,
        rect: TileRect,
        cancelled: impl Fn() -> bool,
    ) -> io::Result<Option<Vec<u8>>> {
        if rect.width == 0
            || rect.height == 0
            || rect.width > TILE_SIDE
            || rect.height > TILE_SIDE
            || rect
                .x
                .checked_add(rect.width)
                .is_none_or(|x| x > self.width)
            || rect
                .y
                .checked_add(rect.height)
                .is_none_or(|y| y > self.height)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Invalid tile rectangle",
            ));
        }
        let mut pixels = Vec::with_capacity((rect.width * rect.height * 4) as usize);
        for y in rect.y..rect.y + rect.height {
            if cancelled() {
                return Ok(None);
            }
            for x in rect.x..rect.x + rect.width {
                let [real, imaginary] = self.coordinate(x, y);
                let color = match escape(real, imaginary, self.iterations, &cancelled) {
                    Orbit::Cancelled => return Ok(None),
                    Orbit::Interior => [0, 0, 0, 255],
                    Orbit::Escaped(iterations) => {
                        let shade = iterations as u8;
                        [
                            shade.wrapping_mul(9),
                            shade.wrapping_mul(5),
                            80u8.wrapping_add(shade.wrapping_mul(13)),
                            255,
                        ]
                    }
                };
                pixels.extend_from_slice(&color);
            }
        }
        Ok(Some(pixels))
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Orbit {
    Interior,
    Escaped(u32),
    Cancelled,
}

fn escape(real: f64, imaginary: f64, limit: u32, cancelled: &impl Fn() -> bool) -> Orbit {
    let (mut zr, mut zi) = (0.0, 0.0);
    for iteration in 0..limit {
        if iteration % 64 == 0 && cancelled() {
            return Orbit::Cancelled;
        }
        (zr, zi) = (zr * zr - zi * zi + real, 2.0 * zr * zi + imaginary);
        if zr * zr + zi * zi > 4.0 {
            return Orbit::Escaped(iteration + 1);
        }
    }
    Orbit::Interior
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn known_points_and_escape_on_last_iteration() {
        assert_eq!(escape(0.0, 0.0, 100, &|| false), Orbit::Interior);
        assert_eq!(escape(-1.0, 0.0, 100, &|| false), Orbit::Interior);
        assert_eq!(escape(2.0, 0.0, 2, &|| false), Orbit::Escaped(2));
        assert_eq!(escape(1.0, 1.0, 100, &|| false), Orbit::Escaped(2));
    }

    #[test]
    fn pixel_centers_preserve_aspect_and_imaginary_axis_orientation() {
        let spec = RenderSpec::new(4, 2, [0.0, 0.0], 4.0, 10).unwrap();
        assert_eq!(spec.coordinate(0, 0), [-1.5, 0.5]);
        assert_eq!(spec.coordinate(3, 1), [1.5, -0.5]);
        assert_eq!(
            spec.tile(0),
            Some(TileRect {
                x: 0,
                y: 0,
                width: 4,
                height: 2
            })
        );
        assert_eq!(spec.tile(1), None);
    }

    #[test]
    fn rejects_invalid_requests_and_tile_bounds() {
        for (width, height, center, span, iterations) in [
            (0, 1, [0.0, 0.0], 1.0, 1),
            (4097, 1, [0.0, 0.0], 1.0, 1),
            (1, 1, [f64::NAN, 0.0], 1.0, 1),
            (1, 1, [0.0, 0.0], -1.0, 1),
            (1, 1, [0.0, 0.0], 1.0, 0),
            (1, 4096, [0.0, 0.0], f64::MAX, 1),
        ] {
            assert!(RenderSpec::new(width, height, center, span, iterations).is_err());
        }
        let spec = RenderSpec::mandelbrot();
        assert!(spec
            .compute_tile(
                TileRect {
                    x: u32::MAX,
                    y: 0,
                    width: 1,
                    height: 1
                },
                || false
            )
            .is_err());
    }

    #[test]
    fn cancels_inside_a_non_escaping_pixel() {
        let checks = Cell::new(0);
        assert_eq!(
            escape(0.0, 0.0, u32::MAX, &|| {
                checks.set(checks.get() + 1);
                checks.get() == 3
            }),
            Orbit::Cancelled
        );
        assert_eq!(checks.get(), 3);
    }
}
