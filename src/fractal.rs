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

/// Immutable pixel bounds of a nonempty tile with non-overflowing edges.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TileRect {
    x: u32,
    y: u32,
    width: u32,
    height: u32,
}

// Validates tile geometry at construction and exposes read-only coordinates and edges.
impl TileRect {
    pub fn new(x: u32, y: u32, width: u32, height: u32) -> Self {
        assert!(
            width > 0 && width <= TILE_SIDE,
            "Tile width must be between 1 and {TILE_SIDE}"
        );
        assert!(
            height > 0 && height <= TILE_SIDE,
            "Tile height must be between 1 and {TILE_SIDE}"
        );
        assert!(
            x.checked_add(width).is_some(),
            "Tile right edge overflows u32"
        );
        assert!(
            y.checked_add(height).is_some(),
            "Tile bottom edge overflows u32"
        );
        Self {
            x,
            y,
            width,
            height,
        }
    }

    pub fn x(&self) -> u32 {
        self.x
    }

    pub fn y(&self) -> u32 {
        self.y
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn right(&self) -> u32 {
        self.x + self.width
    }

    pub fn bottom(&self) -> u32 {
        self.y + self.height
    }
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
            .expect("Validated image dimensions must fit an RGBA buffer in usize");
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
        Some(TileRect::new(
            x,
            y,
            TILE_SIDE.min(self.width - x),
            TILE_SIDE.min(self.height - y),
        ))
    }

    /// Recenters on a normalized image position (top-left is [0, 0]) and scales the span.
    pub fn zoom_at(&self, position: [f64; 2], scale: f64) -> io::Result<Self> {
        let center = self.coordinate(
            position[0] * f64::from(self.width),
            position[1] * f64::from(self.height),
        );
        Self::new(
            self.width,
            self.height,
            center,
            self.span * scale,
            self.iterations,
        )
    }

    fn coordinate(&self, x: f64, y: f64) -> [f64; 2] {
        let step = self.span / f64::from(self.width);
        [
            self.center[0] + (x - f64::from(self.width) / 2.0) * step,
            self.center[1] - (y - f64::from(self.height) / 2.0) * step,
        ]
    }

    pub fn compute_tile(&self, rect: TileRect, cancelled: impl Fn() -> bool) -> Option<Vec<u8>> {
        assert!(
            rect.right() <= self.width && rect.bottom() <= self.height,
            "Tile rectangle exceeds image bounds"
        );
        let mut pixels = Vec::with_capacity((rect.width * rect.height * 4) as usize);
        for y in rect.y..rect.bottom() {
            if cancelled() {
                return None;
            }
            for x in rect.x..rect.right() {
                let [real, imaginary] = self.coordinate(f64::from(x) + 0.5, f64::from(y) + 0.5);
                let color = match escape(real, imaginary, self.iterations, &cancelled) {
                    Orbit::Cancelled => return None,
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
        Some(pixels)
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
        assert_eq!(spec.coordinate(0.5, 0.5), [-1.5, 0.5]);
        assert_eq!(spec.coordinate(3.5, 1.5), [1.5, -0.5]);
        assert_eq!(spec.tile(0), Some(TileRect::new(0, 0, 4, 2)));
        assert_eq!(spec.tile(1), None);
    }

    #[test]
    fn rejects_invalid_requests() {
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
    }

    #[test]
    fn zoom_recenters_on_the_clicked_point_and_preserves_render_settings() {
        let spec = RenderSpec::new(800, 400, [1.0, -2.0], 8.0, 37).unwrap();
        for (scale, span, top_left) in [(0.5, 4.0, [1.0, 0.0]), (2.0, 16.0, [-5.0, 3.0])] {
            let zoomed = spec.zoom_at([0.75, 0.25], scale).unwrap();
            assert_eq!(zoomed.coordinate(400.0, 200.0), [3.0, -1.0]);
            assert_eq!(zoomed.coordinate(0.0, 0.0), top_left);
            assert_eq!(zoomed.span, span);
            assert_eq!(
                (zoomed.width, zoomed.height, zoomed.iterations),
                (800, 400, 37)
            );
        }
    }

    #[test]
    fn zoom_rejects_span_overflow_and_underflow() {
        for (span, scale) in [(f64::MAX, 2.0), (f64::from_bits(1), 0.5)] {
            let spec = RenderSpec::new(1, 1, [0.0, 0.0], span, 10).unwrap();
            assert!(spec.zoom_at([0.5, 0.5], scale).is_err());
        }
    }

    #[test]
    fn selected_rectangle_fills_the_new_view() {
        let spec = RenderSpec::new(800, 400, [1.0, -2.0], 8.0, 37).unwrap();
        let zoomed = spec.zoom_at([0.5, 0.5], 0.5).unwrap();
        assert_eq!(zoomed.coordinate(0.0, 0.0), spec.coordinate(200.0, 100.0));
        assert_eq!(
            zoomed.coordinate(800.0, 400.0),
            spec.coordinate(600.0, 300.0)
        );
    }

    #[test]
    fn tile_rect_rejects_invalid_dimensions_and_overflow() {
        for (x, y, width, height) in [
            (0, 0, 0, 1),
            (0, 0, 1, 0),
            (0, 0, TILE_SIDE + 1, 1),
            (0, 0, 1, TILE_SIDE + 1),
            (u32::MAX, 0, 1, 1),
            (0, u32::MAX, 1, 1),
        ] {
            assert!(std::panic::catch_unwind(|| TileRect::new(x, y, width, height)).is_err());
        }
        let rect = TileRect::new(
            u32::MAX - TILE_SIDE,
            u32::MAX - TILE_SIDE,
            TILE_SIDE,
            TILE_SIDE,
        );
        assert_eq!(rect.right(), u32::MAX);
        assert_eq!(rect.bottom(), u32::MAX);
    }

    #[test]
    fn compute_tile_rejects_rectangles_outside_its_image() {
        let spec = RenderSpec::new(1, 1, [0.0, 0.0], 1.0, 10).unwrap();
        for rect in [TileRect::new(1, 0, 1, 1), TileRect::new(0, 1, 1, 1)] {
            assert!(std::panic::catch_unwind(|| spec.compute_tile(rect, || false)).is_err());
        }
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
