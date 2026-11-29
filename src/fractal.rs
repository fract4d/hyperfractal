use std::{
    io,
    sync::atomic::{AtomicU32, Ordering},
};

pub(crate) type Points = [[f64; 2]; 4];
pub(crate) type Counts = Option<[u32; 4]>;

pub const MAX_DIMENSION: u32 = 4096;
pub const TILE_SIDE: u32 = 64;

/// Immutable image dimensions, formula selection, and view parameters shared by workers.
#[derive(Clone, Debug)]
pub struct RenderSpec {
    width: u32,
    height: u32,
    byte_len: usize,
    center: [f64; 2],
    span: f64,
    iterations: u32,
    formula: crate::formula::Selection,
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
        formula: crate::formula::Selection,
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
        i32::try_from(iterations).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "Formula iteration limit exceeds signed 32-bit range",
            )
        })?;
        if !(3.5 / span).is_finite() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Formula magnification exceeds finite range",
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
            formula,
        })
    }

    pub fn default_view(formula: crate::formula::Selection) -> io::Result<Self> {
        Self::new(1024, 768, [-0.5, 0.0], 3.5, 1000, formula)
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub(crate) fn formula(&self) -> &crate::formula::Selection {
        &self.formula
    }

    pub(crate) fn with_formula(mut self, formula: crate::formula::Selection) -> Self {
        self.formula = formula;
        self
    }

    pub(crate) fn formula_context(&self) -> hyperfractal::compiler::scalar::Context {
        hyperfractal::compiler::scalar::Context {
            center: self.center,
            magnification: 3.5 / self.span,
            maxiter: i32::try_from(self.iterations).expect("validated formula iteration limit"),
            ..Default::default()
        }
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
            self.formula.clone(),
        )
    }

    fn coordinate(&self, x: f64, y: f64) -> [f64; 2] {
        let step = self.span / f64::from(self.width);
        [
            self.center[0] + (x - f64::from(self.width) / 2.0) * step,
            self.center[1] - (y - f64::from(self.height) / 2.0) * step,
        ]
    }

    #[cfg(test)]
    pub(crate) fn compute_tile(
        &self,
        rect: TileRect,
        cancelled: &AtomicU32,
        escape4: impl Fn(&Points, u32, &AtomicU32) -> Counts,
    ) -> Option<Vec<u8>> {
        self.compute_tile_checked(rect, cancelled, |points, limit, flag| {
            Ok(escape4(points, limit, flag))
        })
        .expect("An infallible evaluator cannot fail")
    }

    pub(crate) fn compute_tile_checked(
        &self,
        rect: TileRect,
        cancelled: &AtomicU32,
        escape4: impl Fn(&Points, u32, &AtomicU32) -> io::Result<Counts>,
    ) -> io::Result<Option<Vec<u8>>> {
        assert!(
            rect.right() <= self.width && rect.bottom() <= self.height,
            "Tile rectangle exceeds image bounds"
        );
        let mut pixels = Vec::with_capacity((rect.width * rect.height * 4) as usize);
        for y in rect.y..rect.bottom() {
            if cancelled.load(Ordering::Relaxed) != 0 {
                return Ok(None);
            }
            for x in (rect.x..rect.right()).step_by(4) {
                let length = (rect.right() - x).min(4) as usize;
                // Pad a short batch with its last valid pixel; ignore the extra counts.
                let points = std::array::from_fn(|lane| {
                    self.coordinate(
                        f64::from(x) + lane.min(length - 1) as f64 + 0.5,
                        f64::from(y) + 0.5,
                    )
                });
                let Some(counts) = escape4(&points, self.iterations, cancelled)? else {
                    return Ok(None);
                };
                for iterations in counts.into_iter().take(length) {
                    let color = if iterations == 0 {
                        [0, 0, 0, 255]
                    } else {
                        let shade = iterations as u8;
                        [
                            shade.wrapping_mul(9),
                            shade.wrapping_mul(5),
                            80u8.wrapping_add(shade.wrapping_mul(13)),
                            255,
                        ]
                    };
                    pixels.extend_from_slice(&color);
                }
            }
        }
        Ok(Some(pixels))
    }
}

#[cfg(test)]
pub(crate) fn test_spec(
    width: u32,
    height: u32,
    center: [f64; 2],
    span: f64,
    iterations: u32,
) -> io::Result<RenderSpec> {
    RenderSpec::new(
        width,
        height,
        center,
        span,
        iterations,
        crate::formula::standard_library().select(
            "Mandelbrot",
            &Default::default(),
            &Default::default(),
        )?,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::escape::escape4 as native_escape4;

    #[test]
    fn switching_fractals_preserves_the_view_and_zoom_keeps_the_choice() {
        let original = test_spec(137, 79, [-1.5, -0.5], 1.25, 200).unwrap();
        let ship = original.clone().with_formula(
            crate::formula::standard_library()
                .select("Burning Ship", &Default::default(), &Default::default())
                .unwrap(),
        );
        assert_eq!(
            (
                ship.width,
                ship.height,
                ship.center,
                ship.span,
                ship.iterations,
                ship.byte_len
            ),
            (
                original.width,
                original.height,
                original.center,
                original.span,
                original.iterations,
                original.byte_len
            ),
        );
        let zoomed = ship.zoom_at([0.25, 0.75], 0.5).unwrap();
        assert_eq!(zoomed.formula().definition.name(), "Burning Ship");
        assert!(std::sync::Arc::ptr_eq(
            &ship.formula().definition,
            &zoomed.formula().definition
        ));
        assert_eq!(
            zoomed.center,
            original.coordinate(0.25 * 137.0, 0.75 * 79.0)
        );
        assert_eq!(zoomed.span, original.span * 0.5);
        assert_eq!(original.formula().definition.name(), "Mandelbrot");
    }

    #[test]
    fn compute_tile_batches_rows_and_pads_only_unused_lanes() {
        let spec = test_spec(7, 3, [0.0, 0.0], 7.0, 10).unwrap();
        let calls = std::cell::RefCell::new(Vec::new());
        let pixels = spec
            .compute_tile(
                TileRect::new(1, 1, 5, 2),
                &AtomicU32::new(0),
                |points, _, _| {
                    calls.borrow_mut().push(*points);
                    Some([1, 2, 3, 4])
                },
            )
            .unwrap();
        assert_eq!(pixels.len(), 5 * 2 * 4);
        let calls = calls.into_inner();
        assert_eq!(calls.len(), 4);
        for (row, batches) in calls.as_chunks::<2>().0.iter().enumerate() {
            let y = 1.5 + row as f64;
            assert_eq!(
                batches[0],
                std::array::from_fn(|lane| { spec.coordinate(1.5 + lane as f64, y) })
            );
            assert_eq!(batches[1], [spec.coordinate(5.5, y); 4]);
        }
    }

    #[test]
    fn pixel_centers_preserve_aspect_and_imaginary_axis_orientation() {
        let spec = test_spec(4, 2, [0.0, 0.0], 4.0, 10).unwrap();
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
            (1, 1, [0.0, 0.0], 1.0, u32::MAX),
            (1, 1, [0.0, 0.0], f64::from_bits(1), 1),
            (1, 4096, [0.0, 0.0], f64::MAX, 1),
        ] {
            assert!(test_spec(width, height, center, span, iterations).is_err());
        }
    }

    #[test]
    fn zoom_recenters_on_the_clicked_point_and_preserves_render_settings() {
        let spec = test_spec(800, 400, [1.0, -2.0], 8.0, 37).unwrap();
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
        for (span, scale) in [(f64::MAX, 2.0), (2e-308, 0.5)] {
            let spec = test_spec(1, 1, [0.0, 0.0], span, 10).unwrap();
            assert!(spec.zoom_at([0.5, 0.5], scale).is_err());
        }
    }

    #[test]
    fn selected_rectangle_fills_the_new_view() {
        let spec = test_spec(800, 400, [1.0, -2.0], 8.0, 37).unwrap();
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
        let spec = test_spec(1, 1, [0.0, 0.0], 1.0, 10).unwrap();
        for rect in [TileRect::new(1, 0, 1, 1), TileRect::new(0, 1, 1, 1)] {
            assert!(std::panic::catch_unwind(|| spec.compute_tile(
                rect,
                &AtomicU32::new(0),
                native_escape4
            ))
            .is_err());
        }
    }
}
