mod app;
mod escape;
mod fractal;
// The scalar IR generator is reused; the single-pixel wrapper remains for examples/tests.
#[cfg_attr(not(test), allow(dead_code))]
mod jit;
mod jit4;
mod render;

use dear_app::{run, AppConfig, RedrawMode, RunError};

use app::FractalApp;
use fractal::RenderSpec;

fn main() -> Result<(), RunError> {
    let config = AppConfig {
        window_title: "Hyperfractal".to_owned(),
        window_size: (800.0, 600.0),
        clear_color: [0.1, 0.1, 0.1, 1.0],
        redraw: RedrawMode::Wait,
        ..Default::default()
    };

    run(config, FractalApp::new(RenderSpec::mandelbrot()))
}
