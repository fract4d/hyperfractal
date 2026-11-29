mod app;
mod cli;
#[cfg(test)]
mod escape;
mod formula;
mod fractal;
// Historical hard-coded kernels remain as reference tests and standalone benchmarks.
#[cfg(test)]
mod jit;
#[cfg(test)]
mod jit4;
mod render;

use std::{
    fs::File,
    io::{self, BufWriter},
    process::ExitCode,
    thread,
};

use dear_app::{run, AppConfig, RedrawMode};

use app::FractalApp;
use render::RenderEngine;

fn main() -> ExitCode {
    match execute() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("hyperfractal: {error}");
            ExitCode::FAILURE
        }
    }
}

fn execute() -> Result<(), Box<dyn std::error::Error>> {
    let options = cli::Options::parse(std::env::args_os().skip(1))?;
    if options.help {
        println!("{}", cli::USAGE);
        return Ok(());
    }
    let spec = options.load_spec()?;
    if let Some(path) = options.render {
        let workers = thread::available_parallelism()?
            .get()
            .saturating_sub(1)
            .max(1);
        let mut engine = RenderEngine::new(workers, || {})?;
        let image = engine.render_complete(spec)?;
        engine.shutdown()?;
        let result = File::create(&path).and_then(|file| image.write_png(BufWriter::new(file)));
        result.map_err(|error| {
            io::Error::new(
                error.kind(),
                format!("Cannot save {}: {error}", path.display()),
            )
        })?;
        println!(
            "Saved {} ({} x {})",
            path.display(),
            image.spec.width(),
            image.spec.height()
        );
        return Ok(());
    }
    let config = AppConfig {
        window_title: "Hyperfractal".to_owned(),
        window_size: (800.0, 600.0),
        clear_color: [0.1, 0.1, 0.1, 1.0],
        redraw: RedrawMode::Wait,
        ..Default::default()
    };

    let search_path = options.search_path();
    run(
        config,
        FractalApp::new(spec, options.debug).with_params_file(options.params, search_path),
    )?;
    Ok(())
}
