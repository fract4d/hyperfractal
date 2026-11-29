use std::{
    ffi::OsString,
    fs::File,
    io,
    path::{Path, PathBuf},
};

use serde::Deserialize;

use crate::{escape::Fractal, fractal::RenderSpec};

pub const USAGE: &str = "Usage: hyperfractal [FILE.params] [--render FILE.png] [--debug]\n\
    Without --render, open the interactive viewer. With --render, save a PNG and exit.\n\
    --debug enables render-completion timing messages in the viewer.\n\
    FILE.params selects either a builtin function or a formula file/entry with bindings.";

#[derive(Default, Debug)]
pub struct Options {
    pub params: Option<PathBuf>,
    pub render: Option<PathBuf>,
    pub help: bool,
    pub debug: bool,
}

impl Options {
    pub fn parse(args: impl IntoIterator<Item = OsString>) -> io::Result<Self> {
        let mut options = Self::default();
        let mut args = args.into_iter();
        let mut positional_only = false;
        while let Some(arg) = args.next() {
            match arg.to_str().filter(|_| !positional_only) {
                Some("--") => positional_only = true,
                Some("--help" | "-h") => options.help = true,
                Some("--debug") => options.debug = true,
                Some("--render") => {
                    if options.render.is_some() {
                        return Err(argument_error("--render was specified more than once"));
                    }
                    let path = args
                        .next()
                        .ok_or_else(|| argument_error("--render needs an output path"))?;
                    if path.is_empty() || path.to_string_lossy().starts_with('-') {
                        return Err(argument_error("--render needs an output path"));
                    }
                    options.render = Some(path.into());
                }
                Some(value) if value.starts_with('-') => {
                    return Err(argument_error(&format!("Unknown option: {value}")));
                }
                _ => {
                    if options.params.is_some() || arg.is_empty() {
                        return Err(argument_error("Expected at most one parameter file"));
                    }
                    options.params = Some(arg.into());
                }
            }
        }
        Ok(options)
    }

    pub fn load_spec(&self) -> io::Result<RenderSpec> {
        let Some(path) = &self.params else {
            return Ok(RenderSpec::mandelbrot());
        };
        let file = File::open(path).map_err(|error| {
            io::Error::new(
                error.kind(),
                format!("Cannot read {}: {error}", path.display()),
            )
        })?;
        let parameters: Parameters = serde_json::from_reader(file).map_err(|error| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Invalid parameters in {}: {error}", path.display()),
            )
        })?;
        parameters
            .into_spec_at(path.parent().unwrap_or_else(|| Path::new(".")))
            .map_err(|error| {
                io::Error::new(
                    error.kind(),
                    format!("Invalid parameters in {}: {error}", path.display()),
                )
            })
    }
}

fn argument_error(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, format!("{message}\n{USAGE}"))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Parameters {
    x: f64,
    y: f64,
    width: f64,
    xsize: u32,
    ysize: u32,
    #[serde(default)]
    function: Option<Function>,
    #[serde(default)]
    formula: Option<crate::formula::Input>,
    #[serde(default = "default_iterations")]
    iterations: u32,
}

#[derive(Deserialize)]
enum Function {
    #[serde(rename = "mandelbrot", alias = "Mandelbrot")]
    Mandelbrot,
    #[serde(rename = "burning_ship", alias = "Burning Ship")]
    BurningShip,
}

fn default_iterations() -> u32 {
    1000
}

impl Parameters {
    #[cfg(test)]
    fn into_spec(self) -> io::Result<RenderSpec> {
        self.into_spec_at(Path::new("."))
    }
    fn into_spec_at(self, base: &Path) -> io::Result<RenderSpec> {
        let spec = RenderSpec::new(
            self.xsize,
            self.ysize,
            [self.x, self.y],
            self.width,
            self.iterations,
        )?;
        match (self.function, self.formula) {
            (Some(function), None) => Ok(spec.with_fractal(match function {
                Function::Mandelbrot => Fractal::Mandelbrot,
                Function::BurningShip => Fractal::BurningShip,
            })),
            (None, Some(formula)) => spec.with_formula(formula.load(base)?),
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Specify exactly one of function or formula",
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU32;

    fn parse(args: &[&str]) -> io::Result<Options> {
        Options::parse(args.iter().map(OsString::from))
    }

    #[test]
    fn command_line_selects_viewer_or_file_rendering() {
        assert!(parse(&[]).unwrap().params.is_none());
        for args in [
            vec!["foo.params", "--render", "foo.png"],
            vec!["--render", "foo.png", "foo.params"],
        ] {
            let options = parse(&args).unwrap();
            assert_eq!(options.params.unwrap(), PathBuf::from("foo.params"));
            assert_eq!(options.render.unwrap(), PathBuf::from("foo.png"));
        }
        assert!(parse(&["--help"]).unwrap().help);
        assert_eq!(
            parse(&["--", "-view.params"]).unwrap().params.unwrap(),
            PathBuf::from("-view.params")
        );
        for args in [
            vec!["--render"],
            vec!["--render", "--help"],
            vec!["--render", "a.png", "--render", "b.png"],
            vec!["a.params", "b.params"],
            vec!["--unknown"],
        ] {
            assert!(parse(&args).is_err(), "{args:?}");
        }
    }

    #[test]
    fn debug_is_opt_in_and_combines_with_parameter_and_render_arguments() {
        assert!(!parse(&[]).unwrap().debug);
        for args in [
            vec!["--debug"],
            vec!["--debug", "foo.params"],
            vec!["foo.params", "--debug"],
            vec!["foo.params", "--render", "foo.png", "--debug"],
        ] {
            assert!(parse(&args).unwrap().debug, "{args:?}");
        }
        assert!(parse(&["--render", "--debug"]).is_err());
    }

    #[test]
    fn json_parameters_define_the_view_and_fractal() {
        for (function, fractal, count) in [
            ("mandelbrot", Fractal::Mandelbrot, 3),
            ("Burning Ship", Fractal::BurningShip, 0),
        ] {
            let json = format!(
                r#"{{"x":-1,"y":-1,"width":0.01,"xsize":3,"ysize":1,"function":"{function}"}}"#
            );
            let parameters: Parameters = serde_json::from_str(&json).unwrap();
            assert_eq!(parameters.iterations, 1000);
            let spec = parameters.into_spec().unwrap();
            assert_eq!(
                (spec.width(), spec.height(), spec.fractal()),
                (3, 1, fractal)
            );
            let pixels = spec.compute_tile(
                spec.tile(0).unwrap(),
                &AtomicU32::new(0),
                |points, limit, flag| {
                    assert_eq!(points[1], [-1.0, -1.0]);
                    assert_eq!(limit, 1000);
                    assert!((points[1][0] - points[0][0] - 0.01 / 3.0).abs() < f64::EPSILON);
                    let counts = fractal.escape4()(points, limit, flag).unwrap();
                    assert_eq!(counts[1], count);
                    Some(counts)
                },
            );
            assert!(pixels.is_some());
        }
    }

    #[test]
    fn rejects_malformed_unknown_and_invalid_parameters() {
        let valid = serde_json::json!({"x":0,"y":0,"width":3.5,"xsize":10,"ysize":7,"function":"burning_ship","iterations":200});
        assert_eq!(
            serde_json::from_value::<Parameters>(valid.clone())
                .unwrap()
                .iterations,
            200
        );
        for (key, value) in [
            ("xsize", serde_json::json!(0)),
            ("ysize", serde_json::json!(4097)),
            ("width", serde_json::json!(-1)),
            ("iterations", serde_json::json!(0)),
        ] {
            let mut invalid = valid.clone();
            invalid[key] = value;
            assert!(serde_json::from_value::<Parameters>(invalid)
                .unwrap()
                .into_spec()
                .is_err());
        }
        for (key, value) in [
            ("function", serde_json::json!("unknown")),
            ("xsize", serde_json::json!(1.5)),
            ("typo", serde_json::json!(1)),
        ] {
            let mut invalid = valid.clone();
            invalid[key] = value;
            assert!(serde_json::from_value::<Parameters>(invalid).is_err());
        }
        let mut missing = valid.clone();
        missing.as_object_mut().unwrap().remove("x");
        assert!(serde_json::from_value::<Parameters>(missing).is_err());
        assert!(serde_json::from_str::<Parameters>("{").is_err());
    }
}
