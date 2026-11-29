//! Command-line options, usage, and formula search-path configuration.

use std::{ffi::OsString, io, path::PathBuf};

pub const USAGE: &str =
    "Usage: hyperfractal [FILE.params] [--render FILE.png] [--debug] [--formula-path DIR]...\n\
    Without --render, open the interactive viewer. With --render, save a PNG and exit.\n\
    --debug enables command line verbose output.\n\
    --formula-path sets ordered formula directories (repeatable; default: formulas).\n\
    FILE.params selects a saved parameter file.";

#[derive(Default, Debug)]
pub struct Options {
    pub params: Option<PathBuf>,
    pub render: Option<PathBuf>,
    pub help: bool,
    pub debug: bool,
    pub formula_paths: Vec<PathBuf>,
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
                Some("--formula-path") => {
                    let directory = args
                        .next()
                        .ok_or_else(|| argument_error("--formula-path needs a directory"))?;
                    if directory.is_empty() || directory.to_string_lossy().starts_with('-') {
                        return Err(argument_error("--formula-path needs a directory"));
                    }
                    options.formula_paths.push(directory.into());
                }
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

    pub fn search_path(&self) -> crate::formula::SearchPath {
        if self.formula_paths.is_empty() {
            crate::formula::SearchPath::default()
        } else {
            crate::formula::SearchPath::new(self.formula_paths.clone())
        }
    }
}

fn argument_error(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, format!("{message}\n{USAGE}"))
}

#[cfg(test)]
mod tests {
    use super::*;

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
            vec!["--formula-path"],
            vec!["--formula-path", "--debug"],
            vec!["--formula-path", ""],
        ] {
            assert!(parse(&args).is_err(), "{args:?}");
        }
    }

    #[test]
    fn formula_path_arguments_preserve_directory_order() {
        assert!(parse(&[]).unwrap().formula_paths.is_empty());
        assert_eq!(
            parse(&[
                "--formula-path",
                "custom",
                "foo.params",
                "--formula-path",
                "formulas"
            ])
            .unwrap()
            .formula_paths,
            [PathBuf::from("custom"), PathBuf::from("formulas")]
        );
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
}
