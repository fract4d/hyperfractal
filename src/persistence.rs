//! Parameter-file parsing and saving, with shared atomic file writes.

use std::{
    fs::{self, File, OpenOptions},
    io::{self, Write},
    path::Path,
    sync::atomic::{AtomicU64, Ordering},
};

#[cfg(test)]
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::fractal::RenderSpec;

pub fn load_params(
    path: &Path,
    search_path: &crate::formula::SearchPath,
) -> io::Result<RenderSpec> {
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
        .into_spec_at(path.parent().unwrap_or_else(|| Path::new(".")), search_path)
        .map_err(|error| {
            io::Error::new(
                error.kind(),
                format!("Invalid parameters in {}: {error}", path.display()),
            )
        })
}

pub fn save_params(path: &Path, spec: &RenderSpec) -> io::Result<()> {
    let center = spec.center();
    let parameters = Parameters {
        x: center[0],
        y: center[1],
        width: spec.span(),
        xsize: spec.width(),
        ysize: spec.height(),
        iterations: spec.iterations(),
        function: None,
        formula: Some(spec.formula().input()?),
    };
    let mut bytes = serde_json::to_vec_pretty(&parameters).map_err(io::Error::other)?;
    bytes.push(b'\n');
    write_atomic(path, |file| file.write_all(&bytes))
}

pub fn write_atomic(
    path: &Path,
    write: impl FnOnce(&mut File) -> io::Result<()>,
) -> io::Result<()> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let temporary = path.with_extension(format!(
        "tmp-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let result = (|| {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary)?;
        let result = write(&mut file).and_then(|_| file.sync_all());
        drop(file);
        let result = result.and_then(|_| fs::rename(&temporary, path));
        if result.is_err() {
            if let Err(error) = fs::remove_file(&temporary) {
                eprintln!("Cannot clean up {}: {error}", temporary.display());
            }
        }
        result
    })();
    result.map_err(|error| {
        io::Error::new(
            error.kind(),
            format!("Cannot save {}: {error}", path.display()),
        )
    })
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Parameters {
    x: f64,
    y: f64,
    width: f64,
    xsize: u32,
    ysize: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    function: Option<Function>,
    #[serde(default)]
    formula: Option<crate::formula::Input>,
    #[serde(default = "default_iterations")]
    iterations: u32,
}

#[derive(Deserialize, Serialize)]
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
        self.into_spec_at(Path::new("."), &crate::formula::SearchPath::default())
    }
    fn into_spec_at(
        self,
        base: &Path,
        search_path: &crate::formula::SearchPath,
    ) -> io::Result<RenderSpec> {
        let selection = match (self.function, self.formula) {
            (Some(function), None) => {
                let entry = match function {
                    Function::Mandelbrot => "Mandelbrot",
                    Function::BurningShip => "Burning Ship",
                };
                search_path
                    .load(Path::new("gf4d.frm"), Path::new("."))?
                    .select(entry, &Default::default(), &Default::default())?
            }
            (None, Some(formula)) => formula.load(base, search_path)?,
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "Specify exactly one of function or formula",
                ))
            }
        };
        RenderSpec::new(
            self.xsize,
            self.ysize,
            [self.x, self.y],
            self.width,
            self.iterations,
            selection,
        )
    }
}

#[cfg(test)]
pub(crate) struct TestFile(pub PathBuf);

#[cfg(test)]
impl TestFile {
    pub fn new(extension: &str) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        Self(std::env::temp_dir().join(format!(
            "hyperfractal-save-{}-{}.{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed),
            extension
        )))
    }
}

#[cfg(test)]
impl Drop for TestFile {
    fn drop(&mut self) {
        if let Err(error) = fs::remove_file(&self.0) {
            if error.kind() != io::ErrorKind::NotFound {
                eprintln!("Cannot clean up {}: {error}", self.0.display());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hyperfractal::compiler::scalar::{Kernel, FATE_INSIDE};
    use std::sync::atomic::AtomicU32;

    #[test]
    fn saving_parameters_round_trips_the_view_and_all_core_values_and_function_overrides() {
        use hyperfractal::compiler::typed::Constant;
        let library = crate::formula::fixture_library();
        let selection = library
            .select("Dynamic", &Default::default(), &Default::default())
            .unwrap();
        let mut changed = selection.clone();
        for (name, value) in [
            ("@scale", Constant::Float(1.25)),
            ("@offset", Constant::Complex([0.125, -0.25])),
            ("@limit", Constant::Int(7)),
            ("@enabled", Constant::Bool(false)),
            ("@mode", Constant::Int(1)),
        ] {
            let id = selection
                .definition
                .parameters()
                .iter()
                .find(|p| p.name == name)
                .unwrap()
                .id;
            changed = changed.with_value(id, value).unwrap();
        }
        changed = changed
            .with_function(selection.definition.function_parameters()[0].id, "cos")
            .unwrap();
        let spec = RenderSpec::new(19, 11, [1.25, -0.5], 0.75, 77, changed).unwrap();
        let file = TestFile::new("params");
        save_params(&file.0, &spec).unwrap();
        let loaded = load_params(&file.0, &crate::formula::SearchPath::default()).unwrap();
        assert_eq!(
            (
                loaded.width(),
                loaded.height(),
                loaded.center(),
                loaded.span(),
                loaded.iterations()
            ),
            (19, 11, [1.25, -0.5], 0.75, 77)
        );
        for parameter in spec
            .formula()
            .definition
            .parameters()
            .iter()
            .filter(|p| p.datatype.is_core())
        {
            let restored = loaded
                .formula()
                .definition
                .parameters()
                .iter()
                .find(|p| p.name == parameter.name)
                .unwrap();
            assert_eq!(
                loaded.formula().value(restored),
                spec.formula().value(parameter)
            );
        }
        assert_eq!(
            loaded
                .formula()
                .function(loaded.formula().definition.function_parameters()[0].id),
            "cos"
        );
        let json: serde_json::Value = serde_json::from_slice(&fs::read(&file.0).unwrap()).unwrap();
        assert!(json.get("function").is_none());
        assert!(Path::new(json["formula"]["file"].as_str().unwrap()).is_absolute());
    }

    #[test]
    fn failed_writes_do_not_replace_existing_files() {
        let file = TestFile::new("params");
        fs::write(&file.0, b"original").unwrap();
        assert!(write_atomic(&file.0, |output| {
            output.write_all(b"partial")?;
            Err(io::Error::other("test write failure"))
        })
        .is_err());
        assert_eq!(fs::read(&file.0).unwrap(), b"original");
    }

    #[test]
    fn saving_does_not_turn_legacy_source_defaults_into_invalid_overrides() {
        let formula = TestFile::new("frm");
        let params = TestFile::new("params");
        fs::write(&formula.0, "LegacyDefault {\nloop:\nz=#pixel\nbailout:\nfalse\ndefault:\nfloat param threshold\n default=0\n min=1\nendparam\n}\n").unwrap();
        let selection = crate::formula::Library::load(&formula.0)
            .unwrap()
            .select("LegacyDefault", &Default::default(), &Default::default())
            .unwrap();
        let spec = RenderSpec::new(1, 1, [0.0, 0.0], 1.0, 2, selection).unwrap();
        save_params(&params.0, &spec).unwrap();
        let restored = load_params(&params.0, &crate::formula::SearchPath::default()).unwrap();
        assert_eq!(restored.formula().definition.name(), "LegacyDefault");
    }

    #[test]
    fn json_parameters_define_the_view_and_fractal() {
        for (function, entry, count) in [
            ("mandelbrot", "Mandelbrot", 3),
            ("Burning Ship", "Burning Ship", 0),
        ] {
            let json = format!(
                r#"{{"x":-1,"y":-1,"width":0.01,"xsize":3,"ysize":1,"function":"{function}"}}"#
            );
            let parameters: Parameters = serde_json::from_str(&json).unwrap();
            assert_eq!(parameters.iterations, 1000);
            let spec = parameters.into_spec().unwrap();
            assert_eq!(
                (
                    spec.width(),
                    spec.height(),
                    spec.formula().definition.name()
                ),
                (3, 1, entry)
            );
            let bindings = spec.formula().bindings().unwrap();
            let kernel = Kernel::compile(&bindings).unwrap();
            let parameters = kernel.parameter_block(&bindings).unwrap();
            let pixels = spec.compute_tile(
                spec.tile(0).unwrap(),
                &AtomicU32::new(0),
                |points, limit, flag| {
                    assert_eq!(points[1], [-1.0, -1.0]);
                    assert_eq!(limit, 1000);
                    assert!((points[1][0] - points[0][0] - 0.01 / 3.0).abs() < f64::EPSILON);
                    let counts = points.map(|pixel| {
                        let result = kernel
                            .call(
                                &hyperfractal::compiler::scalar::Context {
                                    pixel,
                                    ..spec.formula_context()
                                },
                                &parameters,
                                flag,
                            )
                            .unwrap();
                        if result.fate & FATE_INSIDE != 0 {
                            0
                        } else {
                            (result.numiter + 1) as u32
                        }
                    });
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
