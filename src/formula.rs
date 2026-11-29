//! Formula-file lookup, analyzed-library caching, and parameter/function selections.

use std::{
    collections::{BTreeMap, HashMap},
    fs, io,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

use hyperfractal::compiler::{
    analyze,
    bindings::Bindings,
    builtins, parse,
    typed::{Constant, Definition, FormulaKind, FunctionParameterId, Parameter, ParameterId, Type},
    Limits, ParseOutput,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug)]
pub struct SearchPath {
    directories: Vec<PathBuf>,
}

impl Default for SearchPath {
    fn default() -> Self {
        Self::new([PathBuf::from("formulas")])
    }
}

impl SearchPath {
    pub fn new(directories: impl IntoIterator<Item = PathBuf>) -> Self {
        Self {
            directories: directories.into_iter().collect(),
        }
    }

    pub fn load(&self, file: &Path, relative_to: &Path) -> io::Result<Arc<Library>> {
        Library::load(&self.resolve(file, relative_to)?)
    }

    fn resolve(&self, file: &Path, relative_to: &Path) -> io::Result<PathBuf> {
        if file.file_name() != Some(file.as_os_str()) {
            return Ok(relative_to.join(file));
        }
        for directory in &self.directories {
            let candidate = directory.join(file);
            match fs::metadata(&candidate) {
                Ok(metadata) if metadata.is_file() => return Ok(candidate),
                Ok(_) => {
                    return Err(invalid(format!(
                        "Formula {} is not a regular file",
                        candidate.display()
                    )))
                }
                Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                Err(error) => {
                    return Err(io::Error::new(
                        error.kind(),
                        format!("Cannot inspect formula {}: {error}", candidate.display()),
                    ))
                }
            }
        }
        Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!(
                "Cannot find formula {} in search path: {}",
                file.display(),
                self.directories
                    .iter()
                    .map(|directory| directory.display().to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        ))
    }
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Input {
    pub file: PathBuf,
    pub entry: String,
    #[serde(default)]
    pub parameters: BTreeMap<String, Value>,
    #[serde(default)]
    pub functions: BTreeMap<String, String>,
}

impl Input {
    pub fn load(self, relative_to: &Path, search_path: &SearchPath) -> io::Result<Selection> {
        search_path.load(&self.file, relative_to)?.select(
            &self.entry,
            &self.parameters,
            &self.functions,
        )
    }
}

#[derive(Debug)]
pub struct Library {
    pub path: PathBuf,
    parsed: ParseOutput,
    definitions: Mutex<BTreeMap<String, Arc<Definition>>>,
}

impl Library {
    pub fn load(path: &Path) -> io::Result<Arc<Self>> {
        if path
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|s| ["cfrm", "ucl", "uxf", "ugr"].contains(&s.to_lowercase().as_str()))
        {
            return Err(invalid(
                "Only orbit formula libraries are supported for rendering",
            ));
        }
        let source = fs::read_to_string(path).map_err(|error| {
            io::Error::new(
                error.kind(),
                format!("Cannot read formula {}: {error}", path.display()),
            )
        })?;
        Self::from_source(path, &source)
    }

    fn from_source(path: &Path, source: &str) -> io::Result<Arc<Self>> {
        let parsed =
            parse(source, &Limits::default()).map_err(|error| invalid(error.to_string()))?;
        for diagnostic in &parsed.diagnostics {
            eprintln!("{}: {diagnostic}", path.display());
        }
        if parsed.formulas.is_empty() {
            return Err(invalid("Formula library has no entries"));
        }
        Ok(Arc::new(Self {
            path: path.to_owned(),
            parsed,
            definitions: Mutex::new(BTreeMap::new()),
        }))
    }
    pub fn entries(&self) -> Vec<&str> {
        self.parsed
            .formulas
            .iter()
            .map(|formula| formula.name.as_str())
            .collect()
    }
    pub fn select(
        self: &Arc<Self>,
        entry: &str,
        values: &BTreeMap<String, Value>,
        functions: &BTreeMap<String, String>,
    ) -> io::Result<Selection> {
        let matches: Vec<_> = self
            .parsed
            .formulas
            .iter()
            .filter(|formula| formula.name.to_lowercase() == entry.to_lowercase())
            .collect();
        if matches.len() != 1 {
            return Err(invalid(format!(
                "Formula entry '{entry}' is missing or ambiguous"
            )));
        }
        let formula = matches[0];
        let mut cache = self
            .definitions
            .lock()
            .map_err(|_| io::Error::other("Formula definition cache poisoned"))?;
        let definition = if let Some(definition) = cache.get(&formula.name) {
            Arc::clone(definition)
        } else {
            let definition =
                analyze(formula, &self.parsed.source, FormulaKind::Orbit).map_err(|errors| {
                    invalid(
                        errors
                            .iter()
                            .map(ToString::to_string)
                            .collect::<Vec<_>>()
                            .join("\n"),
                    )
                })?;
            for warning in definition.warnings() {
                eprintln!("{}::{}: {warning}", self.path.display(), formula.name);
            }
            let definition = Arc::new(definition);
            cache.insert(formula.name.clone(), Arc::clone(&definition));
            definition
        };
        let mut selection = Selection {
            library: Arc::clone(self),
            definition,
            values: HashMap::new(),
            choices: HashMap::new(),
        };
        for (name, value) in values {
            let parameter = selection
                .definition
                .parameters()
                .iter()
                .find(|p| p.name == parameter_name(name))
                .ok_or_else(|| invalid(format!("Unknown formula parameter '{name}'")))?;
            let value = json_value(parameter, value)?;
            if selection.values.insert(parameter.id, value).is_some() {
                return Err(invalid(format!("Duplicate formula parameter '{name}'")));
            }
        }
        for (name, value) in functions {
            let parameter = selection
                .definition
                .function_parameters()
                .iter()
                .find(|p| p.name == parameter_name(name))
                .ok_or_else(|| invalid(format!("Unknown function parameter '{name}'")))?;
            if selection
                .choices
                .insert(parameter.id, builtins::canonical_name(value))
                .is_some()
            {
                return Err(invalid(format!("Duplicate function parameter '{name}'")));
            }
        }
        selection
            .bindings()?
            .check_core_support()
            .map_err(io::Error::other)?;
        Ok(selection)
    }
}

#[derive(Clone, Debug)]
pub struct Selection {
    pub library: Arc<Library>,
    pub definition: Arc<Definition>,
    values: HashMap<ParameterId, Constant>,
    choices: HashMap<FunctionParameterId, String>,
}

impl Selection {
    pub fn input(&self) -> io::Result<Input> {
        self.bindings()?
            .check_core_support()
            .map_err(io::Error::other)?;
        let file = fs::canonicalize(&self.library.path).map_err(|error| {
            io::Error::new(
                error.kind(),
                format!(
                    "Cannot locate formula {}: {error}",
                    self.library.path.display()
                ),
            )
        })?;
        let mut parameters = BTreeMap::new();
        let number = |value| {
            serde_json::Number::from_f64(value)
                .map(Value::Number)
                .ok_or_else(|| invalid("Cannot save a non-finite formula parameter"))
        };
        for (id, value) in &self.values {
            let parameter = &self.definition.parameters()[id.0];
            let value = match value {
                Constant::Bool(value) => Value::Bool(*value),
                Constant::Int(value) => Value::from(*value),
                Constant::Float(value) => number(*value)?,
                Constant::Complex(value) => {
                    Value::Array(vec![number(value[0])?, number(value[1])?])
                }
                _ => return Err(invalid(format!("Cannot save parameter {}", parameter.name))),
            };
            parameters.insert(parameter.name.clone(), value);
        }
        Ok(Input {
            file,
            entry: self.definition.name().to_owned(),
            parameters,
            functions: self
                .choices
                .iter()
                .map(|(id, name)| {
                    (
                        self.definition.function_parameters()[id.0].name.clone(),
                        name.clone(),
                    )
                })
                .collect(),
        })
    }

    pub fn bindings(&self) -> io::Result<Bindings<'_>> {
        let mut values: Vec<_> = self
            .values
            .iter()
            .map(|(id, value)| (*id, value.clone()))
            .collect();
        let mut choices: Vec<_> = self
            .choices
            .iter()
            .map(|(id, name)| (*id, name.as_str()))
            .collect();
        values.sort_unstable_by_key(|(id, _)| id.0);
        choices.sort_unstable_by_key(|(id, _)| id.0);
        self.definition
            .bindings_with(&values, &choices)
            .map_err(io::Error::other)
    }
    pub fn value<'a>(&'a self, parameter: &'a Parameter) -> &'a Constant {
        self.values.get(&parameter.id).unwrap_or(&parameter.default)
    }
    pub fn function(&self, id: FunctionParameterId) -> &str {
        self.choices
            .get(&id)
            .map(String::as_str)
            .unwrap_or(&self.definition.function_parameters()[id.0].default)
    }
    pub fn with_value(&self, id: ParameterId, value: Constant) -> io::Result<Self> {
        let mut selection = self.clone();
        selection.values.insert(id, value);
        selection
            .bindings()?
            .check_core_support()
            .map_err(io::Error::other)?;
        Ok(selection)
    }
    pub fn with_function(&self, id: FunctionParameterId, name: &str) -> io::Result<Self> {
        let mut selection = self.clone();
        let parameter = self
            .definition
            .function_parameters()
            .get(id.0)
            .ok_or_else(|| invalid("Unknown function parameter"))?;
        let name = builtins::canonical_name(name);
        if name == parameter.default {
            selection.choices.remove(&id);
        } else {
            selection.choices.insert(id, name);
        }
        selection
            .bindings()?
            .check_core_support()
            .map_err(io::Error::other)?;
        Ok(selection)
    }
}

fn parameter_name(name: &str) -> String {
    format!("@{}", name.strip_prefix('@').unwrap_or(name).to_lowercase())
}
fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}
fn json_value(parameter: &Parameter, value: &Value) -> io::Result<Constant> {
    let error = || {
        invalid(format!(
            "{} requires a {} value",
            parameter.name,
            parameter.datatype.name()
        ))
    };
    match parameter.datatype {
        Type::Bool => value.as_bool().map(Constant::Bool).ok_or_else(error),
        Type::Int => {
            if let Some(name) = value.as_str() {
                return parameter
                    .enumeration
                    .iter()
                    .position(|item| item.to_lowercase() == name.to_lowercase())
                    .and_then(|index| i32::try_from(index).ok())
                    .map(Constant::Int)
                    .ok_or_else(error);
            }

            value
                .as_i64()
                .and_then(|value| i32::try_from(value).ok())
                .map(Constant::Int)
                .ok_or_else(error)
        }
        Type::Float => value.as_f64().map(Constant::Float).ok_or_else(error),
        Type::Complex => {
            let values = value
                .as_array()
                .filter(|values| values.len() == 2)
                .ok_or_else(error)?;
            Ok(Constant::Complex([
                values[0].as_f64().ok_or_else(error)?,
                values[1].as_f64().ok_or_else(error)?,
            ]))
        }
        _ => Err(invalid(format!(
            "{} is not an editable core parameter",
            parameter.name
        ))),
    }
}

#[cfg(test)]
pub(crate) fn standard_library() -> Arc<Library> {
    static LIBRARY: std::sync::LazyLock<Arc<Library>> = std::sync::LazyLock::new(|| {
        SearchPath::new([Path::new(env!("CARGO_MANIFEST_DIR")).join("formulas")])
            .load(Path::new("gf4d.frm"), Path::new("."))
            .unwrap()
    });
    Arc::clone(&LIBRARY)
}

#[cfg(test)]
pub(crate) fn fixture_library() -> Arc<Library> {
    Library::load(
        &Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests")
            .join("fixtures")
            .join("formula_controls.frm"),
    )
    .unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn named_json_bindings_validate_and_reuse_the_analyzed_definition() {
        let library = fixture_library();
        let values = serde_json::from_value(serde_json::json!({
            "SCALE":1.2,"offset":[0.1,-0.2],"limit":7,"enabled":true,"mode":"Solid"
        }))
        .unwrap();
        let functions = serde_json::from_value(serde_json::json!({"WARP":"CoS"})).unwrap();
        let selection = library.select("dynamic", &values, &functions).unwrap();
        let original = library
            .select("Dynamic", &Default::default(), &Default::default())
            .unwrap();
        assert!(Arc::ptr_eq(&selection.definition, &original.definition));
        let scale = original
            .definition
            .parameters()
            .iter()
            .find(|p| p.name == "@scale")
            .unwrap();
        assert_eq!(selection.value(scale), &Constant::Float(1.2));
        assert_eq!(original.value(scale), &Constant::Float(1.0));
        assert!(selection
            .with_value(scale.id, Constant::Float(0.0))
            .is_err());
        for values in [
            serde_json::json!({"scale":0}),
            serde_json::json!({"offset":[1]}),
            serde_json::json!({"enabled":1}),
            serde_json::json!({"limit":1.5}),
            serde_json::json!({"limit":2147483648u64}),
            serde_json::json!({"mode":"missing"}),
            serde_json::json!({"mode":2}),
            serde_json::json!({"typo":1}),
            serde_json::json!({"scale":1,"@SCALE":1}),
        ] {
            assert!(
                library
                    .select(
                        "Dynamic",
                        &serde_json::from_value(values.clone()).unwrap(),
                        &Default::default()
                    )
                    .is_err(),
                "{values}"
            );
        }
        for functions in [
            serde_json::json!({"warp":"missing"}),
            serde_json::json!({"typo":"sin"}),
            serde_json::json!({"warp":"sin","@WARP":"cos"}),
        ] {
            assert!(library
                .select(
                    "Dynamic",
                    &Default::default(),
                    &serde_json::from_value(functions).unwrap()
                )
                .is_err());
        }
        assert!(library
            .select("missing", &Default::default(), &Default::default())
            .is_err());
        let warp = original.definition.function_parameters()[0].id;
        let changed = original.with_function(warp, "cos").unwrap();
        assert_eq!(
            changed
                .with_function(warp, "sin")
                .unwrap()
                .bindings()
                .unwrap()
                .functions(),
            original.bindings().unwrap().functions()
        );
    }
}
