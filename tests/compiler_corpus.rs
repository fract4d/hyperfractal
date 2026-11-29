//! Validates compatibility corpus integrity, manifests, and legacy oracle fixtures.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::PathBuf,
};

use serde::Deserialize;
use serde_json::Value;
use sha2::{Digest, Sha256};

#[derive(Debug, Deserialize)]
struct Manifest {
    schema_version: u32,
    files: Vec<FormulaFile>,
    oracle_source_sha256: BTreeMap<String, String>,
}

#[derive(Debug, Deserialize)]
struct FormulaFile {
    path: String,
    bytes: usize,
    sha256: String,
    kind: String,
    entries: Vec<Entry>,
}

#[derive(Debug, Deserialize)]
struct Entry {
    id: String,
    name: String,
    line: usize,
    header: String,
    parameters: Vec<Parameter>,
    function_parameters: Vec<FunctionParameter>,
    parameter_schema_complete: bool,
    parse: Stage,
    analyze: Stage,
    generate_c: Stage,
    native_execution: String,
    rust_backend: String,
    node_counts: BTreeMap<String, usize>,
}

#[derive(Debug, Deserialize)]
struct Stage {
    status: String,
    diagnostics: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct Parameter {
    name: String,
    datatype: String,
    default: Value,
    metadata: BTreeMap<String, Value>,
}

#[derive(Debug, Deserialize)]
struct FunctionParameter {
    name: String,
    arguments: Vec<String>,
    return_type: String,
    default: String,
    choices: Vec<String>,
}

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("compiler_corpus")
}

fn json(name: &str) -> Value {
    serde_json::from_slice(&fs::read(root().join(name)).expect("read corpus fixture"))
        .expect("valid corpus JSON")
}

fn manifest() -> Manifest {
    serde_json::from_value(json("manifest.json")).expect("valid manifest schema")
}

#[test]
fn libraries_match_entry_manifest_and_source_fingerprints() {
    let manifest = manifest();
    let coverage = json("coverage.json");
    assert_eq!(manifest.schema_version, 1);
    assert_eq!(manifest.files.len(), coverage["formula_files"]);
    let mut paths = BTreeSet::new();
    let mut identities = BTreeSet::new();
    for file in &manifest.files {
        assert!(paths.insert(file.path.clone()), "duplicate file identity");
        let formulas = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("formulas");
        let data = fs::read(formulas.join(&file.path)).expect("read formula source");
        assert_eq!(data.len(), file.bytes, "{}", file.path);
        assert_eq!(
            Sha256::digest(&data)
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect::<String>(),
            file.sha256,
            "{}",
            file.path
        );
        let source = std::str::from_utf8(&data).expect("UTF-8 formula source");
        let expected_kind = match PathBuf::from(&file.path)
            .extension()
            .unwrap()
            .to_str()
            .unwrap()
        {
            "frm" | "ufm" => "orbit",
            "cfrm" | "ucl" => "coloring",
            "uxf" => "transform",
            other => panic!("unclassified formula extension: {other}"),
        };
        assert_eq!(file.kind, expected_kind);
        for entry in &file.entries {
            assert_eq!(entry.id, format!("{}::{}", file.path, entry.name));
            assert!(
                identities.insert(entry.id.clone()),
                "duplicate entry {}",
                entry.id
            );
            assert!(entry.line > 0, "{}", entry.id);
            assert_eq!(
                source.lines().nth(entry.line - 1),
                Some(entry.header.as_str()),
                "{}",
                entry.id
            );
            assert!(entry.header.contains(&entry.name), "{}", entry.id);
        }
    }
    let actual: BTreeSet<_> =
        fs::read_dir(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("formulas"))
            .expect("read corpus directory")
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect();
    assert_eq!(paths, actual, "missing or untracked formula files");
    assert_eq!(identities.len(), coverage["formula_entries"]);
}

#[test]
fn outcomes_and_feature_matrix_preserve_expected_diagnostics() {
    let manifest = manifest();
    let coverage = json("coverage.json");
    let mut diagnostics = BTreeMap::new();
    let mut stages: BTreeMap<&str, BTreeMap<&str, usize>> = BTreeMap::new();
    let mut features: BTreeMap<&str, (usize, usize)> = BTreeMap::new();
    for entry in manifest.files.iter().flat_map(|file| &file.entries) {
        for (name, stage) in [
            ("parse", &entry.parse),
            ("analyze", &entry.analyze),
            ("generate_c", &entry.generate_c),
        ] {
            assert!(matches!(
                stage.status.as_str(),
                "success" | "diagnostic" | "not_run"
            ));
            assert_eq!(
                stage.status == "diagnostic",
                !stage.diagnostics.is_empty(),
                "{}",
                entry.id
            );
            *stages
                .entry(name)
                .or_default()
                .entry(&stage.status)
                .or_default() += 1;
            if stage.status == "diagnostic" {
                diagnostics.insert(
                    (entry.id.clone(), name.to_string()),
                    stage.diagnostics.clone(),
                );
            }
        }
        assert_eq!(
            entry.parameter_schema_complete,
            entry.analyze.status == "success"
        );
        if entry.analyze.status != "success" {
            assert_eq!(entry.generate_c.status, "not_run", "{}", entry.id);
        }
        assert_eq!(entry.native_execution, "not_verified");
        assert_eq!(entry.rust_backend, "not_implemented");
        for feature in entry.node_counts.keys() {
            let counts = features.entry(feature).or_default();
            counts.0 += 1;
            counts.1 += usize::from(entry.generate_c.status == "success");
        }
    }
    let expected: BTreeMap<_, _> = coverage["diagnostic_entries"]
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| {
            (
                (
                    entry["id"].as_str().unwrap().to_string(),
                    entry["stage"].as_str().unwrap().to_string(),
                ),
                serde_json::from_value::<Vec<String>>(entry["diagnostics"].clone()).unwrap(),
            )
        })
        .collect();
    assert_eq!(
        diagnostics, expected,
        "new, missing, or unexpectedly passing diagnostics"
    );
    assert_eq!(serde_json::to_value(stages).unwrap(), coverage["stages"]);
    for (feature, (parsed, generated)) in features {
        assert_eq!(
            parsed, coverage["features"][feature]["parsed_entries"],
            "{feature}"
        );
        assert_eq!(
            generated, coverage["features"][feature]["c_generated_entries"],
            "{feature}"
        );
        assert_eq!(coverage["features"][feature]["native_verified_entries"], 0);
    }
}

#[test]
fn discovered_parameter_schemas_have_valid_types_and_function_choices() {
    let manifest = manifest();
    let language = json("language.json");
    let types: BTreeSet<_> = language["types"]
        .as_array()
        .unwrap()
        .iter()
        .map(|value| value.as_str().unwrap())
        .collect();
    for entry in manifest.files.iter().flat_map(|file| &file.entries) {
        let mut names = BTreeSet::new();
        for param in &entry.parameters {
            assert!(param.name.starts_with('@'), "{}", entry.id);
            assert!(names.insert(&param.name), "{}", entry.id);
            assert!(types.contains(param.datatype.as_str()), "{}", entry.id);
            if matches!(param.datatype.as_str(), "complex" | "hyper" | "color") {
                let components = param
                    .default
                    .as_array()
                    .expect("compound default components");
                assert!(
                    matches!(
                        (param.datatype.as_str(), components.len()),
                        ("complex", 2) | ("hyper", 4) | ("color", 3 | 4)
                    ),
                    "{}: {}",
                    entry.id,
                    param.name
                );
            }
            if let Some(choices) = param.metadata.get("enum") {
                assert_eq!(param.datatype, "int", "{}", entry.id);
                assert!(!choices.as_array().unwrap().is_empty());
                assert!(param.default.is_number(), "{}", entry.id);
            }
        }
        for param in &entry.function_parameters {
            assert!(param.name.starts_with('@'), "{}", entry.id);
            assert!(names.insert(&param.name), "{}", entry.id);
            assert!(types.contains(param.return_type.as_str()));
            assert!(param
                .arguments
                .iter()
                .all(|arg| types.contains(arg.as_str())));
            assert!(!param.default.is_empty(), "{}", entry.id);
            for choice in &param.choices {
                let overloads = language["overloads"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|item| item["name"] == *choice)
                    .expect("function choice in standard library");
                assert!(
                    overloads["overloads"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .any(|overload| overload["arguments"]
                            == serde_json::to_value(&param.arguments).unwrap()
                            && overload["return_type"] == param.return_type),
                    "{}: {choice}",
                    entry.id
                );
            }
        }
    }
}

fn without_positions(mut node: Value) -> Value {
    if let Some(object) = node.as_object_mut() {
        object.remove("line");
        if let Some(children) = object.get_mut("children").and_then(Value::as_array_mut) {
            for child in children {
                *child = without_positions(child.take());
            }
        }
    }
    node
}

#[test]
fn migrated_inputs_cover_categories_and_preserve_parse_equivalences() {
    let manifest = manifest();
    let corpus = json("cases.json");
    let coverage = json("coverage.json");
    let cases = corpus["cases"].as_array().unwrap();
    let mut identities = BTreeMap::new();
    let mut categories: BTreeMap<&str, usize> = BTreeMap::new();
    for case in cases {
        let id = case["id"].as_str().unwrap();
        assert!(identities.insert(id, case).is_none(), "duplicate case {id}");
        let origin = case["origin"]["file"].as_str().unwrap();
        assert!(manifest
            .oracle_source_sha256
            .contains_key(&format!("tests/{origin}")));
        assert!(case["source"].is_string(), "{id}");
        for category in case["categories"].as_array().unwrap() {
            *categories.entry(category.as_str().unwrap()).or_default() += 1;
        }
        if let Some(reference) = case.get("execution_reference") {
            assert_eq!(
                reference["verification"],
                "legacy_assertion_only_not_executed"
            );
        }
        if let Some(probe) = case["expected"].get("analysis_probe") {
            assert!(
                probe
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|entry| entry["analyze"]["status"] == "diagnostic"),
                "{id}"
            );
        }
    }
    for case in cases {
        if let Some(other) = case.get("equivalent_to") {
            let other = identities
                .get(other.as_str().unwrap())
                .expect("paired equivalence input");
            assert_eq!(
                without_positions(case["expected"]["syntax"].clone()),
                without_positions(other["expected"]["syntax"].clone()),
                "{}",
                case["id"],
            );
        }
    }
    assert_eq!(cases.len(), coverage["test_inputs"]);
    assert_eq!(
        corpus["test_catalog"].as_array().unwrap().len(),
        coverage["test_methods"]
    );
    assert_eq!(
        corpus["unextracted_inputs"].as_array().unwrap().len(),
        coverage["unextracted_inputs"]
    );
    assert!(categories.values().all(|count| *count > 0));
    assert_eq!(
        serde_json::to_value(categories).unwrap(),
        coverage["categories"]
    );
}
