//! Tests semantic analysis, parameter schemas, and bindings against legacy fixtures.

use std::{collections::BTreeMap, fs, path::PathBuf};

use hyperfractal::compiler::{analyze, builtins, parse, syntax::SectionName, typed::*, Limits};
use serde_json::{json, Value};

fn fixture(name: &str) -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("compiler_corpus")
        .join(name);
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

fn constant(value: &Constant) -> Value {
    match value {
        Constant::Unavailable(_) => Value::Null,
        Constant::Bool(v) => json!(v),
        Constant::Int(v) => json!(v),
        Constant::Float(v) => json!(v),
        Constant::Complex(v) => json!(v),
        Constant::Hyper(v) | Constant::ColorComponents(v) => json!(v),
        Constant::Rgb(v) => json!(v),
        Constant::Strings(v) if v.len() == 1 => json!(v[0]),
        Constant::Strings(v) => json!(v),
        Constant::Gradient | Constant::Image | Constant::Array(_) => json!(0),
    }
}

fn schema(definition: &Definition) -> (Value, Value) {
    let parameters: BTreeMap<_,_>=definition.parameters().iter().map(|p| {
        let mut metadata=serde_json::Map::new();
        for (name,value) in [("caption",&p.caption),("hint",&p.hint),("min",&p.min),("max",&p.max)] {
            if let Some(value)=value {metadata.insert(name.into(),constant(value));}
        }
        if !p.enumeration.is_empty() {metadata.insert("enum".into(),constant(&Constant::Strings(p.enumeration.clone())));}
        (p.name.clone(),json!({"name":p.name,"datatype":p.datatype.name(),"default":constant(&p.default),"metadata":metadata}))
    }).collect();
    let functions:BTreeMap<_,_>=definition.function_parameters().iter().map(|p| {
        let metadata:BTreeMap<_,_>=p.metadata.iter().map(|(k,v)|(k.clone(),constant(v))).collect();
        (p.name.clone(),json!({"name":p.name,"arguments":p.signature.arguments.iter().map(|t|t.name()).collect::<Vec<_>>(),
            "return_type":p.signature.result.name(),"default":p.default,"choices":p.choices,"metadata":metadata}))
    }).collect();
    (json!(parameters), json!(functions))
}

fn expected_schema(entry: &Value) -> (Value, Value) {
    let to_map = |values: &Value| -> Value {
        let mut map = serde_json::Map::new();
        for value in values.as_array().unwrap() {
            let mut value = value.clone();
            if value["datatype"] == "bool" && value["default"].is_number() {
                value["default"] = json!(value["default"].as_f64().unwrap() != 0.0);
            }
            map.insert(value["name"].as_str().unwrap().into(), value);
        }
        Value::Object(map)
    };
    (
        to_map(&entry["parameters"]),
        to_map(&entry["function_parameters"]),
    )
}

fn same_value(left: &Value, right: &Value) -> bool {
    match (left, right) {
        (Value::Number(a), Value::Number(b)) => a.as_f64() == b.as_f64(),
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| same_value(a, b))
        }
        (Value::Object(a), Value::Object(b)) => {
            a.len() == b.len()
                && a.iter()
                    .all(|(key, value)| b.get(key).is_some_and(|other| same_value(value, other)))
        }
        _ => left == right,
    }
}

fn warning_facts<'a>(messages: impl Iterator<Item = &'a str>) -> Vec<String> {
    let mut facts: Vec<_> = messages
        .map(|message| {
            let message = match message.split_once(':') {
                Some((line, message)) if line.parse::<isize>().is_ok() => message.trim(),
                _ => message,
            };
            let message = message
                .rsplit_once(" on line ")
                .map_or(message, |(text, _)| text);
            message.to_lowercase()
        })
        .collect();
    facts.sort();
    facts
}

fn kind(name: &str) -> FormulaKind {
    match name {
        "coloring" => FormulaKind::Coloring,
        "transform" => FormulaKind::Transform,
        "gradient" => FormulaKind::Gradient,
        _ => FormulaKind::Orbit,
    }
}

fn verify_expression(expression: &Expression, definition: &Definition) {
    match &expression.kind {
        ExpressionKind::UnsupportedIntegerLiteral(_) => {
            assert_eq!(expression.datatype, Type::Int);
            assert!(definition.check_core_support().is_err());
        }
        ExpressionKind::Constant(value) => assert_eq!(expression.datatype, value.datatype()),
        ExpressionKind::Cast(value) => {
            assert_ne!(value.datatype, expression.datatype);
            assert!(value.datatype.can_cast_to(expression.datatype));
            verify_expression(value, definition);
        }
        ExpressionKind::Read(place) => {
            assert_eq!(expression.datatype, place.datatype);
            verify_place(place, definition);
        }
        ExpressionKind::Assign { place, value } => {
            assert_eq!(expression.datatype, place.datatype);
            assert_eq!(place.datatype, value.datatype);
            verify_place(place, definition);
            verify_expression(value, definition);
        }
        ExpressionKind::Call { target, arguments } => {
            let signature = match target {
                CallTarget::Builtin(id) => builtins::get(*id).unwrap().signature,
                CallTarget::FunctionParameter(id) => {
                    definition.function_parameters()[id.0].signature.clone()
                }
            };
            assert_eq!(signature.result, expression.datatype);
            assert_eq!(
                signature.arguments,
                arguments.iter().map(|arg| arg.datatype).collect::<Vec<_>>()
            );
            for argument in arguments {
                verify_expression(argument, definition);
            }
        }
        ExpressionKind::ShortCircuit { left, right, .. } => {
            assert_eq!(expression.datatype, Type::Bool);
            assert_eq!(left.datatype, Type::Bool);
            assert_eq!(right.datatype, Type::Bool);
            verify_expression(left, definition);
            verify_expression(right, definition);
        }
    }
}

fn verify_place(place: &Place, definition: &Definition) {
    match &place.kind {
        PlaceKind::Symbol(id) => assert_eq!(place.datatype, definition.symbols()[id.0].datatype),
        PlaceKind::Component { base, .. } => verify_place(base, definition),
        PlaceKind::Index { array, indices } => {
            assert_eq!(
                Some(place.datatype),
                definition.symbols()[array.0].datatype.array_element()
            );
            for index in indices {
                assert_eq!(index.datatype, Type::Int);
                verify_expression(index, definition);
            }
        }
    }
}

fn verify_statements(statements: &[Statement], definition: &Definition) {
    for statement in statements {
        match &statement.kind {
            StatementKind::Expression(expression) => verify_expression(expression, definition),
            StatementKind::If {
                condition,
                then_body,
                else_body,
            } => {
                assert_eq!(condition.datatype, Type::Bool);
                verify_expression(condition, definition);
                verify_statements(then_body, definition);
                verify_statements(else_body, definition);
            }
            StatementKind::While { condition, body }
            | StatementKind::Repeat { condition, body } => {
                assert_eq!(condition.datatype, Type::Bool);
                verify_expression(condition, definition);
                verify_statements(body, definition);
            }
            StatementKind::Allocate {
                symbol,
                initializer,
            } => {
                assert!(definition.symbols()[symbol.0]
                    .datatype
                    .array_element()
                    .is_some());
                assert_eq!(
                    initializer.datatype,
                    definition.symbols()[symbol.0].datatype
                );
                verify_expression(initializer, definition);
            }
        }
    }
}

fn verify_definition(definition: &Definition) {
    for section in definition.sections() {
        verify_statements(&section.statements, definition);
    }
    for parameter in definition.parameters() {
        assert_eq!(parameter.datatype, parameter.default.datatype());
        if let Some(value) = &parameter.initializer {
            assert_eq!(parameter.datatype, value.datatype);
            verify_expression(value, definition);
        }
    }
}

#[test]
fn library_semantics_and_gui_schemas_match_the_corpus() {
    let manifest = fixture("manifest.json");
    let mut failures = vec![];
    let mut successes = 0;
    let mut rejected = 0;
    for file in manifest["files"].as_array().unwrap() {
        let path = file["path"].as_str().unwrap();
        let input = fs::read_to_string(
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("formulas")
                .join(path),
        )
        .unwrap();
        let parsed = parse(&input, &Limits::default()).unwrap();
        let file_kind = kind(file["kind"].as_str().unwrap());
        for (formula, entry) in parsed
            .formulas
            .iter()
            .zip(file["entries"].as_array().unwrap())
        {
            let id = entry["id"].as_str().unwrap();
            match analyze(formula, &parsed.source, file_kind) {
                Ok(definition) => {
                    successes += 1;
                    verify_definition(&definition);
                    if entry["analyze"]["status"] != "success" {
                        failures.push(format!("{id}: unexpected success"));
                        continue;
                    }
                    let actual = schema(&definition);
                    let expected = expected_schema(entry);
                    let actual_warnings =
                        warning_facts(definition.warnings().iter().map(|d| d.message.as_str()));
                    let expected_warnings = warning_facts(
                        entry["analyze"]["warnings"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .map(|v| v.as_str().unwrap()),
                    );
                    if actual_warnings != expected_warnings {
                        failures.push(format!("{id}: warnings\nactual: {actual_warnings:?}\nexpected: {expected_warnings:?}"));
                    }
                    for (label, actual, expected) in [
                        ("parameters", actual.0, expected.0),
                        ("functions", actual.1, expected.1),
                    ] {
                        if !same_value(&actual, &expected) {
                            failures.push(format!(
                                "{id}: {label}\nactual: {actual}\nexpected: {expected}"
                            ));
                        }
                    }
                }
                Err(diagnostics) => {
                    rejected += 1;
                    if entry["analyze"]["status"] == "success" {
                        failures.push(format!("{id}: {:?}", diagnostics));
                    } else {
                        assert_eq!(id, "experiments.cfrm::OrbitTrace");
                        assert!(diagnostics[0].message.contains("Unknown function plot"));
                        assert_eq!(diagnostics[0].location.line, 1057);
                    }
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    assert_eq!((successes, rejected), (532, 1));
}

#[test]
fn migrated_semantic_cases_match_outcomes_and_schemas() {
    let corpus = fixture("cases.json");
    let mut failures = vec![];
    let mut checked = 0;
    for case in corpus["cases"].as_array().unwrap() {
        let case_kind = case["kind"].as_str().unwrap();
        if !matches!(case_kind, "orbit" | "coloring" | "transform" | "gradient") {
            continue;
        }
        let id = case["id"].as_str().unwrap();
        let parsed = match parse(case["source"].as_str().unwrap(), &Limits::default()) {
            Ok(parsed) => parsed,
            Err(_) => continue,
        };
        let entries = case["expected"]["entries"].as_array().unwrap();
        for (formula, entry) in parsed.formulas.iter().zip(entries) {
            if entry["parse"]["status"] != "success" {
                continue;
            }
            checked += 1;
            let result = analyze(formula, &parsed.source, kind(case_kind));
            if id.contains("testReallyBigInt") {
                assert!(result
                    .unwrap()
                    .unsupported_features()
                    .iter()
                    .any(|d| d.message.contains("signed 32-bit range")));
                continue;
            }
            match result {
                Ok(definition) => {
                    verify_definition(&definition);
                    if entry["analyze"]["status"] != "success" {
                        failures.push(format!("{id}: unexpected success"));
                        continue;
                    }
                    let actual = schema(&definition);
                    let expected = expected_schema(entry);
                    if !same_value(&actual.0, &expected.0) || !same_value(&actual.1, &expected.1) {
                        failures.push(format!(
                            "{id}: schema mismatch\nactual: {:?}\nexpected: {:?}",
                            actual, expected
                        ));
                    }
                }
                Err(diagnostics) => {
                    if entry["analyze"]["status"] == "success" {
                        failures.push(format!("{id}: {:?}", diagnostics));
                    } else {
                        let expected = entry["analyze"]["diagnostics"][0].as_str().unwrap();
                        let line = expected
                            .split_once(':')
                            .and_then(|(line, _)| line.parse::<usize>().ok())
                            .or_else(|| {
                                expected
                                    .split_once(" on line ")
                                    .and_then(|(_, tail)| tail.split(':').next()?.parse().ok())
                            });
                        if let Some(line) = line.filter(|line| *line > 0) {
                            assert_eq!(diagnostics[0].location.line, line, "{id}");
                        }
                    }
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    assert_eq!(checked, 174);
}

#[test]
fn builtin_order_and_conversion_matrix_match_the_oracle() {
    let oracle = fixture("language.json");
    let types = [
        Type::Bool,
        Type::Int,
        Type::Float,
        Type::Complex,
        Type::Color,
        Type::String,
        Type::Hyper,
        Type::Gradient,
        Type::Image,
        Type::VoidArray,
        Type::IntArray,
        Type::FloatArray,
        Type::ComplexArray,
    ];
    for source in types {
        for target in types {
            let expected = oracle["implicit_conversions"]
                .as_array()
                .unwrap()
                .iter()
                .any(|pair| pair["from"] == source.name() && pair["to"] == target.name());
            assert_eq!(
                source.can_cast_to(target),
                expected,
                "{} -> {}",
                source.name(),
                target.name()
            );
        }
    }
    for function in oracle["overloads"].as_array().unwrap() {
        let name = function["name"].as_str().unwrap();
        let actual:Vec<_>=builtins::all().filter(|builtin|builtin.name==name).map(|builtin|json!({
            "arguments":builtin.signature.arguments.iter().map(|t|t.name()).collect::<Vec<_>>(),
            "return_type":builtin.signature.result.name(),
        })).collect();
        assert_eq!(json!(actual), function["overloads"], "{name}");
    }
}

fn definition(source: &str) -> Definition {
    let parsed = parse(source, &Limits::default()).unwrap();
    analyze(&parsed.formulas[0], &parsed.source, FormulaKind::Orbit).unwrap()
}

#[test]
fn binding_changes_keep_symbolic_calls_and_validate_values() {
    let definition=definition("t {\ninit:\n z=#pixel\nloop:\n z=@f(z)\nbailout:\n |z| < @limit\ndefault:\n func f\n default=sin\n endfunc\n float param limit\n default=4.0\n min=1\n max=10\n endparam\n param mode\n enum=\"one\" \"two\"\n default=\"two\"\n endparam\n}");
    let function = &definition.function_parameters()[0];
    let id = function.id;
    let limit = definition
        .parameters()
        .iter()
        .find(|p| p.name == "@limit")
        .unwrap()
        .id;
    let mode = definition
        .parameters()
        .iter()
        .find(|p| p.name == "@mode")
        .unwrap()
        .id;
    let mut bindings = definition.default_bindings().unwrap();
    let original = bindings.functions()[id.0].builtin;
    bindings.set_function(id, "COS").unwrap();
    assert_ne!(original, bindings.functions()[id.0].builtin);
    assert_eq!(
        builtins::get(bindings.functions()[id.0].builtin)
            .unwrap()
            .name,
        "cos"
    );
    assert_eq!(function.default, "sin");
    assert!(bindings.set_function(id, "cmag").is_err());
    assert!(bindings
        .set_function(FunctionParameterId(999), "sin")
        .is_err());
    assert!(bindings.set_value(limit, Constant::Int(4)).is_err());
    assert!(bindings
        .set_value(limit, Constant::Float(f64::NAN))
        .is_err());
    assert!(bindings.set_value(limit, Constant::Float(0.5)).is_err());
    bindings.set_value(limit, Constant::Float(10.0)).unwrap();
    assert!(bindings.set_value(mode, Constant::Int(-1)).is_err());
    assert!(bindings.set_value(mode, Constant::Int(2)).is_err());
    bindings.set_value(mode, Constant::Int(0)).unwrap();
    let section = definition
        .sections()
        .iter()
        .find(|s| s.name == SectionName::Loop)
        .unwrap();
    let StatementKind::Expression(expression) = &section.statements[0].kind else {
        panic!()
    };
    let ExpressionKind::Assign { value, .. } = &expression.kind else {
        panic!()
    };
    assert!(
        matches!(&value.kind,ExpressionKind::Call{target:CallTarget::FunctionParameter(call_id),..} if *call_id==id)
    );
}

#[test]
fn assignments_scope_components_and_short_circuit_are_explicit() {
    let definition=definition("t {\ninit:\n int a=1\n int b=2\n a=b=a+1\n real(z)=a\n if true\n int shared=3\n else\n shared=4\n endif\nloop:\n (false && ((a=5)>0)) || ((b=6)>0)\nbailout:\n z\n}");
    verify_definition(&definition);
    assert_eq!(
        definition
            .symbols()
            .iter()
            .filter(|s| s.name == "shared")
            .count(),
        1
    );
    assert_eq!(
        definition
            .symbols()
            .iter()
            .find(|s| s.name == "a")
            .unwrap()
            .initial,
        Constant::Int(0)
    );
    let init = &definition
        .sections()
        .iter()
        .find(|s| s.name == SectionName::Init)
        .unwrap()
        .statements;
    let StatementKind::Expression(outer) = &init[2].kind else {
        panic!()
    };
    let ExpressionKind::Assign { value, .. } = &outer.kind else {
        panic!()
    };
    assert!(matches!(value.kind, ExpressionKind::Assign { .. }));
    let StatementKind::Expression(component) = &init[3].kind else {
        panic!()
    };
    assert!(matches!(
        &component.kind,
        ExpressionKind::Assign {
            place: Place {
                kind: PlaceKind::Component {
                    component: Component::Real,
                    ..
                },
                ..
            },
            ..
        }
    ));
    let loop_body = &definition
        .sections()
        .iter()
        .find(|s| s.name == SectionName::Loop)
        .unwrap()
        .statements;
    assert!(matches!(
        &loop_body[0].kind,
        StatementKind::Expression(Expression {
            kind: ExpressionKind::ShortCircuit { .. },
            ..
        })
    ));
    let bailout = &definition
        .sections()
        .iter()
        .find(|s| s.name == SectionName::Bailout)
        .unwrap()
        .statements;
    assert!(matches!(
        &bailout[0].kind,
        StatementKind::Expression(Expression {
            datatype: Type::Bool,
            kind: ExpressionKind::Cast(_),
            ..
        })
    ));
}

#[test]
fn unsupported_execution_and_invalid_input_are_not_silent() {
    let extended=definition("t {\ndefault:\n hyper param h\n default=(1,2,3,4)\n endparam\nloop:\n z=hyper_ri(@h)\nbailout:\n true\n}");
    assert_eq!(extended.parameters()[1].datatype, Type::Hyper);
    assert!(extended.check_core_support().is_err());
    let repeat = definition("t {\ninit:\n repeat\n z=z+1\n until true\n}");
    assert!(repeat
        .unsupported_features()
        .iter()
        .any(|d| d.message.contains("repeat/until")));
    for source in [
        "t {\ninit:\n real((1,2))=3\n}",
        "t {\ninit:\n sin(z)=1\n}",
        "t {\ninit:\n z=1+\n}",
    ] {
        let parsed = parse(source, &Limits::default()).unwrap();
        assert!(analyze(&parsed.formulas[0], &parsed.source, FormulaKind::Orbit).is_err());
    }

    let boundary = definition("t {\ninit:\n int minimum=-2147483648\n int maximum=2147483647\n}");
    verify_definition(&boundary);
    assert!(definition("t {\ninit:\n int x=2147483648\n}")
        .check_core_support()
        .is_err());
}

#[test]
fn context_defaults_and_selected_unsupported_functions_need_explicit_handling() {
    let promotion=definition("t {\nloop:\n z=@f(1.0)\ndefault:\n complex func f\n argtype=float\n default=sin\n endfunc\n}");
    let promoted = promotion.default_bindings().unwrap();
    assert_eq!(
        promoted.functions()[0].argument_casts,
        [Some(Type::Complex)]
    );
    let context =
        definition("t {\ndefault:\n complex param center\n default=#center\n endparam\n}");
    let parameter = context
        .parameters()
        .iter()
        .find(|p| p.name == "@center")
        .unwrap();
    assert_eq!(parameter.default, Constant::Unavailable(Type::Complex));
    assert!(context.default_bindings().is_err());
    let bindings = context
        .bindings_with(&[(parameter.id, Constant::Complex([1.0, 2.0]))], &[])
        .unwrap();
    assert_eq!(
        bindings.values()[parameter.id.0],
        Constant::Complex([1.0, 2.0])
    );
    let random = definition("t {\nloop:\n z=@f()\ndefault:\n func f\n default=rand\n endfunc\n}");
    assert!(random
        .default_bindings()
        .unwrap()
        .check_core_support()
        .is_err());
    let repair = definition("t {\nloop:\n z=@f(z)\ndefault:\n float func f\n endfunc\n}");
    assert!(repair.default_bindings().is_err());
    let function = repair.function_parameters()[0].id;
    assert!(repair
        .bindings_with(&[], &[(function, "cmag")])
        .unwrap()
        .check_core_support()
        .is_ok());
}
