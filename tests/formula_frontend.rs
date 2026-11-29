//! Tests formula preprocessing, lexing, and parsing against legacy syntax fixtures.

use std::{collections::BTreeMap, fs, path::PathBuf};

use hyperfractal::compiler::{
    lexer::lex, parse, preprocess, syntax::*, Limits, PreprocessedSource, Severity,
};
use serde_json::{json, Value};

fn fixture(name: &str) -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("compiler_corpus")
        .join(name);
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

fn node(kind: &str, value: Option<Value>, datatype: Option<&str>, children: Vec<Value>) -> Value {
    let mut node = json!({"kind":kind});
    if let Some(value) = value {
        node["value"] = value;
    }
    if let Some(datatype) = datatype {
        node["datatype"] = json!(datatype);
    }
    if !children.is_empty() {
        node["children"] = json!(children);
    }
    node
}

fn string(value: &str) -> Value {
    json!(value)
}

fn expression(expr: &Expression) -> Value {
    match &expr.kind {
        ExpressionKind::Literal(Literal::Integer(value)) => {
            let number = if let Ok(integer) = value.parse::<i64>() {
                json!(integer)
            } else if let Ok(integer) = value.parse::<u64>() {
                json!(integer)
            } else {
                json!(value.parse::<f64>().unwrap())
            };
            node("const", Some(number), Some("int"), vec![])
        }
        ExpressionKind::Literal(Literal::Float(value)) => node(
            "const",
            Some(json!(value.parse::<f64>().unwrap())),
            Some("float"),
            vec![],
        ),
        ExpressionKind::Literal(Literal::Bool(value)) => {
            node("const", Some(json!(value)), Some("bool"), vec![])
        }
        ExpressionKind::Literal(Literal::Strings(values)) => node(
            "string",
            Some(string(&values[0])),
            Some("string"),
            values[1..]
                .iter()
                .map(|value| node("string", Some(string(value)), Some("string"), vec![]))
                .collect(),
        ),
        ExpressionKind::Identifier(name) => node("id", Some(string(name)), None, vec![]),
        ExpressionKind::Call { name, arguments } => node(
            "funcall",
            Some(string(name)),
            None,
            arguments.iter().map(expression).collect(),
        ),
        ExpressionKind::Index { name, indices } => node(
            "arraylookup",
            Some(string(name)),
            None,
            indices.iter().map(expression).collect(),
        ),
        ExpressionKind::Complex(left, right) => node(
            "binop",
            Some(string("complex")),
            None,
            vec![expression(left), expression(right)],
        ),
        ExpressionKind::Unary(operator, child) => node(
            "unop",
            Some(string(match operator {
                UnaryOperator::Negate => "t__neg",
                UnaryOperator::Not => "t__not",
                UnaryOperator::SquaredMagnitude => "cmag",
            })),
            None,
            vec![expression(child)],
        ),
        ExpressionKind::Binary(operator, left, right) => node(
            "binop",
            Some(string(match operator {
                BinaryOperator::Add => "+",
                BinaryOperator::Subtract => "-",
                BinaryOperator::Multiply => "*",
                BinaryOperator::Divide => "/",
                BinaryOperator::Remainder => "%",
                BinaryOperator::Power => "^",
                BinaryOperator::And => "&&",
                BinaryOperator::Or => "||",
                BinaryOperator::Equal => "==",
                BinaryOperator::NotEqual => "!=",
                BinaryOperator::Less => "<",
                BinaryOperator::LessEqual => "<=",
                BinaryOperator::Greater => ">",
                BinaryOperator::GreaterEqual => ">=",
            })),
            None,
            vec![expression(left), expression(right)],
        ),
        ExpressionKind::Assignment(left, right) => node(
            "assign",
            None,
            None,
            vec![expression(left), expression(right)],
        ),
    }
}

fn statements(body: &[Statement]) -> Value {
    node(
        "stmlist",
        Some(string("")),
        None,
        body.iter().map(statement).collect(),
    )
}

fn statement(stmt: &Statement) -> Value {
    match &stmt.kind {
        StatementKind::Expression(expr) => expression(expr),
        StatementKind::Declaration {
            datatype,
            name,
            initializer,
        } => node(
            "decl",
            Some(string(name)),
            Some(datatype.name()),
            initializer.iter().map(|s| statement(s)).collect(),
        ),
        StatementKind::ArrayDeclaration {
            datatype,
            name,
            dimensions,
        } => node(
            "declarray",
            Some(string(name)),
            Some(datatype.name()),
            dimensions.iter().map(expression).collect(),
        ),
        StatementKind::While { condition, body } => node(
            "while",
            Some(string("")),
            None,
            vec![expression(condition), statements(body)],
        ),
        StatementKind::Repeat { condition, body } => node(
            "repeat",
            Some(string("")),
            None,
            vec![expression(condition), statements(body)],
        ),
        StatementKind::If {
            condition,
            then_body,
            else_body,
        } => {
            let otherwise = else_body.as_ref().map_or_else(
                || {
                    node(
                        "stmlist",
                        Some(string("")),
                        None,
                        vec![node("empty", Some(string("")), None, vec![])],
                    )
                },
                |body| statements(body),
            );
            node(
                "if",
                Some(string("")),
                None,
                vec![expression(condition), statements(then_body), otherwise],
            )
        }
        StatementKind::Invalid => node("error", None, None, vec![]),
    }
}

fn setting(item: &Setting) -> Value {
    match &item.kind {
        SettingKind::Value { name, value } => node(
            "set",
            None,
            None,
            vec![
                node("id", Some(string(name)), None, vec![]),
                expression(value),
            ],
        ),
        SettingKind::Type { name, datatype } => node(
            "set",
            None,
            Some(datatype.name()),
            vec![
                node("id", Some(string(name)), None, vec![]),
                node("empty", Some(string("")), None, vec![]),
            ],
        ),
        SettingKind::Parameter {
            name,
            datatype,
            settings,
        } => node(
            "param",
            Some(string(name)),
            datatype.map(Datatype::name),
            settings.iter().map(setting).collect(),
        ),
        SettingKind::Function {
            name,
            datatype,
            settings,
        } => node(
            "func",
            Some(string(name)),
            Some(datatype.name()),
            settings.iter().map(setting).collect(),
        ),
        SettingKind::Heading(settings) => node(
            "heading",
            None,
            None,
            settings.iter().map(setting).collect(),
        ),
        SettingKind::Invalid => node("error", None, None, vec![]),
    }
}

fn formula(formula: &Formula) -> Value {
    let mut result = node(
        "formula",
        Some(string(&formula.name)),
        None,
        formula
            .sections
            .iter()
            .map(|section| {
                let (kind, children) = match &section.body {
                    SectionBody::Statements(body) => {
                        ("stmlist", body.iter().map(statement).collect())
                    }
                    SectionBody::Settings(body) | SectionBody::Metadata(body) => {
                        ("setlist", body.iter().map(setting).collect())
                    }
                };
                node(kind, Some(string(section.name.name())), None, children)
            })
            .collect(),
    );
    result["symmetry"] = json!(formula.symmetry);
    result
}

fn without_positions(mut value: Value) -> Value {
    if let Some(object) = value.as_object_mut() {
        object.remove("line");
        if let Some(children) = object.get_mut("children").and_then(Value::as_array_mut) {
            for child in children {
                *child = without_positions(child.take());
            }
        }
    }
    value
}

#[test]
fn preprocessing_matches_migrated_cases() {
    let corpus = fixture("cases.json");
    for case in corpus["cases"].as_array().unwrap() {
        let expected = &case["expected"]["preprocess"];
        if expected["status"] == "not_run" {
            continue;
        }
        let input = case["source"].as_str().unwrap();
        let actual = preprocess(input, &Limits::default());
        if expected["status"] == "success" {
            assert_eq!(actual.unwrap().text, expected["output"], "{}", case["id"]);
        } else {
            let error = actual.unwrap_err();
            let reference = expected["diagnostics"][0].as_str().unwrap();
            assert_eq!(
                format!("{}: {}", error.location.line, error.message),
                reference,
                "{}",
                case["id"]
            );
        }
    }
}

#[test]
fn lexer_matches_migrated_tokens() {
    let corpus = fixture("cases.json");
    for case in corpus["cases"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|case| case["kind"] == "lexer")
    {
        let source =
            PreprocessedSource::identity(case["source"].as_str().unwrap(), &Limits::default())
                .unwrap();
        let actual: Vec<_> = lex(&source, &Limits::default())
            .unwrap()
            .iter()
            .map(|token| {
                json!({
                    "kind":token.token.name(),"value":token.token.spelling(),
                    "line":source.expanded_location(token.span.start).line,
                })
            })
            .collect();
        assert_eq!(json!(actual), case["expected"]["tokens"], "{}", case["id"]);
    }
}

#[test]
fn syntax_matches_all_valid_migrated_cases_and_rejects_diagnostics() {
    let corpus = fixture("cases.json");
    let mut failures = Vec::new();
    for case in corpus["cases"].as_array().unwrap() {
        let Some(expected) = case["expected"].get("syntax") else {
            continue;
        };
        let output = parse(case["source"].as_str().unwrap(), &Limits::default()).unwrap();
        let entries = case["expected"]["entries"].as_array().unwrap();
        let has_errors = entries
            .iter()
            .any(|entry| entry["parse"]["status"] == "diagnostic");
        if has_errors {
            if !output
                .diagnostics
                .iter()
                .any(|d| d.severity == Severity::Error)
            {
                failures.push(format!("{}: expected diagnostics", case["id"]));
            }
            for valid in entries
                .iter()
                .filter(|entry| entry["parse"]["status"] == "success")
            {
                assert!(
                    output
                        .formulas
                        .iter()
                        .any(|entry| entry.name == valid["name"] && entry.is_valid()),
                    "{}: lost valid recovered formula {}",
                    case["id"],
                    valid["name"]
                );
            }
            for reference in entries
                .iter()
                .flat_map(|entry| entry["parse"]["diagnostics"].as_array().unwrap())
            {
                let expected = reference.as_str().unwrap();
                assert!(
                    output
                        .diagnostics
                        .iter()
                        .any(|diagnostic| diagnostic.severity == Severity::Error
                            && format!("{}: {}", diagnostic.location.line, diagnostic.message)
                                == expected),
                    "{}: expected {expected:?}, got {:?}",
                    case["id"],
                    output.diagnostics
                );
            }
            continue;
        }

        let actual = node(
            "formlist",
            Some(string("")),
            None,
            output.formulas.iter().map(formula).collect(),
        );
        if output
            .diagnostics
            .iter()
            .any(|d| d.severity == Severity::Error)
            || actual != without_positions(expected.clone())
        {
            failures.push(format!(
                "{}: {:?}; normalized syntax mismatch",
                case["id"], output.diagnostics
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn recovery_keeps_following_statements_sections_and_formulas() {
    let source = "bad {\ninit:\nfloat a = 1\nz = (1 + )\ny = 2\nloop:\nz = z+1\n}\ngood {\ninit:\nx = 3\n}\n";
    let parsed = parse(source, &Limits::default()).unwrap();
    assert_eq!(parsed.formulas.len(), 2);
    assert!(!parsed.formulas[0].is_valid());
    assert!(parsed.formulas[1].is_valid());
    let SectionBody::Statements(body) = &parsed.formulas[0].sections[0].body else {
        panic!("statement section")
    };
    assert!(body
        .iter()
        .any(|s| matches!(&s.kind,StatementKind::Declaration {name,..} if name == "a")));
    assert!(body
        .iter()
        .any(|s| matches!(&s.kind,StatementKind::Expression(Expression {
                kind:ExpressionKind::Assignment(left,_),..
            }) if matches!(&left.kind,ExpressionKind::Identifier(name) if name=="y"))));
    assert_eq!(parsed.formulas[0].sections[1].name, SectionName::Loop);
    assert!(parsed
        .diagnostics
        .iter()
        .any(|d| d.location.line == 4 && d.severity == Severity::Error));

    let missing = parse(
        "bad {\ninit:\nx = 1\ngood {\ninit:\nx = 2\n}\n",
        &Limits::default(),
    )
    .unwrap();
    assert_eq!(missing.formulas.len(), 2);
    assert!(!missing.formulas[0].is_valid());
    assert!(missing.formulas[1].is_valid());
    assert_eq!(missing.formulas[0].span.end, missing.formulas[1].span.start);
}

#[test]
fn source_maps_preserve_split_tokens_and_latin1_block_locations() {
    let input = "mapped {\r\ninit:\r\n  long\\\r\n    name = 1\r\n}\r\n";
    let source = preprocess(input, &Limits::default()).unwrap();
    let tokens = lex(&source, &Limits::default()).unwrap();
    let token = tokens
        .iter()
        .find(|token| token.token.spelling() == "longname")
        .unwrap();
    let start = source.original_location(token.span.start);
    assert_eq!((start.line, start.column), (3, 3));
    let span = source.original_span(token.span);
    assert_eq!(&input[span.start..span.end], "long\\\r\n    name");
    let name_offset = token.span.start + "long".len();
    assert_eq!(
        (
            source.original_location(name_offset).line,
            source.original_location(name_offset).column
        ),
        (4, 5)
    );

    use base64::{engine::general_purpose::STANDARD, Engine};
    let bytes = b"latin {\ninit:\nx = \"caf\xe9\"\n}\n";
    let encoded = format!("::{}\n}}\n", STANDARD.encode(bytes));
    let source = preprocess(&encoded, &Limits::default()).unwrap();
    assert!(source.text.contains("caf\u{e9}"));
    let offset = source.text.find("caf").unwrap();
    assert_eq!(source.original_location(offset).line, 1);
    assert_eq!(source.expanded_location(offset).line, 3);
    assert!(parse(&encoded, &Limits::default()).unwrap().formulas[0].is_valid());

    let input = "spans {\ninit:\nx = +(1 + 2)\n}\n";
    let parsed = parse(input, &Limits::default()).unwrap();
    let SectionBody::Statements(body) = &parsed.formulas[0].sections[0].body else {
        panic!("statement section")
    };
    let StatementKind::Expression(Expression {
        kind: ExpressionKind::Assignment(_, value),
        ..
    }) = &body[0].kind
    else {
        panic!("assignment")
    };
    let span = parsed.source.original_span(value.span);
    assert_eq!(&input[span.start..span.end], "+(1 + 2)");
}

#[test]
fn resource_limits_are_enforced_at_their_boundaries() {
    let input = "a {\ninit:\nx=1\n}\n";
    let mut limits = Limits {
        max_source_bytes: input.len(),
        ..Limits::default()
    };
    assert!(parse(input, &limits).is_ok());
    limits.max_source_bytes -= 1;
    assert!(parse(input, &limits)
        .unwrap_err()
        .message
        .contains("input limit"));

    let expanded = "x\n";
    use base64::{engine::general_purpose::STANDARD, Engine};
    let encoded = format!("::{}\n}}\n", STANDARD.encode(expanded));
    limits = Limits {
        max_expanded_bytes: expanded.len(),
        ..Limits::default()
    };
    assert_eq!(preprocess(&encoded, &limits).unwrap().text, expanded);
    limits.max_expanded_bytes -= 1;
    assert!(preprocess(&encoded, &limits)
        .unwrap_err()
        .message
        .contains("expansion limit"));

    let source = PreprocessedSource::identity(input, &Limits::default()).unwrap();
    let count = lex(&source, &Limits::default()).unwrap().len();
    limits = Limits {
        max_tokens: count,
        ..Limits::default()
    };
    assert_eq!(lex(&source, &limits).unwrap().len(), count);
    limits.max_tokens -= 1;
    assert!(lex(&source, &limits)
        .unwrap_err()
        .message
        .contains("token limit"));

    limits = Limits {
        max_nesting: 8,
        ..Limits::default()
    };
    let boundary = parse("a {\ninit:\nx = a+a+a+a+a+a\n}\n", &limits).unwrap();
    assert!(boundary.formulas[0].is_valid());
    let exceeded = parse("a {\ninit:\nx = a+a+a+a+a+a+a\n}\n", &limits).unwrap();
    assert!(!exceeded.formulas[0].is_valid());
    assert!(exceeded
        .diagnostics
        .iter()
        .any(|d| d.message.contains("nesting limit")));
    let parentheses = parse(
        &format!("a {{\ninit:\n{}x{}\n}}\n", "(".repeat(9), ")".repeat(9)),
        &limits,
    )
    .unwrap();
    assert!(!parentheses.formulas[0].is_valid());
    assert!(parentheses
        .diagnostics
        .iter()
        .any(|d| d.message.contains("nesting limit")));
}

#[test]
fn malformed_preprocessing_is_explicit_and_conditionals_preserve_parent_activity() {
    for input in ["$else\n", "::%%%\n}\n", "::YQ==\n"] {
        let error = preprocess(input, &Limits::default()).unwrap_err();
        assert_eq!(error.location.line, 1);
        assert_eq!(error.severity, Severity::Error);
    }
    let input = "$define outer\n$ifdef missing\n$ifdef outer\nbad\n$else\nalso_bad\n$endif\n$else\ngood\n$endif\n";
    let output = preprocess(input, &Limits::default()).unwrap();
    assert!(output.text.contains("good"));
    assert!(!output.text.contains("bad"));
    let limits = Limits {
        max_nesting: 1,
        ..Limits::default()
    };
    assert!(preprocess("$ifdef a\n$ifdef b\n$endif\n$endif\n", &limits)
        .unwrap_err()
        .message
        .contains("nesting limit"));
    assert_eq!(
        preprocess("$define a\r$ifdef a\rok\r$endif\r", &Limits::default())
            .unwrap()
            .text,
        "\n\nok\r\n"
    );
    assert_eq!(
        preprocess(
            "$define a\u{2028}$ifdef a\u{2028}ok\u{2028}$endif\u{2028}",
            &Limits::default()
        )
        .unwrap()
        .text,
        "\n\nok\u{2028}\n"
    );
}
fn count_nodes(node: &Value, counts: &mut BTreeMap<String, usize>) {
    *counts
        .entry(node["kind"].as_str().unwrap().to_string())
        .or_default() += 1;
    if let Some(children) = node.get("children").and_then(Value::as_array) {
        for child in children {
            count_nodes(child, counts);
        }
    }
}

#[test]
fn parses_every_library_entry_with_matching_sections_and_syntax_features() {
    let manifest = fixture("manifest.json");
    let mut total = 0;
    let mut failures = Vec::new();
    for file in manifest["files"].as_array().unwrap() {
        let name = file["path"].as_str().unwrap();
        let source = fs::read_to_string(
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("formulas")
                .join(name),
        )
        .unwrap();
        let output = parse(&source, &Limits::default()).unwrap();
        let expected = file["entries"].as_array().unwrap();
        if output
            .diagnostics
            .iter()
            .any(|d| d.severity == Severity::Error)
            || output.formulas.len() != expected.len()
        {
            failures.push(format!(
                "{name}: {} / {} entries, {:?}",
                output.formulas.len(),
                expected.len(),
                output.diagnostics
            ));
            continue;
        }
        for (formula_node, reference) in output.formulas.iter().zip(expected) {
            let id = reference["id"].as_str().unwrap();
            assert_eq!(formula_node.name, reference["name"], "{id}");
            assert_eq!(
                output
                    .source
                    .expanded_location(formula_node.span.start)
                    .line,
                reference["line"],
                "{id}"
            );
            assert_eq!(
                json!(formula_node
                    .sections
                    .iter()
                    .map(|s| s.name.name())
                    .collect::<Vec<_>>()),
                reference["sections"],
                "{id}"
            );
            let mut counts = BTreeMap::new();
            count_nodes(&formula(formula_node), &mut counts);
            assert_eq!(json!(counts), reference["node_counts"], "{id}");
            total += 1;
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    assert_eq!(total, fixture("coverage.json")["formula_entries"]);
}
