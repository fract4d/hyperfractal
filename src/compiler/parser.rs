//! Parses formula libraries with LALRPOP and reports recoverable syntax errors.

use lalrpop_util::{lalrpop_mod, ErrorRecovery, ParseError};
use regex::Regex;
use std::sync::OnceLock;

use super::{
    lexer::{lex, SpannedToken, Token},
    source::{preprocess, Diagnostic, Limits, PreprocessedSource, Severity, Span},
    syntax::*,
};

// Generated actions forward the recovery vector even when they do not append to it.
lalrpop_mod!(
    #[allow(clippy::ptr_arg)]
    grammar,
    "/compiler/grammar.rs"
);

pub(crate) type Failure = ParseError<usize, Token, Diagnostic>;

#[derive(Debug)]
pub struct ParseOutput {
    pub source: PreprocessedSource,
    pub formulas: Vec<Formula>,
    pub diagnostics: Vec<Diagnostic>,
}

pub(crate) fn expression(
    kind: ExpressionKind,
    span: Span,
    source: &PreprocessedSource,
    limits: &Limits,
) -> Result<Expression, Failure> {
    let children = match &kind {
        ExpressionKind::Literal(_) | ExpressionKind::Identifier(_) => 0,
        ExpressionKind::Call { arguments, .. } => {
            arguments.iter().map(|e| e.depth).max().unwrap_or(0)
        }
        ExpressionKind::Index { indices, .. } => indices.iter().map(|e| e.depth).max().unwrap_or(0),
        ExpressionKind::Unary(_, child) => child.depth,
        ExpressionKind::Complex(left, right)
        | ExpressionKind::Binary(_, left, right)
        | ExpressionKind::Assignment(left, right) => left.depth.max(right.depth),
    };
    let depth = children + 1;
    if depth > limits.max_nesting {
        return Err(ParseError::User {
            error: source.diagnostic(span.start, "Expression nesting exceeds the nesting limit"),
        });
    }
    Ok(Expression { kind, span, depth })
}

pub(crate) fn statement(
    kind: StatementKind,
    span: Span,
    source: &PreprocessedSource,
    limits: &Limits,
) -> Result<Statement, Failure> {
    let children = match &kind {
        StatementKind::Expression(expr) => expr.depth,
        StatementKind::Declaration { initializer, .. } => {
            initializer.as_ref().map_or(0, |s| s.depth)
        }
        StatementKind::ArrayDeclaration { dimensions, .. } => {
            dimensions.iter().map(|e| e.depth).max().unwrap_or(0)
        }
        StatementKind::If {
            condition,
            then_body,
            else_body,
        } => then_body
            .iter()
            .chain(else_body.iter().flatten())
            .map(|s| s.depth)
            .max()
            .unwrap_or(0)
            .max(condition.depth),
        StatementKind::While { condition, body } | StatementKind::Repeat { condition, body } => {
            body.iter()
                .map(|s| s.depth)
                .max()
                .unwrap_or(0)
                .max(condition.depth)
        }
        StatementKind::Invalid => 0,
    };
    let depth = children + 1;
    if depth > limits.max_nesting {
        return Err(ParseError::User {
            error: source.diagnostic(span.start, "Statement nesting exceeds the nesting limit"),
        });
    }
    Ok(Statement { kind, span, depth })
}

pub(crate) fn binary(
    left: Expression,
    op: BinaryOperator,
    right: Expression,
    source: &PreprocessedSource,
    limits: &Limits,
) -> Result<Expression, Failure> {
    let span = Span {
        start: left.span.start,
        end: right.span.end,
    };
    expression(
        ExpressionKind::Binary(op, Box::new(left), Box::new(right)),
        span,
        source,
        limits,
    )
}

pub(crate) fn number(value: String) -> Literal {
    if value.contains(['.', 'e', 'E']) {
        Literal::Float(value)
    } else {
        Literal::Integer(value)
    }
}

fn error_span(error: &Failure) -> Span {
    match error {
        ParseError::InvalidToken { location } | ParseError::UnrecognizedEof { location, .. } => {
            Span {
                start: *location,
                end: *location,
            }
        }
        ParseError::UnrecognizedToken {
            token: (start, _, end),
            ..
        }
        | ParseError::ExtraToken {
            token: (start, _, end),
        } => Span {
            start: *start,
            end: *end,
        },
        ParseError::User { error } => Span {
            start: error.location.offset,
            end: error.location.offset,
        },
    }
}

fn diagnostic(error: Failure, source: &PreprocessedSource) -> Diagnostic {
    let span = error_span(&error);
    let message = match error {
        ParseError::User { error } => return error,
        ParseError::UnrecognizedToken {
            token: (_, token, _),
            ..
        }
        | ParseError::ExtraToken {
            token: (_, token, _),
        } => match token {
            Token::Newline => "Syntax error: unexpected newline".into(),
            Token::Invalid('$') => "Error: unexpected preprocessor directive".into(),
            Token::Invalid(c) => format!("Syntax error: unexpected '{c}' "),
            other => format!(
                "Syntax error: unexpected {} '{}'",
                other.name().to_ascii_lowercase(),
                other.spelling()
            ),
        },
        ParseError::UnrecognizedEof { .. } => {
            let remaining = &source.text[span.start..];
            let skipped = remaining.len() - remaining.trim_start().len();
            if remaining[skipped..].starts_with('}') {
                return source.diagnostic(
                    span.start + skipped,
                    "Syntax error: unexpected form_end '}'",
                );
            }
            "Syntax error: unexpected end of section".into()
        }
        ParseError::InvalidToken { .. } => "Syntax error: invalid token".into(),
    };
    source.diagnostic(span.start, message)
}

pub(crate) fn recover_statement(
    recovery: ErrorRecovery<usize, Token, Diagnostic>,
    source: &PreprocessedSource,
    errors: &mut Vec<Diagnostic>,
) -> Statement {
    let span = error_span(&recovery.error);
    errors.push(diagnostic(recovery.error, source));
    Statement {
        kind: StatementKind::Invalid,
        span,
        depth: 1,
    }
}

pub(crate) fn recover_setting(
    recovery: ErrorRecovery<usize, Token, Diagnostic>,
    source: &PreprocessedSource,
    errors: &mut Vec<Diagnostic>,
) -> Setting {
    let span = error_span(&recovery.error);
    errors.push(diagnostic(recovery.error, source));
    Setting {
        kind: SettingKind::Invalid,
        span,
    }
}

fn check_nesting(
    tokens: &[SpannedToken],
    source: &PreprocessedSource,
    limits: &Limits,
) -> Result<(), Diagnostic> {
    let mut depth = 0usize;
    let mut frames = Vec::new();
    for (index, token) in tokens.iter().enumerate() {
        if token.token == Token::Repeat
            && tokens
                .get(index + 1)
                .is_some_and(|t| t.token == Token::Assign)
        {
            continue;
        }
        match token.token {
            Token::LeftParen
            | Token::LeftArray
            | Token::If
            | Token::While
            | Token::Repeat
            | Token::Param
            | Token::Func
            | Token::Heading => {
                depth += 1;
                frames.push(1);
            }
            Token::ElseIf => {
                depth += 1;
                if let Some(frame) = frames.last_mut() {
                    *frame += 1;
                }
            }
            Token::RightParen
            | Token::RightArray
            | Token::EndIf
            | Token::EndWhile
            | Token::Until
            | Token::EndParam
            | Token::EndFunc
            | Token::EndHeading => depth = depth.saturating_sub(frames.pop().unwrap_or(1)),
            _ => {}
        }
        if depth > limits.max_nesting {
            return Err(
                source.diagnostic(token.span.start, "Syntax nesting exceeds the nesting limit")
            );
        }
    }
    Ok(())
}

fn parse_section(
    name: SectionName,
    class: u8,
    span: Span,
    tokens: &[SpannedToken],
    source: &PreprocessedSource,
    limits: &Limits,
    errors: &mut Vec<Diagnostic>,
) -> Section {
    let stream = || {
        tokens
            .iter()
            .map(|token| Ok((token.span.start, token.token.clone(), token.span.end)))
    };
    let result = if let Err(error) = check_nesting(tokens, source, limits) {
        Err(ParseError::User { error })
    } else {
        match class {
            0 => grammar::StatementsParser::new()
                .parse(source, limits, errors, stream())
                .map(SectionBody::Statements),
            1 => grammar::SettingsParser::new()
                .parse(source, limits, errors, stream())
                .map(SectionBody::Settings),
            _ => grammar::ParametersParser::new()
                .parse(source, limits, errors, stream())
                .map(SectionBody::Metadata),
        }
    };
    let body = match result {
        Ok(body) => body,
        Err(error) => {
            errors.push(diagnostic(error, source));
            match class {
                0 => SectionBody::Statements(vec![Statement {
                    span,
                    kind: StatementKind::Invalid,
                    depth: 1,
                }]),
                1 => SectionBody::Settings(vec![Setting {
                    span,
                    kind: SettingKind::Invalid,
                }]),
                _ => SectionBody::Metadata(vec![Setting {
                    span,
                    kind: SettingKind::Invalid,
                }]),
            }
        }
    };
    Section { span, name, body }
}

fn formula(
    header: &SpannedToken,
    body: &[SpannedToken],
    end: usize,
    source: &PreprocessedSource,
    limits: &Limits,
) -> Formula {
    let Token::FormulaName(name) = &header.token else {
        unreachable!("formula header")
    };
    static SYMMETRY: OnceLock<Regex> = OnceLock::new();
    let symmetry_regex = SYMMETRY.get_or_init(|| Regex::new(r"\s*\(\s*(\w+)\s*\)").unwrap());
    let (name, symmetry) = if let Some(captures) = symmetry_regex.captures(name) {
        (
            name[..captures.get(0).unwrap().start()].to_string(),
            Some(captures[1].to_string()),
        )
    } else {
        (name.clone(), None)
    };
    let mut output = Formula {
        name,
        symmetry,
        span: Span {
            start: header.span.start,
            end,
        },
        sections: Vec::new(),
        diagnostics: Vec::new(),
    };
    if !body.first().is_some_and(|t| t.token == Token::Newline) {
        let offset = body.first().map_or(header.span.end, |t| t.span.start);
        output.diagnostics.push(source.diagnostic(
            offset,
            "Syntax error: expected newline after formula header",
        ));
        return output;
    }
    let mut start = 1;
    if !body
        .get(start)
        .is_some_and(|token| token.token.section().is_some())
    {
        let next = body[start..]
            .iter()
            .position(|token| token.token.section().is_some())
            .map_or(body.len(), |next| start + next);
        output.sections.push(parse_section(
            SectionName::Nameless,
            0,
            Span {
                start: header.span.end,
                end: body.get(next).map_or(end, |t| t.span.start),
            },
            &body[start..next],
            source,
            limits,
            &mut output.diagnostics,
        ));
        start = next;
    }
    while start < body.len() {
        let header = &body[start];
        let section = header.token.section().expect("section boundary");
        let class = match header.token {
            Token::StatementSection(_) => 0,
            Token::SettingsSection(_) => 1,
            _ => 2,
        };
        let next = body[start + 1..]
            .iter()
            .position(|t| t.token.section().is_some())
            .map_or(body.len(), |next| start + 1 + next);
        output.sections.push(parse_section(
            section.name,
            class,
            Span {
                start: header.span.start,
                end: body.get(next).map_or(end, |t| t.span.start),
            },
            &body[start + 1..next],
            source,
            limits,
            &mut output.diagnostics,
        ));
        start = next;
    }
    output
}

pub fn parse(source: &str, limits: &Limits) -> Result<ParseOutput, Diagnostic> {
    let source = preprocess(source, limits)?;
    let tokens = lex(&source, limits)?;
    let mut formulas = Vec::new();
    let mut diagnostics = Vec::new();
    let mut index = 0;
    let mut separator_required = false;
    while index < tokens.len() {
        if tokens[index].token == Token::Newline {
            separator_required = false;
            index += 1;
            continue;
        }
        if !matches!(tokens[index].token, Token::FormulaName(_)) {
            let mut warning =
                source.diagnostic(tokens[index].span.start, "Ignored tokens outside a formula");
            warning.severity = Severity::Warning;
            diagnostics.push(warning);
            while index < tokens.len() && !matches!(tokens[index].token, Token::FormulaName(_)) {
                if tokens[index].token == Token::Newline {
                    separator_required = false;
                }
                index += 1;
            }
            continue;
        }
        let header = index;
        index += 1;
        while index < tokens.len()
            && !matches!(
                tokens[index].token,
                Token::FormulaEnd | Token::FormulaName(_)
            )
        {
            index += 1;
        }
        let closed = index < tokens.len() && tokens[index].token == Token::FormulaEnd;
        let end = tokens.get(index).map_or(source.text.len(), |t| {
            if closed {
                t.span.end
            } else {
                t.span.start
            }
        });
        let mut entry = formula(
            &tokens[header],
            &tokens[header + 1..index],
            end,
            &source,
            limits,
        );
        if !closed {
            entry.diagnostics.push(source.diagnostic(
                tokens.get(index).map_or(end, |t| t.span.start),
                "Syntax error: missing closing brace",
            ));
        }
        if separator_required {
            entry.diagnostics.push(source.diagnostic(
                tokens[header].span.start,
                "Expected newline between formulas",
            ));
        }
        diagnostics.extend(entry.diagnostics.iter().cloned());
        formulas.push(entry);
        if closed {
            index += 1;
        }
        separator_required = closed;
    }
    Ok(ParseOutput {
        source,
        formulas,
        diagnostics,
    })
}
