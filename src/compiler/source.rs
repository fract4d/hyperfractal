//! Formula preprocessing, source-location mapping, diagnostics, and resource limits.

use std::{borrow::Cow, collections::HashSet, fmt, sync::OnceLock};

use base64::{
    alphabet,
    engine::{GeneralPurpose, GeneralPurposeConfig},
    Engine,
};
use regex::Regex;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Span {
    pub start: usize,
    pub end: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Location {
    pub offset: usize,
    pub line: usize,
    pub column: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Diagnostic {
    pub location: Location,
    pub message: String,
    pub severity: Severity,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Severity {
    Error,
    Warning,
}

impl fmt::Display for Diagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}:{}: {}",
            self.location.line, self.location.column, self.message
        )
    }
}

impl std::error::Error for Diagnostic {}

#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub max_source_bytes: usize,
    pub max_expanded_bytes: usize,
    pub max_tokens: usize,
    pub max_nesting: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_source_bytes: 4 * 1024 * 1024,
            max_expanded_bytes: 4 * 1024 * 1024,
            max_tokens: 1_000_000,
            max_nesting: 128,
        }
    }
}

#[derive(Debug)]
pub struct PreprocessedSource {
    pub text: String,
    original: String,
    origins: Vec<usize>,
    original_lines: Vec<usize>,
    expanded_lines: Vec<usize>,
}

fn source_lines(text: &str) -> impl Iterator<Item = &str> {
    let mut characters = text.char_indices().peekable();
    let mut start = 0;
    std::iter::from_fn(move || {
        while let Some((offset, character)) = characters.next() {
            if matches!(
                character,
                '\n' | '\r'
                    | '\x0b'
                    | '\x0c'
                    | '\x1c'
                    | '\x1d'
                    | '\x1e'
                    | '\u{85}'
                    | '\u{2028}'
                    | '\u{2029}'
            ) {
                let mut end = offset + character.len_utf8();
                if character == '\r' && matches!(characters.peek(), Some((_, '\n'))) {
                    end = characters.next().expect("paired newline").0 + 1;
                }
                let line = &text[start..end];
                start = end;
                return Some(line);
            }
        }
        if start < text.len() {
            let line = &text[start..];
            start = text.len();
            Some(line)
        } else {
            None
        }
    })
}

fn line_starts(text: &str) -> Vec<usize> {
    let mut offset = 0;
    let mut lines = vec![0];
    for line in source_lines(text) {
        offset += line.len();
        if line.ends_with([
            '\n', '\r', '\x0b', '\x0c', '\x1c', '\x1d', '\x1e', '\u{85}', '\u{2028}', '\u{2029}',
        ]) {
            lines.push(offset);
        }
    }
    lines
}

fn location(text: &str, lines: &[usize], offset: usize) -> Location {
    let offset = offset.min(text.len());
    let line = lines.partition_point(|start| *start <= offset);
    let start = lines[line.saturating_sub(1)];
    Location {
        offset,
        line,
        column: text[start..offset].chars().count() + 1,
    }
}

impl PreprocessedSource {
    pub fn identity(text: &str, limits: &Limits) -> Result<Self, Diagnostic> {
        let lines = line_starts(text);
        if text.len() > limits.max_source_bytes || text.len() > limits.max_expanded_bytes {
            return Err(Diagnostic {
                location: location(text, &lines, 0),
                message: "Source exceeds the input or expansion limit".into(),
                severity: Severity::Error,
            });
        }
        Ok(Self {
            text: text.into(),
            original: text.into(),
            origins: (0..=text.len()).collect(),
            original_lines: lines.clone(),
            expanded_lines: lines,
        })
    }

    pub fn original_location(&self, offset: usize) -> Location {
        let original = self.origins[offset.min(self.text.len())];
        location(&self.original, &self.original_lines, original)
    }

    pub fn expanded_location(&self, offset: usize) -> Location {
        location(&self.text, &self.expanded_lines, offset)
    }

    pub fn original_span(&self, span: Span) -> Span {
        assert!(span.start <= span.end && span.end <= self.text.len());
        let start = self.origins[span.start];
        let end = if span.start == span.end {
            start
        } else {
            (self.origins[span.end - 1] + 1).min(self.original.len())
        };
        Span { start, end }
    }

    pub(crate) fn diagnostic(&self, offset: usize, message: impl Into<String>) -> Diagnostic {
        Diagnostic {
            location: self.original_location(offset),
            message: message.into(),
            severity: Severity::Error,
        }
    }
}

struct Piece<'a> {
    text: Cow<'a, str>,
    offset: usize,
    encoded: bool,
}

struct Builder<'a> {
    original: &'a str,
    lines: Vec<usize>,
    text: String,
    origins: Vec<usize>,
    limit: usize,
}

impl Builder<'_> {
    fn error(&self, offset: usize, message: impl Into<String>) -> Diagnostic {
        Diagnostic {
            location: location(self.original, &self.lines, offset),
            message: message.into(),
            severity: Severity::Error,
        }
    }

    fn append(&mut self, text: &str, offset: usize, encoded: bool) -> Result<(), Diagnostic> {
        if text.len() > self.limit.saturating_sub(self.text.len()) {
            return Err(self.error(offset, "Preprocessed source exceeds the expansion limit"));
        }
        self.text.push_str(text);
        if encoded {
            self.origins.extend(std::iter::repeat_n(offset, text.len()));
        } else {
            self.origins.extend(offset..offset + text.len());
        }
        Ok(())
    }
}

fn pieces<'a>(builder: &Builder<'a>, limits: &Limits) -> Result<Vec<Piece<'a>>, Diagnostic> {
    let mut output = Vec::new();
    let mut encoded: Option<(usize, String)> = None;
    let mut offset = 0;
    for line in source_lines(builder.original) {
        let content = if let Some(stripped) = line.strip_prefix("::") {
            encoded.get_or_insert_with(|| (offset, String::new()));
            stripped
        } else {
            line
        };
        if let Some((anchor, data)) = &mut encoded {
            if line.starts_with('}') {
                let padding = data.chars().rev().take_while(|c| *c == '=').count();
                let estimated = (data.len() / 4).saturating_mul(3).saturating_sub(padding);
                if estimated > limits.max_expanded_bytes {
                    return Err(
                        builder.error(*anchor, "Encoded source exceeds the expansion limit")
                    );
                }
                // Legacy encoded sources can have noncanonical padding bits.
                let decoder = GeneralPurpose::new(
                    &alphabet::STANDARD,
                    GeneralPurposeConfig::new().with_decode_allow_trailing_bits(true),
                );
                let bytes = decoder.decode(data.as_bytes()).map_err(|error| {
                    builder.error(*anchor, format!("Invalid Base64 source: {error}"))
                })?;
                let decoded: String = bytes.iter().map(|byte| char::from(*byte)).collect();
                if decoded.len() > limits.max_expanded_bytes {
                    return Err(
                        builder.error(*anchor, "Encoded source exceeds the expansion limit")
                    );
                }
                output.push(Piece {
                    text: Cow::Owned(decoded),
                    offset: *anchor,
                    encoded: true,
                });
                encoded = None;
            } else {
                data.push_str(content.trim());
            }
        } else {
            output.push(Piece {
                text: Cow::Borrowed(line),
                offset,
                encoded: false,
            });
        }
        offset += line.len();
    }
    if let Some((anchor, _)) = encoded {
        return Err(builder.error(anchor, "Unterminated encoded source block"));
    }
    Ok(output)
}

pub fn preprocess(original: &str, limits: &Limits) -> Result<PreprocessedSource, Diagnostic> {
    let mut builder = Builder {
        original,
        lines: line_starts(original),
        text: String::new(),
        origins: Vec::new(),
        limit: limits.max_expanded_bytes,
    };
    if original.len() > limits.max_source_bytes {
        return Err(builder.error(0, "Source exceeds the input limit"));
    }
    static DIRECTIVE: OnceLock<Regex> = OnceLock::new();
    static CONTINUATION: OnceLock<Regex> = OnceLock::new();
    let directive = DIRECTIVE.get_or_init(|| {
        Regex::new(r"(?i)^\s*\$(ifdef|else|endif|define|undef)(?:\s+([a-z][a-z0-9_]*))?")
            .expect("static directive regex")
    });
    let continuation =
        CONTINUATION.get_or_init(|| Regex::new(r"\\\r?\s*\n").expect("static continuation regex"));
    let mut defines = HashSet::new();
    let mut stack: Vec<(usize, bool)> = Vec::new();
    let mut active = true;
    let mut continued = false;
    let mut padding = 0;
    for piece in pieces(&builder, limits)? {
        let start = if continued {
            piece.text.len() - piece.text.trim_start_matches([' ', '\t']).len()
        } else {
            0
        };
        let text = &piece.text[start..];
        let anchor = if piece.encoded {
            piece.offset
        } else {
            piece.offset + start
        };
        let mut pass = active;
        if let Some(captures) = directive.captures(text) {
            let name = captures[1].to_ascii_lowercase();
            let variable = || {
                captures
                    .get(2)
                    .map(|value| value.as_str().to_string())
                    .ok_or_else(|| {
                        builder.error(
                            anchor,
                            format!("${} without variable", name.to_ascii_uppercase()),
                        )
                    })
            };
            pass = false;
            match name.as_str() {
                "ifdef" => {
                    let variable = variable()?;
                    if stack.len() >= limits.max_nesting {
                        return Err(
                            builder.error(anchor, "Conditional nesting exceeds the nesting limit")
                        );
                    }
                    active = active && defines.contains(&variable);
                    stack.push((anchor, active));
                }
                "else" => {
                    let parent = stack.iter().rev().nth(1).is_none_or(|(_, truth)| *truth);
                    let (_, truth) = stack
                        .last_mut()
                        .ok_or_else(|| builder.error(anchor, "$ELSE without $IFDEF"))?;
                    active = !active && parent;
                    *truth = active;
                }
                "endif" => {
                    stack
                        .pop()
                        .ok_or_else(|| builder.error(anchor, "$ENDIF without $IFDEF"))?;
                    active = stack.last().is_none_or(|(_, truth)| *truth);
                }
                "define" if active => {
                    defines.insert(variable()?);
                }
                "undef" if active => {
                    defines.remove(&variable()?);
                }
                "define" | "undef" => {}
                _ => unreachable!("recognized directive"),
            }
        }
        let matches: Vec<_> = continuation.find_iter(text).collect();
        continued = !matches.is_empty();
        if continued {
            padding += 1;
        }
        if pass {
            let mut previous = 0;
            for found in matches {
                let origin = if piece.encoded {
                    anchor
                } else {
                    anchor + previous
                };
                builder.append(&text[previous..found.start()], origin, piece.encoded)?;
                previous = found.end();
            }
            let origin = if piece.encoded {
                anchor
            } else {
                anchor + previous
            };
            builder.append(&text[previous..], origin, piece.encoded)?;
            if !continued {
                for _ in 0..padding {
                    builder.append("\n", anchor, true)?;
                }
            }
        } else {
            builder.append("\n", anchor, true)?;
        }
        if !continued {
            padding = 0;
        }
    }
    if let Some((anchor, _)) = stack.last() {
        return Err(builder.error(*anchor, "$IFDEF without $ENDIF"));
    }
    builder.origins.push(original.len());
    let expanded_lines = line_starts(&builder.text);
    Ok(PreprocessedSource {
        text: builder.text,
        original: original.to_string(),
        origins: builder.origins,
        original_lines: builder.lines,
        expanded_lines,
    })
}
