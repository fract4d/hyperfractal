//! Tokenizes preprocessed formula text while preserving source spans.

use std::sync::OnceLock;

use regex::Regex;

use super::{
    source::{Diagnostic, Limits, PreprocessedSource, Span},
    syntax::{Datatype, SectionName},
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TypeToken {
    pub datatype: Datatype,
    pub spelling: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SectionToken {
    pub name: SectionName,
    pub spelling: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Token {
    Number(String),
    Imaginary(String),
    Identifier(String),
    String(String),
    Boolean(String),
    FormulaName(String),
    Type(TypeToken),
    StatementSection(SectionToken),
    SettingsSection(SectionToken),
    MetadataSection(SectionToken),
    Plus,
    Minus,
    Times,
    Divide,
    Mod,
    Power,
    LeftParen,
    RightParen,
    LeftArray,
    RightArray,
    Magnitude,
    Not,
    Or,
    And,
    Equal,
    NotEqual,
    Less,
    LessEqual,
    Greater,
    GreaterEqual,
    Assign,
    Comma,
    Newline,
    FormulaEnd,
    Else,
    ElseIf,
    EndFunc,
    EndHeading,
    EndIf,
    EndParam,
    EndWhile,
    Func,
    Heading,
    If,
    Param,
    Repeat,
    Until,
    While,
    Invalid(char),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpannedToken {
    pub span: Span,
    pub token: Token,
}

impl Token {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Number(_) => "NUMBER",
            Self::Imaginary(_) => "COMPLEX",
            Self::Identifier(_) => "ID",
            Self::String(_) => "STRING",
            Self::Boolean(_) => "CONST",
            Self::FormulaName(_) => "FORM_ID",
            Self::Type(_) => "TYPE",
            Self::StatementSection(_) => "SECT_STM",
            Self::SettingsSection(_) => "SECT_SET",
            Self::MetadataSection(_) => "SECT_PARMS",
            Self::Plus => "PLUS",
            Self::Minus => "MINUS",
            Self::Times => "TIMES",
            Self::Divide => "DIVIDE",
            Self::Mod => "MOD",
            Self::Power => "POWER",
            Self::LeftParen => "LPAREN",
            Self::RightParen => "RPAREN",
            Self::LeftArray => "LARRAY",
            Self::RightArray => "RARRAY",
            Self::Magnitude => "MAG",
            Self::Not => "BOOL_NEG",
            Self::Or => "BOOL_OR",
            Self::And => "BOOL_AND",
            Self::Equal => "EQ",
            Self::NotEqual => "NEQ",
            Self::Less => "LT",
            Self::LessEqual => "LTE",
            Self::Greater => "GT",
            Self::GreaterEqual => "GTE",
            Self::Assign => "ASSIGN",
            Self::Comma => "COMMA",
            Self::Newline => "NEWLINE",
            Self::FormulaEnd => "FORM_END",
            Self::Else => "ELSE",
            Self::ElseIf => "ELSEIF",
            Self::EndFunc => "ENDFUNC",
            Self::EndHeading => "ENDHEADING",
            Self::EndIf => "ENDIF",
            Self::EndParam => "ENDPARAM",
            Self::EndWhile => "ENDWHILE",
            Self::Func => "FUNC",
            Self::Heading => "HEADING",
            Self::If => "IF",
            Self::Param => "PARAM",
            Self::Repeat => "REPEAT",
            Self::Until => "UNTIL",
            Self::While => "WHILE",
            Self::Invalid(_) => "error",
        }
    }

    pub fn spelling(&self) -> String {
        match self {
            Self::Number(s)
            | Self::Imaginary(s)
            | Self::Identifier(s)
            | Self::String(s)
            | Self::Boolean(s)
            | Self::FormulaName(s) => s.clone(),
            Self::Type(value) => value.spelling.clone(),
            Self::StatementSection(value)
            | Self::SettingsSection(value)
            | Self::MetadataSection(value) => value.spelling.clone(),
            Self::Plus => "+".into(),
            Self::Minus => "-".into(),
            Self::Times => "*".into(),
            Self::Divide => "/".into(),
            Self::Mod => "%".into(),
            Self::Power => "^".into(),
            Self::LeftParen => "(".into(),
            Self::RightParen => ")".into(),
            Self::LeftArray => "[".into(),
            Self::RightArray => "]".into(),
            Self::Magnitude => "|".into(),
            Self::Not => "!".into(),
            Self::Or => "||".into(),
            Self::And => "&&".into(),
            Self::Equal => "==".into(),
            Self::NotEqual => "!=".into(),
            Self::Less => "<".into(),
            Self::LessEqual => "<=".into(),
            Self::Greater => ">".into(),
            Self::GreaterEqual => ">=".into(),
            Self::Assign => "=".into(),
            Self::Comma => ",".into(),
            Self::Newline => "\n".into(),
            Self::FormulaEnd => "}".into(),
            Self::Invalid(c) => c.to_string(),
            _ => self.name().to_ascii_lowercase(),
        }
    }

    pub fn section(&self) -> Option<&SectionToken> {
        match self {
            Self::StatementSection(section)
            | Self::SettingsSection(section)
            | Self::MetadataSection(section) => Some(section),
            _ => None,
        }
    }
}

fn identifier(word: &str) -> Token {
    match word.to_ascii_lowercase().as_str() {
        "bool" => Token::Type(TypeToken {
            datatype: Datatype::Bool,
            spelling: word.into(),
        }),
        "int" => Token::Type(TypeToken {
            datatype: Datatype::Int,
            spelling: word.into(),
        }),
        "float" => Token::Type(TypeToken {
            datatype: Datatype::Float,
            spelling: word.into(),
        }),
        "complex" => Token::Type(TypeToken {
            datatype: Datatype::Complex,
            spelling: word.into(),
        }),
        "hyper" => Token::Type(TypeToken {
            datatype: Datatype::Hyper,
            spelling: word.into(),
        }),
        "color" => Token::Type(TypeToken {
            datatype: Datatype::Color,
            spelling: word.into(),
        }),
        "grad" => Token::Type(TypeToken {
            datatype: Datatype::Gradient,
            spelling: word.into(),
        }),
        "image" => Token::Type(TypeToken {
            datatype: Datatype::Image,
            spelling: word.into(),
        }),
        "true" | "false" | "yes" | "no" => Token::Boolean(word.into()),
        "else" => Token::Else,
        "elseif" => Token::ElseIf,
        "endfunc" => Token::EndFunc,
        "endheading" => Token::EndHeading,
        "endif" => Token::EndIf,
        "endparam" => Token::EndParam,
        "endwhile" => Token::EndWhile,
        "func" => Token::Func,
        "heading" => Token::Heading,
        "if" => Token::If,
        "param" => Token::Param,
        "repeat" => Token::Repeat,
        "until" => Token::Until,
        "while" => Token::While,
        _ => Token::Identifier(word.into()),
    }
}

fn section(word: &str) -> Option<Token> {
    use SectionName::*;
    let (name, class) = match word.to_ascii_lowercase().as_str() {
        "" => (Unnamed, 0),
        "global" => (Global, 0),
        "transform" => (Transform, 0),
        "init" => (Init, 0),
        "loop" => (Loop, 0),
        "final" => (Final, 0),
        "bailout" => (Bailout, 0),
        "default" => (Default, 1),
        "switch" => (Switch, 1),
        "builtin" => (Builtin, 1),
        "gradient" => (Gradient, 2),
        "fractal" => (Fractal, 2),
        "layer" => (Layer, 2),
        "mapping" => (Mapping, 2),
        "formula" => (Formula, 2),
        "inside" => (Inside, 2),
        "outside" => (Outside, 2),
        "alpha" => (Alpha, 2),
        "opacity" => (Opacity, 2),
        _ => return None,
    };
    let value = SectionToken {
        name,
        spelling: word.into(),
    };
    Some(match class {
        0 => Token::StatementSection(value),
        1 => Token::SettingsSection(value),
        _ => Token::MetadataSection(value),
    })
}

pub fn lex(source: &PreprocessedSource, limits: &Limits) -> Result<Vec<SpannedToken>, Diagnostic> {
    static COMMENT_FORM: OnceLock<Regex> = OnceLock::new();
    static FORM: OnceLock<Regex> = OnceLock::new();
    static NUMBER: OnceLock<Regex> = OnceLock::new();
    static ID: OnceLock<Regex> = OnceLock::new();
    static ESCAPED: OnceLock<Regex> = OnceLock::new();
    static STRING_CONTINUE: OnceLock<Regex> = OnceLock::new();
    let comment = COMMENT_FORM.get_or_init(|| Regex::new(r"^;?[Cc]omment\s*\{[^}]*\}").unwrap());
    let form = FORM.get_or_init(|| Regex::new(r#"[^\r\n;"{]+\{"#).unwrap());
    let number = NUMBER.get_or_init(|| {
        Regex::new(r"^(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[Ee][+-]?[0-9]+)?i?").unwrap()
    });
    let id = ID.get_or_init(|| Regex::new(r"^[@#]?[a-zA-Z_][a-zA-Z0-9_]*").unwrap());
    let escaped = ESCAPED.get_or_init(|| Regex::new(r"^\\\r?\s*\n").unwrap());
    let string_continue = STRING_CONTINUE.get_or_init(|| Regex::new(r"\\\r?\n[ \t\x0b]*").unwrap());
    let mut tokens = Vec::new();
    let mut forms = form.find_iter(&source.text).peekable();
    let mut offset = 0;
    while offset < source.text.len() {
        let remaining = &source.text[offset..];
        let first = remaining.chars().next().unwrap();
        if matches!(first, ' ' | '\t' | '\r') {
            offset += 1;
            continue;
        }
        if let Some(found) = comment.find(remaining).or_else(|| escaped.find(remaining)) {
            offset += found.end();
            continue;
        }
        while forms.peek().is_some_and(|found| found.end() <= offset) {
            forms.next();
        }
        let header = forms.peek().filter(|found| found.start() <= offset);
        let (token, length) = if let Some(found) = header {
            let length = found.end() - offset;
            (
                Token::FormulaName(remaining[..length - 1].trim_end().into()),
                length,
            )
        } else if let Some(found) = number.find(remaining) {
            let value = found.as_str();
            (
                if let Some(imaginary) = value.strip_suffix('i') {
                    Token::Imaginary(imaginary.into())
                } else {
                    Token::Number(value.into())
                },
                found.end(),
            )
        } else if let Some(found) = id.find(remaining) {
            let word = found.as_str();
            if remaining[found.end()..].starts_with(':') {
                if let Some(token) = section(word) {
                    (token, found.end() + 1)
                } else {
                    (identifier(word), found.end())
                }
            } else {
                (identifier(word), found.end())
            }
        } else if first == ';' {
            offset += remaining.find('\n').unwrap_or(remaining.len());
            continue;
        } else if first == '"' {
            if let Some(end) = remaining[1..].find('"') {
                let value = &remaining[1..end + 1];
                (
                    Token::String(string_continue.replace_all(value, "").into_owned()),
                    end + 2,
                )
            } else {
                (Token::Invalid(first), first.len_utf8())
            }
        } else {
            let pair = remaining.get(..2);
            let two = match pair {
                Some("||") => Some(Token::Or),
                Some("&&") => Some(Token::And),
                Some("==") => Some(Token::Equal),
                Some("!=") => Some(Token::NotEqual),
                Some("<=") => Some(Token::LessEqual),
                Some(">=") => Some(Token::GreaterEqual),
                _ => None,
            };
            if let Some(token) = two {
                (token, 2)
            } else {
                (
                    match first {
                        '+' => Token::Plus,
                        '-' => Token::Minus,
                        '*' => Token::Times,
                        '/' => Token::Divide,
                        '%' => Token::Mod,
                        '^' => Token::Power,
                        '(' => Token::LeftParen,
                        ')' => Token::RightParen,
                        '[' => Token::LeftArray,
                        ']' => Token::RightArray,
                        '|' => Token::Magnitude,
                        '!' => Token::Not,
                        '<' => Token::Less,
                        '>' => Token::Greater,
                        '=' => Token::Assign,
                        ',' => Token::Comma,
                        '\n' => Token::Newline,
                        '}' => Token::FormulaEnd,
                        ':' => section("").expect("unnamed section"),
                        _ => Token::Invalid(first),
                    },
                    first.len_utf8(),
                )
            }
        };
        if tokens.len() >= limits.max_tokens {
            return Err(source.diagnostic(offset, "Source exceeds the token limit"));
        }
        tokens.push(SpannedToken {
            span: Span {
                start: offset,
                end: offset + length,
            },
            token,
        });
        offset += length;
    }
    Ok(tokens)
}
