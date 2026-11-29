//! Parsed formula syntax trees and source-level language constructs.

use super::source::Span;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Datatype {
    Bool,
    Int,
    Float,
    Complex,
    Hyper,
    Color,
    Gradient,
    Image,
}

impl Datatype {
    pub fn name(self) -> &'static str {
        match self {
            Self::Bool => "bool",
            Self::Int => "int",
            Self::Float => "float",
            Self::Complex => "complex",
            Self::Hyper => "hyper",
            Self::Color => "color",
            Self::Gradient => "grad",
            Self::Image => "image",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinaryOperator {
    Add,
    Subtract,
    Multiply,
    Divide,
    Remainder,
    Power,
    And,
    Or,
    Equal,
    NotEqual,
    Less,
    LessEqual,
    Greater,
    GreaterEqual,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnaryOperator {
    Negate,
    Not,
    SquaredMagnitude,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Literal {
    Integer(String),
    Float(String),
    Bool(bool),
    Strings(Vec<String>),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Expression {
    pub span: Span,
    pub kind: ExpressionKind,
    pub(crate) depth: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub enum ExpressionKind {
    Literal(Literal),
    Identifier(String),
    Call {
        name: String,
        arguments: Vec<Expression>,
    },
    Index {
        name: String,
        indices: Vec<Expression>,
    },
    Complex(Box<Expression>, Box<Expression>),
    Unary(UnaryOperator, Box<Expression>),
    Binary(BinaryOperator, Box<Expression>, Box<Expression>),
    Assignment(Box<Expression>, Box<Expression>),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Statement {
    pub span: Span,
    pub kind: StatementKind,
    pub(crate) depth: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub enum StatementKind {
    Expression(Expression),
    Declaration {
        datatype: Datatype,
        name: String,
        initializer: Option<Box<Statement>>,
    },
    ArrayDeclaration {
        datatype: Datatype,
        name: String,
        dimensions: Vec<Expression>,
    },
    If {
        condition: Expression,
        then_body: Vec<Statement>,
        else_body: Option<Vec<Statement>>,
    },
    While {
        condition: Expression,
        body: Vec<Statement>,
    },
    Repeat {
        condition: Expression,
        body: Vec<Statement>,
    },
    Invalid,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Setting {
    pub span: Span,
    pub kind: SettingKind,
}

#[derive(Clone, Debug, PartialEq)]
pub enum SettingKind {
    Value {
        name: String,
        value: Expression,
    },
    Type {
        name: String,
        datatype: Datatype,
    },
    Parameter {
        name: String,
        datatype: Option<Datatype>,
        settings: Vec<Setting>,
    },
    Function {
        name: String,
        datatype: Datatype,
        settings: Vec<Setting>,
    },
    Heading(Vec<Setting>),
    Invalid,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SectionName {
    Nameless,
    Unnamed,
    Global,
    Transform,
    Init,
    Loop,
    Final,
    Bailout,
    Default,
    Switch,
    Builtin,
    Gradient,
    Fractal,
    Layer,
    Mapping,
    Formula,
    Inside,
    Outside,
    Alpha,
    Opacity,
}

impl SectionName {
    pub fn name(self) -> &'static str {
        match self {
            Self::Nameless => "nameless",
            Self::Unnamed => "",
            Self::Global => "global",
            Self::Transform => "transform",
            Self::Init => "init",
            Self::Loop => "loop",
            Self::Final => "final",
            Self::Bailout => "bailout",
            Self::Default => "default",
            Self::Switch => "switch",
            Self::Builtin => "builtin",
            Self::Gradient => "gradient",
            Self::Fractal => "fractal",
            Self::Layer => "layer",
            Self::Mapping => "mapping",
            Self::Formula => "formula",
            Self::Inside => "inside",
            Self::Outside => "outside",
            Self::Alpha => "alpha",
            Self::Opacity => "opacity",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Section {
    pub span: Span,
    pub name: SectionName,
    pub body: SectionBody,
}

#[derive(Clone, Debug, PartialEq)]
pub enum SectionBody {
    Statements(Vec<Statement>),
    Settings(Vec<Setting>),
    Metadata(Vec<Setting>),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Formula {
    pub span: Span,
    pub name: String,
    pub symmetry: Option<String>,
    pub sections: Vec<Section>,
    pub diagnostics: Vec<super::source::Diagnostic>,
}

impl Formula {
    pub fn is_valid(&self) -> bool {
        self.diagnostics.is_empty()
    }
}
