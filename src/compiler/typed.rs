//! Typed formula definitions, expressions, and GUI parameter schemas.

use super::{
    source::{Diagnostic, Location, Span},
    syntax,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Type {
    Bool,
    Int,
    Float,
    Complex,
    Color,
    String,
    Hyper,
    Gradient,
    Image,
    VoidArray,
    IntArray,
    FloatArray,
    ComplexArray,
}

impl Type {
    pub fn name(self) -> &'static str {
        match self {
            Self::Bool => "bool",
            Self::Int => "int",
            Self::Float => "float",
            Self::Complex => "complex",
            Self::Color => "color",
            Self::String => "string",
            Self::Hyper => "hyper",
            Self::Gradient => "grad",
            Self::Image => "image",
            Self::VoidArray => "array",
            Self::IntArray => "int array",
            Self::FloatArray => "float array",
            Self::ComplexArray => "complex array",
        }
    }

    pub fn can_cast_to(self, target: Self) -> bool {
        self == target
            || match self {
                Self::Bool | Self::Int => matches!(
                    target,
                    Self::Bool | Self::Int | Self::Float | Self::Complex | Self::Hyper
                ),
                Self::Float => matches!(target, Self::Bool | Self::Complex | Self::Hyper),
                Self::Complex => matches!(target, Self::Bool | Self::Hyper),
                Self::Hyper => target == Self::Bool,
                Self::VoidArray => matches!(
                    target,
                    Self::IntArray | Self::FloatArray | Self::ComplexArray
                ),
                _ => false,
            }
    }

    pub fn is_core(self) -> bool {
        matches!(self, Self::Bool | Self::Int | Self::Float | Self::Complex)
    }

    pub fn zero(self) -> Constant {
        match self {
            Self::Bool => Constant::Bool(false),
            Self::Int => Constant::Int(0),
            Self::Float => Constant::Float(0.0),
            Self::Complex => Constant::Complex([0.0; 2]),
            Self::Color => Constant::ColorComponents([0.0; 4]),
            Self::Hyper => Constant::Hyper([0.0; 4]),
            Self::String => Constant::Strings(vec![String::new()]),
            Self::Gradient => Constant::Gradient,
            Self::Image => Constant::Image,
            other => Constant::Array(other),
        }
    }

    pub fn array_element(self) -> Option<Self> {
        match self {
            Self::IntArray => Some(Self::Int),
            Self::FloatArray => Some(Self::Float),
            Self::ComplexArray => Some(Self::Complex),
            _ => None,
        }
    }
}

impl From<syntax::Datatype> for Type {
    fn from(value: syntax::Datatype) -> Self {
        match value {
            syntax::Datatype::Bool => Self::Bool,
            syntax::Datatype::Int => Self::Int,
            syntax::Datatype::Float => Self::Float,
            syntax::Datatype::Complex => Self::Complex,
            syntax::Datatype::Hyper => Self::Hyper,
            syntax::Datatype::Color => Self::Color,
            syntax::Datatype::Gradient => Self::Gradient,
            syntax::Datatype::Image => Self::Image,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Constant {
    Unavailable(Type),
    Bool(bool),
    Int(i32),
    Float(f64),
    Complex([f64; 2]),
    Hyper([f64; 4]),
    ColorComponents([f64; 4]),
    Rgb([f64; 3]),
    Strings(Vec<String>),
    Gradient,
    Image,
    Array(Type),
}

impl Constant {
    pub fn datatype(&self) -> Type {
        match self {
            Self::Unavailable(t) => *t,
            Self::Bool(_) => Type::Bool,
            Self::Int(_) => Type::Int,
            Self::Float(_) => Type::Float,
            Self::Complex(_) => Type::Complex,
            Self::Hyper(_) => Type::Hyper,
            Self::ColorComponents(_) | Self::Rgb(_) => Type::Color,
            Self::Strings(_) => Type::String,
            Self::Gradient => Type::Gradient,
            Self::Image => Type::Image,
            Self::Array(t) => *t,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SymbolId(pub usize);
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ParameterId(pub usize);
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FunctionParameterId(pub usize);
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BuiltinId(pub usize);

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Signature {
    pub arguments: Vec<Type>,
    pub result: Type,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Storage {
    Local,
    Context,
    Parameter(ParameterId),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Symbol {
    pub id: SymbolId,
    pub name: String,
    pub datatype: Type,
    pub initial: Constant,
    pub storage: Storage,
    pub location: Location,
    pub array_dimensions: Option<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Component {
    Real,
    Imaginary,
    J,
    K,
    RealImaginary,
    JK,
    Red,
    Green,
    Blue,
    Alpha,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Place {
    pub span: Span,
    pub datatype: Type,
    pub kind: PlaceKind,
}

#[derive(Clone, Debug, PartialEq)]
pub enum PlaceKind {
    Symbol(SymbolId),
    Component {
        base: Box<Place>,
        component: Component,
    },
    Index {
        array: SymbolId,
        indices: Vec<Expression>,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CallTarget {
    Builtin(BuiltinId),
    FunctionParameter(FunctionParameterId),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Expression {
    pub span: Span,
    pub datatype: Type,
    pub kind: ExpressionKind,
}

#[derive(Clone, Debug, PartialEq)]
pub enum ExpressionKind {
    UnsupportedIntegerLiteral(String),
    Constant(Constant),
    Read(Place),
    Cast(Box<Expression>),
    Call {
        target: CallTarget,
        arguments: Vec<Expression>,
    },
    // Evaluate the value before computing an indexed/component destination.
    Assign {
        place: Place,
        value: Box<Expression>,
    },
    ShortCircuit {
        operator: syntax::BinaryOperator,
        left: Box<Expression>,
        right: Box<Expression>,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Statement {
    pub span: Span,
    pub kind: StatementKind,
}

#[derive(Clone, Debug, PartialEq)]
pub enum StatementKind {
    Expression(Expression),
    If {
        condition: Expression,
        then_body: Vec<Statement>,
        else_body: Vec<Statement>,
    },
    While {
        condition: Expression,
        body: Vec<Statement>,
    },
    Repeat {
        condition: Expression,
        body: Vec<Statement>,
    },
    Allocate {
        symbol: SymbolId,
        initializer: Expression,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Section {
    pub name: syntax::SectionName,
    pub statements: Vec<Statement>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Parameter {
    pub id: ParameterId,
    pub symbol: SymbolId,
    pub name: String,
    pub datatype: Type,
    pub default: Constant,
    pub initializer: Option<Expression>,
    pub caption: Option<Constant>,
    pub hint: Option<Constant>,
    pub min: Option<Constant>,
    pub max: Option<Constant>,
    pub enumeration: Vec<String>,
    pub location: Location,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FunctionParameter {
    pub id: FunctionParameterId,
    pub name: String,
    pub signature: Signature,
    pub default: String,
    pub choices: Vec<String>,
    pub metadata: std::collections::BTreeMap<String, Constant>,
    pub location: Location,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GuiItem {
    Parameter(ParameterId),
    Function(FunctionParameterId),
    Heading(usize),
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Metadata {
    pub symmetry: Option<String>,
    pub defaults: std::collections::BTreeMap<String, Constant>,
    pub headings: Vec<Vec<syntax::Setting>>,
    pub gui_order: Vec<GuiItem>,
    pub source_sections: Vec<syntax::Section>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FormulaKind {
    Orbit,
    Coloring,
    Transform,
    Gradient,
}

#[derive(Clone, Debug)]
pub struct Definition {
    pub(crate) name: String,
    pub(crate) kind: FormulaKind,
    pub(crate) symbols: Vec<Symbol>,
    pub(crate) parameters: Vec<Parameter>,
    pub(crate) functions: Vec<FunctionParameter>,
    pub(crate) sections: Vec<Section>,
    pub(crate) metadata: Metadata,
    pub(crate) warnings: Vec<Diagnostic>,
    pub(crate) unsupported: Vec<Diagnostic>,
    pub(crate) used_functions: std::collections::HashSet<FunctionParameterId>,
}

impl Definition {
    pub fn name(&self) -> &str {
        &self.name
    }
    pub fn kind(&self) -> FormulaKind {
        self.kind
    }
    pub fn symbols(&self) -> &[Symbol] {
        &self.symbols
    }
    pub fn parameters(&self) -> &[Parameter] {
        &self.parameters
    }
    pub fn function_parameters(&self) -> &[FunctionParameter] {
        &self.functions
    }
    pub fn sections(&self) -> &[Section] {
        &self.sections
    }
    pub fn metadata(&self) -> &Metadata {
        &self.metadata
    }
    pub fn warnings(&self) -> &[Diagnostic] {
        &self.warnings
    }
    pub fn unsupported_features(&self) -> &[Diagnostic] {
        &self.unsupported
    }
    pub fn check_core_support(&self) -> Result<(), &[Diagnostic]> {
        if self.unsupported.is_empty() {
            Ok(())
        } else {
            Err(&self.unsupported)
        }
    }
}
