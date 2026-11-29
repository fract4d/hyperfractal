//! Resolves builtin overloads, aliases, variables, and supported lowering operations.

use super::typed::{BuiltinId, Constant, Signature, Type};

mod data {
    include!("builtin_data.rs");
}

pub(super) struct RawBuiltin {
    source_name: &'static str,
    name: &'static str,
    args: &'static [Type],
    result: Type,
    implementation: &'static str,
    private: bool,
    operator: bool,
    parameter: bool,
}

pub(super) struct RawVariable {
    pub name: &'static str,
    pub datatype: Type,
    pub initial: Constant,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Elementary {
    Add,
    Subtract,
    Multiply,
    Divide,
    Remainder,
    Power,
    Negate,
    Not,
    And,
    Or,
    Equal,
    NotEqual,
    Greater,
    GreaterEqual,
    Less,
    LessEqual,
    Bool,
    Int,
    Float,
    Complex,
    Square,
    Identity,
    Conjugate,
    Flip,
    Real,
    RealSquared,
    Imaginary,
    ImaginarySquared,
    Reciprocal,
    Truncate,
    Round,
    Floor,
    Ceil,
    Zero,
    Abs,
    Magnitude,
    SquaredMagnitude,
    Min,
    Max,
    MaxSquared,
    MinSquared,
    Manhattan,
    Manhattanish,
    ManhattanishSquared,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Math {
    Log,
    Sqrt,
    Exp,
    Sin,
    Cos,
    Cosxx,
    Tan,
    Cotan,
    Sinh,
    Cosh,
    Tanh,
    Cotanh,
    Asin,
    Acos,
    Atan,
    Atan2,
    Asinh,
    Acosh,
    Atanh,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lowering {
    Elementary(Elementary),
    DirectMath(Math),
    Unsupported,
}

#[derive(Clone, Debug)]
pub struct Builtin {
    pub id: BuiltinId,
    pub name: &'static str,
    pub source_name: &'static str,
    pub signature: Signature,
    pub lowering: Lowering,
    pub is_parameter: bool,
}

fn lowering(raw: &RawBuiltin) -> Lowering {
    if !raw.result.is_core() || raw.args.iter().any(|t| !t.is_core()) {
        return Lowering::Unsupported;
    }
    use Elementary::*;
    let elementary = match raw.implementation {
        "add" => Some(Add),
        "sub" => Some(Subtract),
        "mul" => Some(Multiply),
        "div" => Some(Divide),
        "mod" => Some(Remainder),
        "pow" => Some(Power),
        "neg" => Some(Negate),
        "not" => Some(Not),
        "and" => Some(And),
        "or" => Some(Or),
        "eq" => Some(Equal),
        "noteq" => Some(NotEqual),
        "gt" => Some(Greater),
        "gte" => Some(GreaterEqual),
        "lt" => Some(Less),
        "lte" => Some(LessEqual),
        "bool" => Some(Bool),
        "int" => Some(Int),
        "float" => Some(Float),
        "complex" => Some(Complex),
        "sqr" => Some(Square),
        "ident" => Some(Identity),
        "conj" => Some(Conjugate),
        "flip" => Some(Flip),
        "real" => Some(Real),
        "real2" => Some(RealSquared),
        "imag" => Some(Imaginary),
        "imag2" => Some(ImaginarySquared),
        "recip" => Some(Reciprocal),
        "trunc" => Some(Truncate),
        "round" => Some(Round),
        "floor" => Some(Floor),
        "ceil" => Some(Ceil),
        "zero" => Some(Zero),
        "abs" => Some(Abs),
        "cabs" => Some(Magnitude),
        "cmag" => Some(SquaredMagnitude),
        "min" => Some(Min),
        "max" => Some(Max),
        "max2" => Some(MaxSquared),
        "min2" => Some(MinSquared),
        "manhattan" => Some(Manhattan),
        "manhattanish" => Some(Manhattanish),
        "manhattanish2" => Some(ManhattanishSquared),
        _ => None,
    };
    if let Some(op) = elementary {
        return Lowering::Elementary(op);
    }
    let math = match raw.implementation {
        "log" => Math::Log,
        "sqrt" => Math::Sqrt,
        "exp" => Math::Exp,
        "sin" => Math::Sin,
        "cos" => Math::Cos,
        "cosxx" => Math::Cosxx,
        "tan" => Math::Tan,
        "cotan" => Math::Cotan,
        "sinh" => Math::Sinh,
        "cosh" => Math::Cosh,
        "tanh" => Math::Tanh,
        "cotanh" => Math::Cotanh,
        "asin" => Math::Asin,
        "acos" => Math::Acos,
        "atan" => Math::Atan,
        "atan2" => Math::Atan2,
        "asinh" => Math::Asinh,
        "acosh" => Math::Acosh,
        "atanh" => Math::Atanh,
        _ => return Lowering::Unsupported,
    };
    Lowering::DirectMath(math)
}

pub fn all() -> impl Iterator<Item = Builtin> {
    data::BUILTINS
        .iter()
        .enumerate()
        .map(|(index, raw)| Builtin {
            id: BuiltinId(index),
            name: raw.name,
            source_name: raw.source_name,
            signature: Signature {
                arguments: raw.args.to_vec(),
                result: raw.result,
            },
            lowering: lowering(raw),
            is_parameter: raw.parameter,
        })
}

pub fn get(id: BuiltinId) -> Option<Builtin> {
    all().nth(id.0)
}

pub fn canonical_name(name: &str) -> String {
    let name = name.to_lowercase();
    data::ALIASES
        .iter()
        .find(|(alias, _)| *alias == name)
        .map_or(name.clone(), |(_, target)| target.to_string())
}

pub fn overloads(name: &str) -> impl Iterator<Item = Builtin> {
    let name = canonical_name(name);
    all().filter(move |builtin| builtin.source_name == name)
}

pub fn resolve(name: &str, arguments: &[Type]) -> Option<Builtin> {
    overloads(name).find(|builtin| {
        builtin.signature.arguments.len() == arguments.len()
            && arguments
                .iter()
                .zip(&builtin.signature.arguments)
                .all(|(source, target)| source.can_cast_to(*target))
    })
}

pub fn choices(signature: &Signature) -> Vec<String> {
    let mut choices: Vec<_> = data::BUILTINS
        .iter()
        .filter(|raw| {
            !raw.private
                && !raw.operator
                && !raw.parameter
                && raw.args == signature.arguments
                && raw.result == signature.result
        })
        .map(|raw| raw.source_name.to_string())
        .collect();
    choices.sort();
    choices.dedup();
    choices
}

pub(super) fn variable(name: &str) -> Option<&'static RawVariable> {
    let name = canonical_name(name);
    data::VARIABLES
        .iter()
        .find(|variable| variable.name == name)
}
