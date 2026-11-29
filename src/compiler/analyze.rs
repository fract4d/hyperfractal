//! Resolves names and types and derives GUI schemas from parsed formulas.

use std::collections::{HashMap, HashSet};

use super::{
    builtins::{self, Lowering},
    source::{Diagnostic, PreprocessedSource, Severity, Span},
    syntax::{self as ast, BinaryOperator as Binary, SectionName as Name},
    typed::*,
};

type Result<T> = std::result::Result<T, Diagnostic>;

/// Resolve a parsed formula once. The returned definition owns its schema and typed code.
pub fn analyze(
    formula: &ast::Formula,
    source: &PreprocessedSource,
    kind: FormulaKind,
) -> std::result::Result<Definition, Vec<Diagnostic>> {
    if !formula.is_valid() {
        return Err(formula.diagnostics.clone());
    }
    let mut analyzer = Analyzer {
        source,
        definition: Definition {
            name: formula.name.clone(),
            kind,
            symbols: vec![],
            parameters: vec![],
            functions: vec![],
            sections: vec![],
            metadata: Metadata {
                symmetry: formula.symmetry.clone(),
                ..Metadata::default()
            },
            warnings: vec![],
            unsupported: vec![],
            used_functions: HashSet::new(),
        },
        variables: HashMap::new(),
        functions: HashMap::new(),
        declared: HashSet::new(),
        enumerations: HashMap::new(),
        executable: false,
    };
    if let Err(error) = analyzer.run(formula) {
        let mut diagnostics = vec![error];
        diagnostics.extend(analyzer.definition.warnings);
        return Err(diagnostics);
    }
    Ok(analyzer.definition)
}

struct Analyzer<'a> {
    source: &'a PreprocessedSource,
    definition: Definition,
    variables: HashMap<String, SymbolId>,
    functions: HashMap<String, FunctionParameterId>,
    declared: HashSet<String>,
    enumerations: HashMap<String, i32>,
    executable: bool,
}

fn parameter_name(name: &str) -> String {
    if name.starts_with('@') {
        name.to_lowercase()
    } else {
        format!("@{}", name.to_lowercase())
    }
}

impl Analyzer<'_> {
    fn diagnostic(&self, span: Span, message: impl Into<String>, severity: Severity) -> Diagnostic {
        Diagnostic {
            location: self.source.original_location(span.start),
            message: message.into(),
            severity,
        }
    }
    fn error(&self, span: Span, message: impl Into<String>) -> Diagnostic {
        self.diagnostic(span, message, Severity::Error)
    }
    fn warning(&mut self, span: Span, message: impl Into<String>) {
        let diagnostic = self.diagnostic(span, message, Severity::Warning);
        self.definition.warnings.push(diagnostic);
    }
    fn unsupported(&mut self, span: Span, message: impl Into<String>) {
        if self.executable {
            let diagnostic = self.error(span, message);
            if !self.definition.unsupported.contains(&diagnostic) {
                self.definition.unsupported.push(diagnostic);
            }
        }
    }
    fn expression(&mut self, span: Span, datatype: Type, kind: ExpressionKind) -> Expression {
        if !datatype.is_core() {
            self.unsupported(
                span,
                format!(
                    "Executable type '{}' is not supported by the core backend",
                    datatype.name()
                ),
            );
        }
        Expression {
            span,
            datatype,
            kind,
        }
    }
    fn constant(&mut self, span: Span, value: Constant) -> Expression {
        self.expression(span, value.datatype(), ExpressionKind::Constant(value))
    }
    fn cast(&mut self, value: Expression, target: Type) -> Result<Expression> {
        if value.datatype == target {
            return Ok(value);
        }
        if !value.datatype.can_cast_to(target) {
            return Err(self.error(
                value.span,
                format!(
                    "Cannot convert {} to {}",
                    value.datatype.name(),
                    target.name()
                ),
            ));
        }
        self.warning(
            value.span,
            format!(
                "Warning: conversion from {} to {}",
                value.datatype.name(),
                target.name()
            ),
        );
        Ok(self.expression(value.span, target, ExpressionKind::Cast(Box::new(value))))
    }
    fn add_symbol(
        &mut self,
        name: String,
        datatype: Type,
        initial: Constant,
        storage: Storage,
        span: Span,
    ) -> SymbolId {
        let id = SymbolId(self.definition.symbols.len());
        self.definition.symbols.push(Symbol {
            id,
            name: name.clone(),
            datatype,
            initial,
            storage,
            location: self.source.original_location(span.start),
            array_dimensions: None,
        });
        self.variables.insert(name, id);
        id
    }
    fn add_parameter(
        &mut self,
        name: String,
        datatype: Type,
        default: Constant,
        span: Span,
    ) -> ParameterId {
        let id = ParameterId(self.definition.parameters.len());
        let symbol = self.add_symbol(
            name.clone(),
            datatype,
            default.clone(),
            Storage::Parameter(id),
            span,
        );
        self.definition.parameters.push(Parameter {
            id,
            symbol,
            name,
            datatype,
            default,
            initializer: None,
            caption: None,
            hint: None,
            min: None,
            max: None,
            enumeration: vec![],
            location: self.source.original_location(span.start),
        });
        self.definition
            .metadata
            .gui_order
            .push(GuiItem::Parameter(id));
        id
    }
    fn add_function(
        &mut self,
        name: String,
        signature: Signature,
        default: String,
        span: Span,
    ) -> FunctionParameterId {
        let id = FunctionParameterId(self.definition.functions.len());
        let mut metadata = std::collections::BTreeMap::new();
        if name == "@_transfer" {
            metadata.insert(
                "caption".into(),
                Constant::Strings(vec!["Transfer Function".into()]),
            );
        }
        self.definition.functions.push(FunctionParameter {
            id,
            name: name.clone(),
            choices: builtins::choices(&signature),
            signature,
            default,
            metadata,
            location: self.source.original_location(span.start),
        });
        self.functions.insert(name, id);
        self.definition
            .metadata
            .gui_order
            .push(GuiItem::Function(id));
        id
    }
    fn find_function(&mut self, name: &str, span: Span) -> Option<FunctionParameterId> {
        let name = builtins::canonical_name(name);
        if let Some(id) = self.functions.get(&name) {
            return Some(*id);
        }
        if self.variables.contains_key(&name) {
            return None;
        }
        let builtin = builtins::overloads(&name).find(|b| b.is_parameter);
        if let Some(builtin) = builtin {
            return Some(self.add_function(name, builtin.signature, "ident".into(), span));
        }
        None
    }
    fn variable(&mut self, name: &str, span: Span, reading: bool) -> Result<SymbolId> {
        let canonical = builtins::canonical_name(name);
        if let Some(id) = self.variables.get(&canonical) {
            return Ok(*id);
        }
        if self.functions.contains_key(&canonical)
            || builtins::overloads(&canonical).next().is_some()
        {
            return Err(self.error(
                span,
                format!("'{name}' is a function name; perhaps you meant to call it"),
            ));
        }
        if let Some(raw) = builtins::variable(&canonical) {
            return if canonical.starts_with('@') {
                let id = self.add_parameter(canonical, raw.datatype, raw.initial.clone(), span);
                Ok(self.definition.parameters[id.0].symbol)
            } else {
                Ok(self.add_symbol(
                    canonical,
                    raw.datatype,
                    raw.initial.clone(),
                    Storage::Context,
                    span,
                ))
            };
        }
        if reading {
            self.warning(
                span,
                format!(
                    "Uninitialized variable {name} referenced on line {}",
                    self.source.expanded_location(span.start).line
                ),
            );
        }
        if canonical.starts_with('#') {
            return Err(self.error(span, format!("Unknown built-in variable {name}")));
        }
        if canonical.starts_with("t__") {
            return Err(self.error(span, format!("'{name}' uses the reserved t__ prefix")));
        }
        if canonical.starts_with('@') {
            let id = self.add_parameter(canonical, Type::Complex, Type::Complex.zero(), span);
            Ok(self.definition.parameters[id.0].symbol)
        } else {
            Ok(self.add_symbol(
                canonical,
                Type::Complex,
                Type::Complex.zero(),
                Storage::Local,
                span,
            ))
        }
    }
    fn read(&mut self, name: &str, span: Span) -> Result<Expression> {
        if let Some(id) = self.find_function(name, span) {
            if !self.definition.functions[id.0]
                .signature
                .arguments
                .is_empty()
            {
                return Err(self.error(
                    span,
                    format!("'{name}' is a function name; perhaps you meant to call it"),
                ));
            }
            return self.function_call(id, vec![], span);
        }
        if builtins::overloads(name).next().is_some() {
            if builtins::resolve(name, &[]).is_some() {
                return self.builtin_call(name, vec![], span);
            }
            return Err(self.error(
                span,
                format!("'{name}' is a function name; perhaps you meant to call it"),
            ));
        }
        let symbol = self.variable(name, span, true)?;
        let datatype = self.definition.symbols[symbol.0].datatype;
        let place = Place {
            span,
            datatype,
            kind: PlaceKind::Symbol(symbol),
        };
        Ok(self.expression(span, datatype, ExpressionKind::Read(place)))
    }
    fn builtin_call(
        &mut self,
        name: &str,
        mut arguments: Vec<Expression>,
        span: Span,
    ) -> Result<Expression> {
        let mut types: Vec<_> = arguments.iter().map(|argument| argument.datatype).collect();
        let mut builtin = builtins::resolve(name, &types);
        if builtin.is_none()
            && arguments.len() == 2
            && name != "complex"
            && arguments
                .iter()
                .all(|argument| argument.datatype.can_cast_to(Type::Float))
        {
            let complex = self.builtin_call("complex", arguments, span)?;
            arguments = vec![complex];
            types = vec![Type::Complex];
            builtin = builtins::resolve(name, &types);
        }
        let builtin = builtin.ok_or_else(|| {
            self.error(
                span,
                if builtins::overloads(name).next().is_none() {
                    format!("Unknown function {name}")
                } else {
                    format!(
                        "Invalid argument types for {name}({})",
                        types
                            .iter()
                            .map(|t| t.name())
                            .collect::<Vec<_>>()
                            .join(", ")
                    )
                },
            )
        })?;
        let arguments = arguments
            .into_iter()
            .zip(&builtin.signature.arguments)
            .map(|(value, target)| self.cast(value, *target))
            .collect::<Result<Vec<_>>>()?;
        if builtin.lowering == Lowering::Unsupported {
            self.unsupported(
                span,
                format!(
                    "Builtin '{}' with this signature has no core lowering",
                    builtin.name
                ),
            );
        }
        Ok(self.expression(
            span,
            builtin.signature.result,
            ExpressionKind::Call {
                target: CallTarget::Builtin(builtin.id),
                arguments,
            },
        ))
    }
    fn function_call(
        &mut self,
        id: FunctionParameterId,
        mut arguments: Vec<Expression>,
        span: Span,
    ) -> Result<Expression> {
        let signature = self.definition.functions[id.0].signature.clone();
        if self.executable {
            self.definition.used_functions.insert(id);
        }
        if arguments.len() == 2
            && signature.arguments == [Type::Complex]
            && arguments
                .iter()
                .all(|argument| argument.datatype.can_cast_to(Type::Float))
        {
            arguments = vec![self.builtin_call("complex", arguments, span)?];
        }
        if arguments.len() != signature.arguments.len() {
            return Err(self.error(
                span,
                format!(
                    "Invalid argument count for {}",
                    self.definition.functions[id.0].name
                ),
            ));
        }
        let arguments = arguments
            .into_iter()
            .zip(&signature.arguments)
            .map(|(value, target)| self.cast(value, *target))
            .collect::<Result<Vec<_>>>()?;
        Ok(self.expression(
            span,
            signature.result,
            ExpressionKind::Call {
                target: CallTarget::FunctionParameter(id),
                arguments,
            },
        ))
    }
    fn call(&mut self, name: &str, arguments: Vec<Expression>, span: Span) -> Result<Expression> {
        if let Some(id) = self.find_function(name, span) {
            return self.function_call(id, arguments, span);
        }
        let canonical = builtins::canonical_name(name);
        if builtins::overloads(&canonical).next().is_some() {
            if canonical == "gradient" && self.definition.kind == FormulaKind::Coloring {
                if arguments.len() != 1 {
                    return Err(self.error(span, "Invalid argument count for gradient"));
                }
                let argument = self
                    .index_calculation(arguments.into_iter().next().expect("one argument"), span)?;
                return self.builtin_call("gradient", vec![argument], span);
            }
            return self.builtin_call(&canonical, arguments, span);
        }
        let symbol = match self.variables.get(&canonical).copied() {
            Some(symbol) => Some(symbol),
            None if builtins::variable(&canonical).is_some() => {
                Some(self.variable(&canonical, span, false)?)
            }
            None => None,
        };
        if let Some(symbol) = symbol {
            if self.definition.symbols[symbol.0].datatype != Type::Image {
                return Err(self.error(span, format!("'{name}' is not a function")));
            }
            let coordinate = match arguments.len() {
                1 => self.cast(
                    arguments.into_iter().next().expect("one argument"),
                    Type::Complex,
                )?,
                2 => self.builtin_call("complex", arguments, span)?,
                _ => {
                    return Err(self.error(span, format!("Invalid argument count for image {name}")))
                }
            };
            let image = self.read(name, span)?;
            return self.builtin_call("_image", vec![image, coordinate], span);
        }
        if canonical.starts_with('@') {
            let id = self.add_function(
                canonical,
                Signature {
                    arguments: vec![Type::Complex],
                    result: Type::Complex,
                },
                "ident".into(),
                span,
            );
            return self.function_call(id, arguments, span);
        }
        Err(self.error(span, format!("Unknown function {name}")))
    }
    fn expr(&mut self, node: &ast::Expression) -> Result<Expression> {
        use ast::ExpressionKind as Kind;
        match &node.kind {
            Kind::Literal(ast::Literal::Integer(text)) if text.parse::<i32>().is_err() => {
                self.unsupported(
                    node.span,
                    "Integer literal is outside the signed 32-bit range",
                );
                Ok(self.expression(
                    node.span,
                    Type::Int,
                    ExpressionKind::UnsupportedIntegerLiteral(text.clone()),
                ))
            }
            Kind::Literal(ast::Literal::Strings(strings)) => {
                let first = strings
                    .first()
                    .ok_or_else(|| self.error(node.span, "Empty enumeration value"))?;
                let value = self
                    .enumerations
                    .get(&first.to_lowercase())
                    .copied()
                    .ok_or_else(|| self.error(node.span, format!("Unknown enumeration {first}")))?;
                Ok(self.constant(node.span, Constant::Int(value)))
            }
            Kind::Literal(literal) => {
                let constant = self.literal(literal, node.span)?;
                Ok(self.constant(node.span, constant))
            }
            Kind::Identifier(name) => self.read(name, node.span),
            Kind::Call { name, arguments } => {
                let arguments = arguments
                    .iter()
                    .map(|arg| self.expr(arg))
                    .collect::<Result<Vec<_>>>()?;
                self.call(name, arguments, node.span)
            }
            Kind::Complex(real, imaginary) => {
                let real = self.expr(real)?;
                let imaginary = self.expr(imaginary)?;
                self.builtin_call("complex", vec![real, imaginary], node.span)
            }
            Kind::Unary(operator, value) => {
                if *operator == ast::UnaryOperator::Negate
                    && matches!(&value.kind,Kind::Literal(ast::Literal::Integer(text)) if text=="2147483648")
                {
                    return Ok(self.constant(node.span, Constant::Int(i32::MIN)));
                }
                let value = self.expr(value)?;
                let name = match operator {
                    ast::UnaryOperator::Negate => "t__neg",
                    ast::UnaryOperator::Not => "t__not",
                    ast::UnaryOperator::SquaredMagnitude => "cmag",
                };
                self.builtin_call(name, vec![value], node.span)
            }
            Kind::Binary(operator, left, right) => {
                if matches!(operator, Binary::And | Binary::Or) {
                    let left = self.condition(left)?;
                    let right = self.expr(right)?;
                    let right = self.cast(right, Type::Bool)?;
                    return Ok(self.expression(
                        node.span,
                        Type::Bool,
                        ExpressionKind::ShortCircuit {
                            operator: *operator,
                            left: Box::new(left),
                            right: Box::new(right),
                        },
                    ));
                }
                let left = self.expr(left)?;
                let right = self.expr(right)?;
                let name = match operator {
                    Binary::Add => "+",
                    Binary::Subtract => "-",
                    Binary::Multiply => "*",
                    Binary::Divide => "/",
                    Binary::Remainder => "%",
                    Binary::Power => "^",
                    Binary::Equal => "==",
                    Binary::NotEqual => "!=",
                    Binary::Less => "<",
                    Binary::LessEqual => "<=",
                    Binary::Greater => ">",
                    Binary::GreaterEqual => ">=",
                    Binary::And | Binary::Or => unreachable!(),
                };
                self.builtin_call(name, vec![left, right], node.span)
            }
            Kind::Assignment(left, right) => {
                let value = self.expr(right)?;
                let place = self.place(left, false)?;
                let value = self.cast(value, place.datatype)?;
                Ok(self.expression(
                    node.span,
                    place.datatype,
                    ExpressionKind::Assign {
                        place,
                        value: Box::new(value),
                    },
                ))
            }
            Kind::Index { .. } => {
                let place = self.place(node, true)?;
                Ok(self.expression(node.span, place.datatype, ExpressionKind::Read(place)))
            }
        }
    }
    fn place(&mut self, node: &ast::Expression, reading: bool) -> Result<Place> {
        match &node.kind {
            ast::ExpressionKind::Identifier(name) => {
                let symbol = self.variable(name, node.span, reading)?;
                if !self.definition.symbols[symbol.0].datatype.is_core() {
                    self.unsupported(node.span, "Assignment target type has no core lowering");
                }
                Ok(Place {
                    span: node.span,
                    datatype: self.definition.symbols[symbol.0].datatype,
                    kind: PlaceKind::Symbol(symbol),
                })
            }
            ast::ExpressionKind::Index { name, indices } => {
                let canonical = builtins::canonical_name(name);
                let symbol = self
                    .variables
                    .get(&canonical)
                    .copied()
                    .ok_or_else(|| self.error(node.span, format!("Unknown array {name}")))?;
                let array = &self.definition.symbols[symbol.0];
                let datatype = array
                    .datatype
                    .array_element()
                    .ok_or_else(|| self.error(node.span, format!("'{name}' is not an array")))?;
                if !(1..=2).contains(&indices.len())
                    || array.array_dimensions != Some(indices.len())
                {
                    return Err(
                        self.error(node.span, format!("Invalid index count for array {name}"))
                    );
                }
                let indices = indices
                    .iter()
                    .map(|index| {
                        let value = self.expr(index)?;
                        self.cast(value, Type::Int)
                    })
                    .collect::<Result<Vec<_>>>()?;
                self.unsupported(node.span, "Array access has no core lowering");
                Ok(Place {
                    span: node.span,
                    datatype,
                    kind: PlaceKind::Index {
                        array: symbol,
                        indices,
                    },
                })
            }
            ast::ExpressionKind::Call { name, arguments } if arguments.len() == 1 => {
                let component = match builtins::canonical_name(name).as_str() {
                    "real" => Component::Real,
                    "imag" => Component::Imaginary,
                    "hyper_j" => Component::J,
                    "hyper_k" => Component::K,
                    "hyper_ri" => Component::RealImaginary,
                    "hyper_jk" => Component::JK,
                    "red" => Component::Red,
                    "green" => Component::Green,
                    "blue" => Component::Blue,
                    "alpha" => Component::Alpha,
                    _ => {
                        return Err(
                            self.error(node.span, format!("'{name}' is not a writable component"))
                        )
                    }
                };
                let base = self.place(&arguments[0], reading)?;
                let valid = match component {
                    Component::Red | Component::Green | Component::Blue | Component::Alpha => {
                        base.datatype == Type::Color
                    }
                    Component::Real | Component::Imaginary => {
                        matches!(base.datatype, Type::Complex | Type::Hyper)
                    }
                    _ => base.datatype == Type::Hyper,
                };
                if !valid {
                    return Err(self.error(
                        node.span,
                        "A component assignment requires a complex or hyper variable",
                    ));
                }
                let datatype = if matches!(component, Component::RealImaginary | Component::JK) {
                    Type::Complex
                } else {
                    Type::Float
                };
                Ok(Place {
                    span: node.span,
                    datatype,
                    kind: PlaceKind::Component {
                        base: Box::new(base),
                        component,
                    },
                })
            }
            _ => Err(self.error(node.span, "Expression is not a writable assignment target")),
        }
    }
    fn literal(&self, literal: &ast::Literal, span: Span) -> Result<Constant> {
        match literal {
            ast::Literal::Bool(value) => Ok(Constant::Bool(*value)),
            ast::Literal::Integer(text) => text.parse::<i32>().map(Constant::Int).map_err(|_| {
                self.error(span, "Integer literal is outside the signed 32-bit range")
            }),
            ast::Literal::Float(text) => {
                let value = text
                    .parse::<f64>()
                    .map_err(|_| self.error(span, "Invalid float literal"))?;
                if !value.is_finite() {
                    return Err(
                        self.error(span, "Float literal is outside the finite float64 range")
                    );
                }
                Ok(Constant::Float(value))
            }
            ast::Literal::Strings(strings) => Ok(Constant::Strings(strings.clone())),
        }
    }
    fn const_expr(&mut self, node: &ast::Expression) -> Result<Constant> {
        match &node.kind {
            ast::ExpressionKind::Literal(literal) => self.literal(literal, node.span),
            ast::ExpressionKind::Identifier(name) if name.starts_with('#') => {
                let value = self.read(name, node.span)?;
                Ok(Constant::Unavailable(value.datatype))
            }
            ast::ExpressionKind::Identifier(_) => Err(self.error(
                node.span,
                "only built-in variables (starting with '#') can be used in default sections",
            )),
            ast::ExpressionKind::Unary(ast::UnaryOperator::Negate, value) => {
                if matches!(&value.kind,ast::ExpressionKind::Literal(ast::Literal::Integer(text)) if text=="2147483648")
                {
                    return Ok(Constant::Int(i32::MIN));
                }
                match self.const_expr(value)? {
                    Constant::Int(value) => {
                        value.checked_neg().map(Constant::Int).ok_or_else(|| {
                            self.error(
                                node.span,
                                "Integer negation is outside the signed 32-bit range",
                            )
                        })
                    }
                    Constant::Float(value) => Ok(Constant::Float(-value)),
                    _ => Err(self.error(
                        node.span,
                        "Only scalar numeric constants can be negated in defaults",
                    )),
                }
            }
            ast::ExpressionKind::Complex(real, imaginary) => {
                let real = self.const_expr(real)?;
                let imaginary = self.const_expr(imaginary)?;
                Ok(Constant::Complex([
                    self.scalar_constant(&real, node.span)?,
                    self.scalar_constant(&imaginary, node.span)?,
                ]))
            }
            ast::ExpressionKind::Call { name, arguments }
                if matches!(
                    name.to_ascii_lowercase().as_str(),
                    "hyper" | "rgb" | "rgba" | "complex"
                ) =>
            {
                let values = arguments
                    .iter()
                    .map(|argument| {
                        let value = self.const_expr(argument)?;
                        self.scalar_constant(&value, argument.span)
                    })
                    .collect::<Result<Vec<_>>>()?;
                match (name.to_ascii_lowercase().as_str(), values.as_slice()) {
                    ("complex", [a, b]) => Ok(Constant::Complex([*a, *b])),
                    ("hyper", [a, b, c, d]) => Ok(Constant::Hyper([*a, *b, *c, *d])),
                    ("rgb", [a, b, c]) => Ok(Constant::Rgb([*a, *b, *c])),
                    ("rgba", [a, b, c, d]) => Ok(Constant::ColorComponents([*a, *b, *c, *d])),
                    _ => Err(self.error(node.span, "Invalid constant constructor arguments")),
                }
            }
            _ => Err(self.error(node.span, "only constants can be used in default sections")),
        }
    }
    fn scalar_constant(&self, value: &Constant, span: Span) -> Result<f64> {
        match value {
            Constant::Bool(value) => Ok(if *value { 1.0 } else { 0.0 }),
            Constant::Int(value) => Ok(f64::from(*value)),
            Constant::Float(value) => Ok(*value),
            _ => Err(self.error(span, "Expected a scalar constant")),
        }
    }
    fn const_cast(&self, value: Constant, target: Type, span: Span) -> Result<Constant> {
        if matches!(value, Constant::Unavailable(_)) {
            return Ok(Constant::Unavailable(target));
        }
        if value.datatype() == target {
            return Ok(value);
        }
        if !value.datatype().can_cast_to(target) {
            return Err(self.error(
                span,
                format!(
                    "Cannot convert {} to {}",
                    value.datatype().name(),
                    target.name()
                ),
            ));
        }
        if target == Type::Bool {
            return Ok(Constant::Bool(match &value {
                Constant::Complex(parts) => parts.iter().any(|p| *p != 0.0),
                Constant::Hyper(parts) => parts.iter().any(|p| *p != 0.0),
                _ => self.scalar_constant(&value, span)? != 0.0,
            }));
        }
        if target == Type::Hyper {
            return Ok(match value {
                Constant::Complex([a, b]) => Constant::Hyper([a, b, 0.0, 0.0]),
                _ => Constant::Hyper([self.scalar_constant(&value, span)?, 0.0, 0.0, 0.0]),
            });
        }
        let scalar = self.scalar_constant(&value, span)?;
        match target {
            Type::Int => Ok(Constant::Int(if scalar == 0.0 { 0 } else { 1 })),
            Type::Float => Ok(Constant::Float(scalar)),
            Type::Complex => Ok(Constant::Complex([scalar, 0.0])),
            _ => Err(self.error(span, "Unsupported constant conversion")),
        }
    }
    fn parameter(
        &mut self,
        name: &str,
        datatype: Option<ast::Datatype>,
        settings: &[ast::Setting],
        span: Span,
    ) -> Result<()> {
        let name = parameter_name(name);
        if !self.declared.insert(name.clone()) {
            return Err(self.error(
                span,
                format!("Parameter or function {name} has already been declared"),
            ));
        }
        if self.functions.contains_key(&name) {
            return Err(self.error(span, format!("{name} is already a function")));
        }
        if builtins::overloads(&name).next().is_some() {
            return Err(self.error(span, format!("{name} is already a function")));
        }
        let mut enumeration = vec![];
        for setting in settings {
            if let ast::SettingKind::Value { name, value } = &setting.kind {
                if !name.eq_ignore_ascii_case("enum") {
                    continue;
                }
                let Constant::Strings(choices) = self.const_expr(value)? else {
                    return Err(self.error(setting.span, "Enum choices must be strings"));
                };
                enumeration = choices;
                for (index, choice) in enumeration.iter().enumerate() {
                    let index = i32::try_from(index)
                        .map_err(|_| self.error(setting.span, "Too many enum choices"))?;
                    self.enumerations
                        .entry(choice.to_lowercase())
                        .or_insert(index);
                }
            }
        }
        let default_node = settings
            .iter()
            .filter_map(|setting| match &setting.kind {
                ast::SettingKind::Value { name, value } if name.eq_ignore_ascii_case("default") => {
                    Some(value)
                }
                _ => None,
            })
            .next_back();
        let initializer = default_node.map(|value| self.expr(value)).transpose()?;
        let mut default = default_node
            .map(|value| self.const_expr(value))
            .transpose()?;
        let datatype = if !enumeration.is_empty() {
            Type::Int
        } else {
            datatype
                .map(Type::from)
                .or_else(|| {
                    default.as_ref().and_then(|value| {
                        if matches!(value, Constant::Unavailable(_)) {
                            None
                        } else {
                            Some(value.datatype())
                        }
                    })
                })
                .unwrap_or(Type::Complex)
        };
        if let Some(Constant::Strings(strings)) = &default {
            if !enumeration.is_empty() {
                let label = strings
                    .first()
                    .ok_or_else(|| self.error(span, "Empty enumeration default"))?;
                let index = enumeration
                    .iter()
                    .position(|choice| choice.to_lowercase() == label.to_lowercase())
                    .ok_or_else(|| self.error(span, format!("Unknown enumeration {label}")))?;
                default = Some(Constant::Int(
                    i32::try_from(index).map_err(|_| self.error(span, "Too many enum choices"))?,
                ));
            }
        }
        let default =
            self.const_cast(default.unwrap_or_else(|| datatype.zero()), datatype, span)?;
        let initializer = initializer
            .map(|value| self.cast(value, datatype))
            .transpose()?;
        let id = if let Some(symbol) = self.variables.get(&name) {
            match self.definition.symbols[symbol.0].storage {
                Storage::Parameter(id) => id,
                _ => return Err(self.error(span, format!("{name} is already a variable"))),
            }
        } else {
            self.add_parameter(name, datatype, default.clone(), span)
        };
        let symbol = self.definition.parameters[id.0].symbol;
        self.definition.symbols[symbol.0].datatype = datatype;
        self.definition.symbols[symbol.0].initial = default.clone();
        {
            let parameter = &mut self.definition.parameters[id.0];
            parameter.datatype = datatype;
            parameter.default = default;
            parameter.initializer = initializer;
            parameter.enumeration = enumeration;
        }
        for setting in settings {
            match &setting.kind {
                ast::SettingKind::Value { name, value } => {
                    match name.to_ascii_lowercase().as_str() {
                        "default" | "enum" => {}
                        "caption" | "hint" | "min" | "max" => {
                            let constant = self.const_expr(value)?;
                            let parameter = &mut self.definition.parameters[id.0];
                            match name.to_ascii_lowercase().as_str() {
                                "caption" => parameter.caption = Some(constant),
                                "hint" => parameter.hint = Some(constant),
                                "min" => parameter.min = Some(constant),
                                "max" => parameter.max = Some(constant),
                                _ => unreachable!(),
                            }
                        }
                        _ => self.warning(
                            setting.span,
                            format!("Unrecognized parameter setting '{name}' ignored"),
                        ),
                    }
                }
                ast::SettingKind::Type { name, .. } => self.warning(
                    setting.span,
                    format!("Unrecognized parameter setting '{name}' ignored"),
                ),
                _ => return Err(self.error(setting.span, "Invalid statement in parameter block")),
            }
        }
        Ok(())
    }
    fn function(
        &mut self,
        name: &str,
        datatype: ast::Datatype,
        settings: &[ast::Setting],
        span: Span,
    ) -> Result<()> {
        let name = parameter_name(name);
        if !self.declared.insert(name.clone())
            || self.variables.contains_key(&name)
            || builtins::variable(&name).is_some()
        {
            return Err(self.error(
                span,
                format!("Parameter or function {name} has already been declared"),
            ));
        }
        let result = Type::from(datatype);
        let signature = Signature {
            arguments: if result == Type::Hyper {
                vec![Type::Hyper]
            } else if result == Type::Color {
                vec![Type::Color, Type::Color]
            } else {
                vec![Type::Complex]
            },
            result,
        };
        let default = if result == Type::Color {
            "mergenormal"
        } else {
            "ident"
        };
        let id = if let Some(id) = self.find_function(&name, span) {
            id
        } else {
            self.add_function(name, signature, default.into(), span)
        };
        for setting in settings {
            match &setting.kind {
                ast::SettingKind::Type { name, datatype }
                    if name.eq_ignore_ascii_case("argtype") =>
                {
                    self.definition.functions[id.0].signature.arguments = vec![(*datatype).into()];
                }
                ast::SettingKind::Value { name, value } if name.eq_ignore_ascii_case("default") => {
                    let selected = match &value.kind {
                        ast::ExpressionKind::Identifier(name)
                        | ast::ExpressionKind::Call { name, .. } => name.clone(),
                        ast::ExpressionKind::Literal(ast::Literal::Strings(values))
                            if values.len() == 1 =>
                        {
                            values[0].clone()
                        }
                        _ => {
                            return Err(self.error(
                                value.span,
                                "A default function must name a standard-library function",
                            ))
                        }
                    };
                    let overloads: Vec<_> = builtins::overloads(&selected).collect();
                    let current = &self.definition.functions[id.0].signature;
                    let compatible = overloads.iter().any(|builtin| {
                        builtin.signature.result == current.result
                            && builtin.signature.arguments.len() == current.arguments.len()
                            && current
                                .arguments
                                .iter()
                                .zip(&builtin.signature.arguments)
                                .all(|(a, b)| a.can_cast_to(*b))
                    });
                    let first = overloads.first().ok_or_else(|| {
                        self.error(value.span, format!("Unknown default function '{selected}'"))
                    })?;
                    if !compatible {
                        self.definition.functions[id.0].signature = first.signature.clone();
                    }
                    self.definition.functions[id.0].default = selected;
                }
                ast::SettingKind::Value { name, .. }
                    if matches!(
                        name.to_ascii_lowercase().as_str(),
                        "visible" | "calculation"
                    ) => {}
                ast::SettingKind::Value { name, value } => {
                    let value = self.const_expr(value)?;
                    self.definition.functions[id.0]
                        .metadata
                        .insert(name.to_ascii_lowercase(), value);
                }
                _ => return Err(self.error(setting.span, "Invalid statement in function block")),
            }
        }
        self.definition.functions[id.0].choices =
            builtins::choices(&self.definition.functions[id.0].signature);
        Ok(())
    }
    fn settings(&mut self, settings: &[ast::Setting]) -> Result<()> {
        for setting in settings {
            match &setting.kind {
                ast::SettingKind::Parameter {
                    name,
                    datatype,
                    settings,
                } => self.parameter(name, *datatype, settings, setting.span)?,
                ast::SettingKind::Function {
                    name,
                    datatype,
                    settings,
                } => self.function(name, *datatype, settings, setting.span)?,
                ast::SettingKind::Heading(settings) => {
                    let index = self.definition.metadata.headings.len();
                    self.definition.metadata.headings.push(settings.clone());
                    self.definition
                        .metadata
                        .gui_order
                        .push(GuiItem::Heading(index));
                }
                ast::SettingKind::Value { name, value } => {
                    if name.eq_ignore_ascii_case("method") {
                        continue;
                    }
                    let constant = self.const_expr(value)?;
                    self.definition
                        .metadata
                        .defaults
                        .insert(name.to_ascii_lowercase(), constant);
                }
                ast::SettingKind::Type { name, .. } => self.warning(
                    setting.span,
                    format!("Unrecognized default setting '{name}' ignored"),
                ),
                ast::SettingKind::Invalid => {
                    return Err(self.error(setting.span, "Invalid default setting"))
                }
            }
        }
        Ok(())
    }
    fn declare(&mut self, name: &str, datatype: Type, span: Span) -> Result<SymbolId> {
        let canonical = builtins::canonical_name(name);
        if let Some(id) = self.variables.get(&canonical) {
            if self.definition.symbols[id.0].datatype != datatype {
                return Err(self.error(
                    span,
                    format!(
                        "'{name}' is already declared as {}",
                        self.definition.symbols[id.0].datatype.name()
                    ),
                ));
            }
            return Ok(*id);
        }
        if let Some(raw) = builtins::variable(&canonical) {
            if raw.datatype != datatype {
                return Err(self.error(
                    span,
                    format!("'{name}' is already declared as {}", raw.datatype.name()),
                ));
            }
        }
        if self.functions.contains_key(&canonical)
            || builtins::overloads(&canonical).next().is_some()
        {
            return Err(self.error(span, format!("'{name}' is a predefined function")));
        }
        if canonical.starts_with("t__")
            || (canonical.starts_with('#') && builtins::variable(&canonical).is_none())
        {
            return Err(self.error(span, format!("Invalid variable name '{name}'")));
        }
        if canonical.starts_with('@') {
            let id = self.add_parameter(canonical, datatype, datatype.zero(), span);
            Ok(self.definition.parameters[id.0].symbol)
        } else {
            let storage = if builtins::variable(&canonical).is_some() {
                Storage::Context
            } else {
                Storage::Local
            };
            Ok(self.add_symbol(canonical, datatype, datatype.zero(), storage, span))
        }
    }
    fn statement(&mut self, node: &ast::Statement) -> Result<Statement> {
        let kind = match &node.kind {
            ast::StatementKind::Expression(expression) => {
                StatementKind::Expression(self.expr(expression)?)
            }
            ast::StatementKind::Declaration {
                datatype,
                name,
                initializer,
            } => {
                let datatype = Type::from(*datatype);
                let value = if let Some(initializer) = initializer {
                    let statement = self.statement(initializer)?;
                    let StatementKind::Expression(value) = statement.kind else {
                        return Err(self
                            .error(initializer.span, "A variable initializer must have a value"));
                    };
                    self.cast(value, datatype)?
                } else {
                    self.constant(node.span, datatype.zero())
                };
                let symbol = self.declare(name, datatype, node.span)?;
                let place = Place {
                    span: node.span,
                    datatype,
                    kind: PlaceKind::Symbol(symbol),
                };
                StatementKind::Expression(self.expression(
                    node.span,
                    datatype,
                    ExpressionKind::Assign {
                        place,
                        value: Box::new(value),
                    },
                ))
            }
            ast::StatementKind::ArrayDeclaration {
                datatype,
                name,
                dimensions,
            } => {
                let datatype = match datatype {
                    ast::Datatype::Int => Type::IntArray,
                    ast::Datatype::Float => Type::FloatArray,
                    ast::Datatype::Complex => Type::ComplexArray,
                    _ => return Err(self.error(node.span, "Unsupported array element type")),
                };
                if !(1..=2).contains(&dimensions.len()) {
                    return Err(self.error(
                        node.span,
                        "Only one- and two-dimensional arrays are supported",
                    ));
                }
                let dimensions = dimensions
                    .iter()
                    .map(|dimension| {
                        let value = self.expr(dimension)?;
                        self.cast(value, Type::Int)
                    })
                    .collect::<Result<Vec<_>>>()?;
                let symbol = self.declare(name, datatype, node.span)?;
                self.definition.symbols[symbol.0].array_dimensions = Some(dimensions.len());
                self.unsupported(node.span, "Array allocation has no core lowering");
                let arena = if let Some(id) = self.variables.get("::arena") {
                    *id
                } else {
                    self.add_symbol(
                        "::arena".into(),
                        Type::VoidArray,
                        Type::VoidArray.zero(),
                        Storage::Context,
                        node.span,
                    )
                };
                let arena = self.expression(
                    node.span,
                    Type::VoidArray,
                    ExpressionKind::Read(Place {
                        span: node.span,
                        datatype: Type::VoidArray,
                        kind: PlaceKind::Symbol(arena),
                    }),
                );
                let size = match datatype {
                    Type::IntArray => 4,
                    Type::FloatArray => 8,
                    Type::ComplexArray => 16,
                    _ => unreachable!(),
                };
                let mut arguments = vec![arena, self.constant(node.span, Constant::Int(size))];
                arguments.extend(dimensions);
                let allocation = self.builtin_call("_alloc", arguments, node.span)?;
                let initializer = self.cast(allocation, datatype)?;
                StatementKind::Allocate {
                    symbol,
                    initializer,
                }
            }
            ast::StatementKind::If {
                condition,
                then_body,
                else_body,
            } => {
                let condition = self.condition(condition)?;
                let then_body = self.statements(then_body)?;
                let else_body = self.statements(else_body.as_deref().unwrap_or_default())?;
                StatementKind::If {
                    condition,
                    then_body,
                    else_body,
                }
            }
            ast::StatementKind::While { condition, body } => {
                let condition = self.condition(condition)?;
                StatementKind::While {
                    condition,
                    body: self.statements(body)?,
                }
            }
            ast::StatementKind::Repeat { condition, body } => {
                let body = self.statements(body)?;
                let value = self.expr(condition)?;
                let condition = self.cast(value, Type::Bool)?;
                self.unsupported(node.span, "repeat/until execution is not supported");
                StatementKind::Repeat { condition, body }
            }
            ast::StatementKind::Invalid => return Err(self.error(node.span, "Invalid statement")),
        };
        Ok(Statement {
            span: node.span,
            kind,
        })
    }
    fn statements(&mut self, nodes: &[ast::Statement]) -> Result<Vec<Statement>> {
        nodes.iter().map(|node| self.statement(node)).collect()
    }
    fn condition(&mut self, node: &ast::Expression) -> Result<Expression> {
        let value = self.expr(node)?;
        if matches!(
            &node.kind,
            ast::ExpressionKind::Binary(
                Binary::Equal
                    | Binary::NotEqual
                    | Binary::Less
                    | Binary::LessEqual
                    | Binary::Greater
                    | Binary::GreaterEqual,
                _,
                _
            )
        ) {
            return Ok(value);
        }
        let zero = self.constant(node.span, Constant::Bool(false));
        self.builtin_call("!=", vec![value, zero], node.span)
    }
    fn index_calculation(&mut self, index: Expression, span: Span) -> Result<Expression> {
        let transfer = self
            .find_function("@_transfer", span)
            .expect("standard transfer signature");
        let transferred = self.function_call(transfer, vec![index], span)?;
        let density = self.read("@_density", span)?;
        let product = self.builtin_call("*", vec![density, transferred], span)?;
        let offset = self.read("@_offset", span)?;
        self.builtin_call("+", vec![product, offset], span)
    }
    fn normalize(&mut self, formula: &ast::Formula) -> Vec<ast::Section> {
        let mut sections = vec![];
        for section in &formula.sections {
            if sections
                .iter()
                .any(|previous: &ast::Section| previous.name == section.name)
            {
                self.warning(
                    section.span,
                    format!(
                        "Duplicate {} section ignored; using the first section",
                        section.name.name()
                    ),
                );
            } else {
                sections.push(section.clone());
            }
        }
        let implicit = sections
            .iter()
            .position(|section| section.name == Name::Nameless);
        if let Some(index) = implicit {
            let nonempty = matches!(&sections[index].body,ast::SectionBody::Statements(nodes) if !nodes.is_empty());
            if nonempty || self.definition.kind == FormulaKind::Coloring {
                let target = if self.definition.kind == FormulaKind::Coloring {
                    Name::Final
                } else {
                    Name::Init
                };
                if sections.iter().any(|section| section.name == target) {
                    self.duplicate_implicit(target, sections[index].span);
                } else if matches!(
                    self.definition.kind,
                    FormulaKind::Orbit | FormulaKind::Coloring
                ) {
                    sections[index].name = target;
                }
            }
        }
        if self.definition.kind == FormulaKind::Orbit {
            if let Some(index) = sections
                .iter()
                .position(|section| section.name == Name::Unnamed)
            {
                let section = sections[index].clone();
                if let ast::SectionBody::Statements(mut statements) = section.body {
                    if !statements.is_empty() {
                        let bailout = if statements.len() > 1 {
                            vec![statements.pop().expect("nonempty statements")]
                        } else {
                            self.warning(section.span, "No bailout condition specified");
                            vec![]
                        };
                        for (name, nodes) in [(Name::Loop, statements), (Name::Bailout, bailout)] {
                            if sections.iter().any(|s| s.name == name) {
                                self.duplicate_implicit(name, section.span);
                            } else {
                                sections.push(ast::Section {
                                    name,
                                    span: section.span,
                                    body: ast::SectionBody::Statements(nodes),
                                });
                            }
                        }
                    }
                }
            }
        }
        sections
    }
    fn duplicate_implicit(&mut self, name: Name, span: Span) {
        self.warning(span,format!("Formula contains a fractint-style implicit {} section and an explicit UltraFractal {} section. Using explicit section.",name.name(),name.name()));
    }
    fn run(&mut self, formula: &ast::Formula) -> Result<()> {
        if self.definition.kind == FormulaKind::Orbit {
            self.add_parameter(
                "@_gradient".into(),
                Type::Gradient,
                Constant::Gradient,
                formula.span,
            );
            self.add_symbol(
                "__bailout".into(),
                Type::Bool,
                Constant::Bool(false),
                Storage::Local,
                formula.span,
            );
        } else if self.definition.kind == FormulaKind::Coloring {
            let offset = self.add_parameter(
                "@_offset".into(),
                Type::Float,
                Constant::Float(0.0),
                formula.span,
            );
            let density = self.add_parameter(
                "@_density".into(),
                Type::Float,
                Constant::Float(1.0),
                formula.span,
            );
            let p = &mut self.definition.parameters[offset.0];
            p.caption = Some(Constant::Strings(vec!["Color Offset".into()]));
            p.min = Some(Constant::Float(0.0));
            p.max = Some(Constant::Float(1.0));
            self.definition.parameters[density.0].caption =
                Some(Constant::Strings(vec!["Color Density".into()]));
        }
        let sections = self.normalize(formula);
        let settings_names = if self.definition.kind == FormulaKind::Gradient {
            vec![Name::Gradient, Name::Opacity]
        } else {
            vec![Name::Default]
        };
        for name in settings_names {
            if let Some(section) = sections.iter().find(|section| section.name == name) {
                if let ast::SectionBody::Settings(settings) | ast::SectionBody::Metadata(settings) =
                    &section.body
                {
                    self.settings(settings)?;
                }
            }
        }
        self.executable = true;
        let order = match self.definition.kind {
            FormulaKind::Orbit => vec![
                Name::Global,
                Name::Init,
                Name::Loop,
                Name::Bailout,
                Name::Final,
            ],
            FormulaKind::Coloring => vec![Name::Global, Name::Init, Name::Loop, Name::Final],
            FormulaKind::Transform => vec![Name::Global, Name::Transform],
            FormulaKind::Gradient => vec![],
        };
        for name in order {
            if let Some(section) = sections.iter().find(|section| section.name == name) {
                if let ast::SectionBody::Statements(nodes) = &section.body {
                    let mut statements = self.statements(nodes)?;
                    if name == Name::Global && !statements.is_empty() {
                        self.unsupported(section.span,"Global execution is deferred; the legacy C template does not execute this section");
                    }
                    if name == Name::Bailout {
                        match statements.last_mut() {
                            None => self.warning(
                                section.span,
                                "No bailout expression found. Calculation will never bail out.",
                            ),
                            Some(last) => {
                                let StatementKind::Expression(value) = &last.kind else {
                                    return Err(self.error(last.span,"The last bailout statement must have a value convertible to bool"));
                                };
                                last.kind = StatementKind::Expression(
                                    self.cast(value.clone(), Type::Bool)?,
                                );
                            }
                        }
                    }
                    if name == Name::Final && self.definition.kind == FormulaKind::Coloring {
                        let index = self.read("#index", section.span)?;
                        let value = self.index_calculation(index, section.span)?;
                        let symbol = self.variable("#index", section.span, false)?;
                        let place = Place {
                            span: section.span,
                            datatype: Type::Float,
                            kind: PlaceKind::Symbol(symbol),
                        };
                        let expression = self.expression(
                            section.span,
                            Type::Float,
                            ExpressionKind::Assign {
                                place,
                                value: Box::new(value),
                            },
                        );
                        statements.push(Statement {
                            span: section.span,
                            kind: StatementKind::Expression(expression),
                        });
                    }
                    self.definition.sections.push(Section { name, statements });
                }
            }
        }
        self.definition.metadata.source_sections = formula
            .sections
            .iter()
            .filter(|section| {
                !matches!(section.body, ast::SectionBody::Statements(_))
                    || !self
                        .definition
                        .sections
                        .iter()
                        .any(|typed| typed.name == section.name)
                        && !matches!(section.name, Name::Nameless | Name::Unnamed)
            })
            .cloned()
            .collect();
        Ok(())
    }
}
