//! Validates parameter values and function choices against analyzed formula definitions.

use std::fmt;

use super::{
    builtins,
    source::Location,
    typed::{BuiltinId, Constant, Definition, FunctionParameterId, ParameterId, Signature, Type},
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BindingError {
    pub location: Option<Location>,
    pub message: String,
}

impl fmt::Display for BindingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}
impl std::error::Error for BindingError {}

/// Values and choices are separate from the immutable analyzed definition.
#[derive(Debug)]
pub struct Bindings<'a> {
    definition: &'a Definition,
    values: Vec<Constant>,
    functions: Vec<FunctionBinding>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FunctionBinding {
    pub builtin: BuiltinId,
    /// Explicit promotions needed by a compatible source-default implementation.
    pub argument_casts: Vec<Option<Type>>,
}

fn compatible(signature: &Signature, name: &str) -> Option<FunctionBinding> {
    builtins::overloads(name)
        .find(|builtin| {
            !builtin.is_parameter
                && builtin.signature.result == signature.result
                && builtin.signature.arguments.len() == signature.arguments.len()
                && signature
                    .arguments
                    .iter()
                    .zip(&builtin.signature.arguments)
                    .all(|(a, b)| a.can_cast_to(*b))
        })
        .map(|builtin| FunctionBinding {
            builtin: builtin.id,
            argument_casts: signature
                .arguments
                .iter()
                .zip(&builtin.signature.arguments)
                .map(|(source, target)| {
                    if source == target {
                        None
                    } else {
                        Some(*target)
                    }
                })
                .collect(),
        })
}

impl Definition {
    pub fn default_bindings(&self) -> Result<Bindings<'_>, BindingError> {
        self.bindings_with(&[], &[])
    }
    pub fn bindings_with(
        &self,
        values: &[(ParameterId, Constant)],
        choices: &[(FunctionParameterId, &str)],
    ) -> Result<Bindings<'_>, BindingError> {
        let functions = self
            .function_parameters()
            .iter()
            .map(|parameter| {
                if let Some((_, name)) = choices.iter().find(|(id, _)| *id == parameter.id) {
                    let name = builtins::canonical_name(name);
                    if !parameter.choices.contains(&name) {
                        return Err(BindingError {
                            location: Some(parameter.location),
                            message: format!(
                                "Function '{name}' does not match the signature of {}",
                                parameter.name
                            ),
                        });
                    }
                    return compatible(&parameter.signature, &name).ok_or_else(|| BindingError {
                        location: Some(parameter.location),
                        message: format!("No matching implementation for '{name}'"),
                    });
                }
                compatible(&parameter.signature, &parameter.default).ok_or_else(|| BindingError {
                    location: Some(parameter.location),
                    message: format!(
                        "Default function '{}' does not implement the signature of {}",
                        parameter.default, parameter.name
                    ),
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut bindings = Bindings {
            definition: self,
            values: self
                .parameters()
                .iter()
                .map(|p| p.default.clone())
                .collect(),
            functions,
        };
        for (id, name) in choices {
            bindings.set_function(*id, name)?;
        }
        for (id, value) in values {
            bindings.set_value(*id, value.clone())?;
        }
        for parameter in self.parameters() {
            if matches!(bindings.values[parameter.id.0], Constant::Unavailable(_)) {
                return Err(BindingError {
                    location: Some(parameter.location),
                    message: format!(
                        "{} has a context-dependent default; supply its value explicitly",
                        parameter.name
                    ),
                });
            }
        }
        Ok(bindings)
    }
}

impl Bindings<'_> {
    pub fn check_core_support(&self) -> Result<(), BindingError> {
        if let Some(diagnostic) = self.definition.unsupported_features().first() {
            return Err(BindingError {
                location: Some(diagnostic.location),
                message: diagnostic.message.clone(),
            });
        }
        for parameter in self
            .definition
            .function_parameters()
            .iter()
            .filter(|parameter| self.definition.used_functions.contains(&parameter.id))
        {
            let builtin = builtins::get(self.functions[parameter.id.0].builtin)
                .expect("validated builtin binding");
            if builtin.lowering == builtins::Lowering::Unsupported {
                return Err(BindingError {
                    location: Some(parameter.location),
                    message: format!(
                        "Selected function '{}' for {} has no core lowering",
                        builtin.name, parameter.name
                    ),
                });
            }
        }
        Ok(())
    }
    pub fn definition(&self) -> &Definition {
        self.definition
    }
    pub fn values(&self) -> &[Constant] {
        &self.values
    }
    pub fn functions(&self) -> &[FunctionBinding] {
        &self.functions
    }

    pub fn set_function(
        &mut self,
        id: FunctionParameterId,
        name: &str,
    ) -> Result<(), BindingError> {
        let parameter = self
            .definition
            .function_parameters()
            .get(id.0)
            .ok_or_else(|| BindingError {
                location: None,
                message: format!("Unknown function parameter ID {}", id.0),
            })?;
        let name = builtins::canonical_name(name);
        if !parameter.choices.contains(&name) {
            return Err(BindingError {
                location: Some(parameter.location),
                message: format!(
                    "Function '{name}' does not match the signature of {}",
                    parameter.name
                ),
            });
        }
        let builtin = builtins::overloads(&name)
            .find(|builtin| builtin.signature == parameter.signature)
            .ok_or_else(|| BindingError {
                location: Some(parameter.location),
                message: format!("Function '{name}' has no matching builtin implementation"),
            })?;
        self.functions[id.0] = FunctionBinding {
            builtin: builtin.id,
            argument_casts: vec![None; parameter.signature.arguments.len()],
        };
        Ok(())
    }

    pub fn set_value(&mut self, id: ParameterId, value: Constant) -> Result<(), BindingError> {
        let parameter = self
            .definition
            .parameters()
            .get(id.0)
            .ok_or_else(|| BindingError {
                location: None,
                message: format!("Unknown parameter ID {}", id.0),
            })?;
        let error = |message| BindingError {
            location: Some(parameter.location),
            message,
        };
        if matches!(value, Constant::Unavailable(_)) {
            return Err(error(format!(
                "{} requires an explicit value",
                parameter.name
            )));
        }
        if value.datatype() != parameter.datatype {
            return Err(error(format!(
                "{} expects {}, not {}",
                parameter.name,
                parameter.datatype.name(),
                value.datatype().name()
            )));
        }
        let finite = match &value {
            Constant::Float(v) => v.is_finite(),
            Constant::Complex(v) => v.iter().all(|v| v.is_finite()),
            Constant::Hyper(v) | Constant::ColorComponents(v) => v.iter().all(|v| v.is_finite()),
            Constant::Rgb(v) => v.iter().all(|v| v.is_finite()),
            _ => true,
        };
        if !finite {
            return Err(error(format!(
                "{} requires finite numeric values",
                parameter.name
            )));
        }
        if !parameter.enumeration.is_empty() {
            let Constant::Int(index) = value else {
                unreachable!("enumerations have int type")
            };
            if usize::try_from(index).map_or(true, |index| index >= parameter.enumeration.len()) {
                return Err(error(format!(
                    "{} has no enumeration choice {index}",
                    parameter.name
                )));
            }
        }
        fn scalar(value: &Constant) -> Option<f64> {
            match value {
                Constant::Bool(v) => Some(if *v { 1.0 } else { 0.0 }),
                Constant::Int(v) => Some(f64::from(*v)),
                Constant::Float(v) => Some(*v),
                _ => None,
            }
        }
        if let Some(numeric) = scalar(&value) {
            let min = parameter.min.as_ref().and_then(scalar);
            let max = parameter.max.as_ref().and_then(scalar);
            if min.is_some_and(|min| numeric < min) || max.is_some_and(|max| numeric > max) {
                return Err(error(format!(
                    "{} is outside its declared bounds",
                    parameter.name
                )));
            }
        }
        self.values[id.0] = value;
        Ok(())
    }
}
