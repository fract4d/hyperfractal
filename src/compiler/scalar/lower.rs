//! Lowers typed formula code into cancellable scalar Cranelift kernels.

use std::collections::HashMap;

use cranelift::{
    codegen::{
        ir::{FuncRef, MemFlagsData, StackSlot, UserFuncName},
        verify_function,
    },
    prelude::*,
};
use cranelift_jit::JITModule;
use cranelift_module::{FuncId, Linkage, Module};

use super::{math, Context, Error, ParameterLayout, RawResult, Status, FATE_INSIDE};
use crate::compiler::{
    bindings::{Bindings, FunctionBinding},
    builtins::{self, Elementary, Lowering, Math},
    syntax::{BinaryOperator, SectionName},
    typed::{
        self, Constant, Definition, Expression, ExpressionKind, Place, PlaceKind, Statement,
        StatementKind, Storage, Type as DataType,
    },
};

#[derive(Clone)]
struct Number {
    datatype: DataType,
    parts: Vec<Value>,
}
#[derive(Clone)]
struct Variables {
    datatype: DataType,
    parts: Vec<Variable>,
}
fn native_type(datatype: DataType) -> Result<Type, Error> {
    match datatype {
        DataType::Bool | DataType::Int => Ok(types::I32),
        DataType::Float | DataType::Complex => Ok(types::F64),
        _ => Err(Error::new(format!(
            "No scalar representation for {}",
            datatype.name()
        ))),
    }
}

pub(super) fn define(
    module: &mut JITModule,
    bindings: &Bindings<'_>,
    layout: &ParameterLayout,
) -> Result<(FuncId, String), Error> {
    let mut context = module.make_context();
    context.func.signature = module.make_signature();
    let pointer = module.target_config().pointer_type();
    context
        .func
        .signature
        .params
        .extend([AbiParam::new(pointer); 4]);
    let id = module.declare_function("formula", Linkage::Local, &context.func.signature)?;
    context.func.name = UserFuncName::user(0, id.as_u32());
    let mut builder_context = FunctionBuilderContext::new();
    let configuration = module.target_config();
    {
        let mut builder = FunctionBuilder::new(&mut context.func, &mut builder_context);
        let entry = builder.create_block();
        let cancelled = builder.create_block();
        let arithmetic_error = builder.create_block();
        let done = builder.create_block();
        builder.append_block_params_for_function_params(entry);
        builder.switch_to_block(entry);
        let pointers = builder.block_params(entry).to_vec();
        let scratch =
            builder.create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, 16, 3));
        let status = builder.declare_var(types::I32);
        let steps = builder.declare_var(types::I64);
        let zero = builder.ins().iconst(types::I64, 0);
        builder.def_var(steps, zero);
        let initial_status = builder.ins().iconst(types::I32, Status::Escaped as i64);
        builder.def_var(status, initial_status);
        let mut lower = Lower {
            builder,
            module,
            definition: bindings.definition(),
            functions: bindings.functions(),
            layout,
            input: pointers[0],
            parameters: pointers[1],
            flag: pointers[2],
            output: pointers[3],
            cancelled,
            arithmetic_error,
            done,
            status,
            steps,
            scratch,
            symbols: vec![],
            engine: HashMap::new(),
            helpers: HashMap::new(),
        };
        lower.initialize()?;
        lower.program()?;
        lower.builder.switch_to_block(cancelled);
        lower.set_status(Status::Cancelled);
        lower.builder.ins().jump(done, &[]);
        lower.builder.switch_to_block(arithmetic_error);
        lower.set_status(Status::ArithmeticError);
        lower.builder.ins().jump(done, &[]);
        lower.builder.switch_to_block(done);
        lower.result()?;
        lower.builder.ins().return_(&[]);
        lower.builder.seal_all_blocks();
        lower.builder.finalize(configuration);
    }
    verify_function(&context.func, module.isa())
        .map_err(|error| Error::new(format!("Cranelift verification failed: {error}")))?;
    let ir = context.func.display().to_string();
    module.define_function(id, &mut context)?;
    Ok((id, ir))
}

struct Lower<'a, 'b> {
    builder: FunctionBuilder<'a>,
    module: &'b mut JITModule,
    definition: &'b Definition,
    functions: &'b [FunctionBinding],
    layout: &'b ParameterLayout,
    input: Value,
    parameters: Value,
    flag: Value,
    output: Value,
    cancelled: Block,
    arithmetic_error: Block,
    done: Block,
    status: Variable,
    steps: Variable,
    scratch: StackSlot,
    symbols: Vec<Option<Variables>>,
    engine: HashMap<&'static str, Variables>,
    helpers: HashMap<&'static str, FuncRef>,
}
impl Lower<'_, '_> {
    fn number(datatype: DataType, parts: Vec<Value>) -> Number {
        Number { datatype, parts }
    }
    fn scalar(datatype: DataType, value: Value) -> Number {
        Self::number(datatype, vec![value])
    }
    fn zero(&mut self, datatype: DataType) -> Result<Number, Error> {
        self.constant(&datatype.zero())
    }
    fn constant(&mut self, value: &Constant) -> Result<Number, Error> {
        let parts = match value {
            Constant::Bool(value) => vec![self.builder.ins().iconst(types::I32, i64::from(*value))],
            Constant::Int(value) => vec![self.builder.ins().iconst(types::I32, i64::from(*value))],
            Constant::Float(value) => vec![self.builder.ins().f64const(*value)],
            Constant::Complex(values) => values
                .iter()
                .map(|v| self.builder.ins().f64const(*v))
                .collect(),
            _ => return Err(Error::new("Unsupported executable constant")),
        };
        Ok(Self::number(value.datatype(), parts))
    }
    fn declare(&mut self, value: Number) -> Result<Variables, Error> {
        let mut parts = vec![];
        for value_part in value.parts {
            let variable = self.builder.declare_var(native_type(value.datatype)?);
            self.builder.def_var(variable, value_part);
            parts.push(variable);
        }
        Ok(Variables {
            datatype: value.datatype,
            parts,
        })
    }
    fn load_variables(&mut self, variables: &Variables) -> Number {
        Self::number(
            variables.datatype,
            variables
                .parts
                .iter()
                .map(|v| self.builder.use_var(*v))
                .collect(),
        )
    }
    fn engine_read(&mut self, name: &str) -> Number {
        let variables = self.engine[name].clone();
        self.load_variables(&variables)
    }
    fn engine_write(&mut self, name: &str, value: Number) {
        for (variable, value) in self.engine[name].parts.iter().zip(value.parts) {
            self.builder.def_var(*variable, value);
        }
    }
    fn initialize(&mut self) -> Result<(), Error> {
        for (name, datatype) in [
            ("z", DataType::Complex),
            ("#numiter", DataType::Int),
            ("#fate", DataType::Int),
            ("#inside", DataType::Bool),
            ("#solid", DataType::Bool),
            ("#index", DataType::Float),
            ("__bailout", DataType::Bool),
            ("maxiter", DataType::Int),
        ] {
            let initial = if name == "maxiter" {
                let value = self.builder.ins().load(
                    types::I32,
                    MemFlagsData::trusted(),
                    self.input,
                    std::mem::offset_of!(Context, maxiter) as i32,
                );
                Self::scalar(datatype, value)
            } else {
                self.zero(datatype)?
            };
            let variables = self.declare(initial)?;
            self.engine.insert(name, variables);
        }
        for symbol in self.definition.symbols() {
            if !symbol.datatype.is_core() {
                self.symbols.push(None);
                continue;
            }
            if let Some(variables) = self.engine.get(symbol.name.as_str()) {
                self.symbols.push(Some(variables.clone()));
                continue;
            }
            let initial = match symbol.storage {
                Storage::Parameter(id) => {
                    let slot = self
                        .layout
                        .slots
                        .iter()
                        .find(|slot| slot.id == id)
                        .ok_or_else(|| {
                            Error::new(format!("No parameter slot for {}", symbol.name))
                        })?;
                    self.load_memory(symbol.datatype, self.parameters, slot.offset)?
                }
                Storage::Context => {
                    let offset = match symbol.name.as_str() {
                        "pixel" => Some(std::mem::offset_of!(Context, pixel)),
                        "#zwpixel" => Some(std::mem::offset_of!(Context, zwpixel)),
                        "#center" => Some(std::mem::offset_of!(Context, center)),
                        "#magn" => Some(std::mem::offset_of!(Context, magnification)),
                        "#tolerance" => Some(std::mem::offset_of!(Context, tolerance)),
                        "pi" => None,
                        _ => {
                            return Err(Error::new(format!(
                                "Unknown scalar context field {}",
                                symbol.name
                            )))
                        }
                    };
                    if let Some(offset) = offset {
                        self.load_memory(symbol.datatype, self.input, offset)?
                    } else {
                        self.constant(&symbol.initial)?
                    }
                }
                Storage::Local => self.constant(&symbol.initial)?,
            };
            let variables = self.declare(initial)?;
            self.symbols.push(Some(variables));
        }
        Ok(())
    }
    fn load_memory(
        &mut self,
        datatype: DataType,
        pointer: Value,
        offset: usize,
    ) -> Result<Number, Error> {
        let mut parts = vec![];
        for component in 0..if datatype == DataType::Complex { 2 } else { 1 } {
            let offset = i32::try_from(offset + component * 8)
                .map_err(|_| Error::new("Native offset overflow"))?;
            parts.push(self.builder.ins().load(
                native_type(datatype)?,
                MemFlagsData::trusted(),
                pointer,
                offset,
            ));
        }
        Ok(Self::number(datatype, parts))
    }
    fn poll(&mut self) {
        let next = self.builder.create_block();
        let flag = self
            .builder
            .ins()
            .atomic_load(types::I32, MemFlagsData::trusted(), self.flag);
        let stop = self.builder.ins().icmp_imm_s(IntCC::NotEqual, flag, 0);
        self.builder
            .ins()
            .brif(stop, self.cancelled, &[], next, &[]);
        self.builder.switch_to_block(next);
    }
    fn guard(&mut self, valid: Value) {
        let next = self.builder.create_block();
        self.builder
            .ins()
            .brif(valid, next, &[], self.arithmetic_error, &[]);
        self.builder.switch_to_block(next);
    }
    fn set_status(&mut self, status: Status) {
        let value = self.builder.ins().iconst(types::I32, status as i64);
        self.builder.def_var(self.status, value);
    }
    fn program(&mut self) -> Result<(), Error> {
        self.poll();
        self.section(SectionName::Init)?;
        let orbit = self.builder.create_block();
        let continued = self.builder.create_block();
        let finished = self.builder.create_block();
        self.builder.ins().jump(orbit, &[]);
        self.builder.switch_to_block(orbit);
        self.poll();
        let steps = self.builder.use_var(self.steps);
        let next_steps = self.builder.ins().iadd_imm_s(steps, 1);
        self.builder.def_var(self.steps, next_steps);
        self.section(SectionName::Loop)?;
        if let Some(bailout) = self.section(SectionName::Bailout)? {
            if bailout.datatype != DataType::Bool {
                return Err(Error::new("Bailout must have bool type"));
            }
            self.engine_write("__bailout", bailout);
        }
        let condition = self.engine_read("__bailout").parts[0];
        self.builder
            .ins()
            .brif(condition, continued, &[], finished, &[]);
        self.builder.switch_to_block(continued);
        let counter = self.engine_read("#numiter").parts[0];
        let counter = self.builder.ins().iadd_imm_s(counter, 1);
        self.engine_write("#numiter", Self::scalar(DataType::Int, counter));
        let maximum = self.engine_read("maxiter").parts[0];
        let more = self
            .builder
            .ins()
            .icmp(IntCC::SignedLessThan, counter, maximum);
        self.builder.ins().brif(more, orbit, &[], finished, &[]);
        self.builder.switch_to_block(finished);
        let counter = self.engine_read("#numiter").parts[0];
        let maximum = self.engine_read("maxiter").parts[0];
        let inside = self
            .builder
            .ins()
            .icmp(IntCC::SignedGreaterThanOrEqual, counter, maximum);
        let inside = self.builder.ins().uextend(types::I32, inside);
        self.engine_write("#inside", Self::scalar(DataType::Bool, inside));
        self.builder.def_var(self.status, inside);
        self.section(SectionName::Final)?;
        self.builder.ins().jump(self.done, &[]);
        Ok(())
    }
    fn section(&mut self, name: SectionName) -> Result<Option<Number>, Error> {
        let statements = self
            .definition
            .sections()
            .iter()
            .find(|s| s.name == name)
            .map(|s| s.statements.as_slice());
        if let Some(statements) = statements {
            self.statements(statements)
        } else {
            Ok(None)
        }
    }
    fn statements(&mut self, statements: &[Statement]) -> Result<Option<Number>, Error> {
        let mut value = None;
        for statement in statements {
            value = match &statement.kind {
                StatementKind::Expression(expression) => Some(self.expression(expression)?),
                StatementKind::If {
                    condition,
                    then_body,
                    else_body,
                } => {
                    let condition = self.expression(condition)?.parts[0];
                    let yes = self.builder.create_block();
                    let no = self.builder.create_block();
                    let join = self.builder.create_block();
                    self.builder.ins().brif(condition, yes, &[], no, &[]);
                    self.builder.switch_to_block(yes);
                    self.statements(then_body)?;
                    self.builder.ins().jump(join, &[]);
                    self.builder.switch_to_block(no);
                    self.statements(else_body)?;
                    self.builder.ins().jump(join, &[]);
                    self.builder.switch_to_block(join);
                    None
                }
                StatementKind::While { condition, body } => {
                    let header = self.builder.create_block();
                    let iterate = self.builder.create_block();
                    let finished = self.builder.create_block();
                    self.builder.ins().jump(header, &[]);
                    self.builder.switch_to_block(header);
                    self.poll();
                    let condition = self.expression(condition)?.parts[0];
                    self.builder
                        .ins()
                        .brif(condition, iterate, &[], finished, &[]);
                    self.builder.switch_to_block(iterate);
                    self.statements(body)?;
                    self.builder.ins().jump(header, &[]);
                    self.builder.switch_to_block(finished);
                    None
                }
                StatementKind::Repeat { .. } | StatementKind::Allocate { .. } => {
                    return Err(Error::new("Unsupported scalar statement"))
                }
            };
        }
        Ok(value)
    }
    fn expression(&mut self, expression: &Expression) -> Result<Number, Error> {
        let value = match &expression.kind {
            ExpressionKind::Constant(value) => self.constant(value)?,
            ExpressionKind::Read(place) => self.read(place)?,
            ExpressionKind::Cast(value) => {
                let value = self.expression(value)?;
                self.cast(value, expression.datatype)?
            }
            ExpressionKind::Assign { place, value } => {
                let value = self.expression(value)?;
                self.store(place, &value)?;
                value
            }
            ExpressionKind::Call { target, arguments } => {
                let mut arguments = arguments
                    .iter()
                    .map(|arg| self.expression(arg))
                    .collect::<Result<Vec<_>, _>>()?;
                let id = match target {
                    typed::CallTarget::Builtin(id) => *id,
                    typed::CallTarget::FunctionParameter(id) => {
                        let binding = self
                            .functions
                            .get(id.0)
                            .ok_or_else(|| Error::new("Unbound function parameter"))?
                            .clone();
                        for (argument, cast) in arguments.iter_mut().zip(binding.argument_casts) {
                            if let Some(datatype) = cast {
                                *argument = self.cast(argument.clone(), datatype)?;
                            }
                        }
                        binding.builtin
                    }
                };
                let builtin =
                    builtins::get(id).ok_or_else(|| Error::new("Unknown resolved builtin"))?;
                match builtin.lowering {
                    Lowering::Elementary(operation) => {
                        self.elementary(operation, &arguments, builtin.signature.result)?
                    }
                    Lowering::DirectMath(operation) => {
                        self.math(operation, &arguments[0], builtin.signature.result)?
                    }
                    Lowering::Unsupported => {
                        return Err(Error::new(format!(
                            "Builtin {} has no scalar lowering",
                            builtin.name
                        )))
                    }
                }
            }
            ExpressionKind::ShortCircuit {
                operator,
                left,
                right,
            } => {
                let left = self.expression(left)?.parts[0];
                let evaluate = self.builder.create_block();
                let shortcut = self.builder.create_block();
                let join = self.builder.create_block();
                self.builder.append_block_param(join, types::I32);
                let is_and = *operator == BinaryOperator::And;
                let (yes, no) = if is_and {
                    (evaluate, shortcut)
                } else {
                    (shortcut, evaluate)
                };
                self.builder.ins().brif(left, yes, &[], no, &[]);
                self.builder.switch_to_block(shortcut);
                let value = self.builder.ins().iconst(types::I32, i64::from(!is_and));
                self.builder.ins().jump(join, &[value.into()]);
                self.builder.switch_to_block(evaluate);
                let value = self.expression(right)?.parts[0];
                self.builder.ins().jump(join, &[value.into()]);
                self.builder.switch_to_block(join);
                Self::scalar(DataType::Bool, self.builder.block_params(join)[0])
            }
            ExpressionKind::UnsupportedIntegerLiteral(_) => {
                return Err(Error::new("Wide integer literal has no scalar lowering"))
            }
        };
        if value.datatype != expression.datatype {
            return Err(Error::new("Lowered expression type mismatch"));
        }
        Ok(value)
    }
    fn place_variables(&self, place: &Place) -> Result<Variables, Error> {
        match &place.kind {
            PlaceKind::Symbol(id) => self
                .symbols
                .get(id.0)
                .and_then(Clone::clone)
                .ok_or_else(|| Error::new("Assignment/read requires a scalar symbol")),
            PlaceKind::Component { base, component } => {
                let variables = self.place_variables(base)?;
                if variables.datatype != DataType::Complex {
                    return Err(Error::new("Unsupported projection base"));
                }
                let index = match component {
                    typed::Component::Real => 0,
                    typed::Component::Imaginary => 1,
                    _ => return Err(Error::new("Unsupported scalar projection")),
                };
                Ok(Variables {
                    datatype: DataType::Float,
                    parts: vec![variables.parts[index]],
                })
            }
            PlaceKind::Index { .. } => Err(Error::new("Array indexing has no scalar lowering")),
        }
    }
    fn read(&mut self, place: &Place) -> Result<Number, Error> {
        let variables = self.place_variables(place)?;
        Ok(self.load_variables(&variables))
    }
    fn store(&mut self, place: &Place, value: &Number) -> Result<(), Error> {
        let variables = self.place_variables(place)?;
        if variables.datatype != value.datatype || variables.parts.len() != value.parts.len() {
            return Err(Error::new("Invalid typed store"));
        }
        for (variable, value) in variables.parts.iter().zip(&value.parts) {
            self.builder.def_var(*variable, *value);
        }
        Ok(())
    }
    fn cast(&mut self, value: Number, target: DataType) -> Result<Number, Error> {
        if target == value.datatype {
            return Ok(value);
        }
        if !value.datatype.can_cast_to(target) {
            return Err(Error::new("Invalid scalar conversion"));
        }
        let part = value.parts[0];
        if target == DataType::Bool {
            let condition = if matches!(value.datatype, DataType::Int | DataType::Bool) {
                self.builder.ins().icmp_imm_s(IntCC::NotEqual, part, 0)
            } else {
                let zero = self.builder.ins().f64const(0.0);
                let real = self.builder.ins().fcmp(FloatCC::NotEqual, part, zero);
                if value.datatype == DataType::Complex {
                    let imaginary =
                        self.builder
                            .ins()
                            .fcmp(FloatCC::NotEqual, value.parts[1], zero);
                    self.builder.ins().bor(real, imaginary)
                } else {
                    real
                }
            };
            let boolean = self.builder.ins().uextend(types::I32, condition);
            return Ok(Self::scalar(DataType::Bool, boolean));
        }
        if target == DataType::Int {
            return Ok(Self::scalar(target, part));
        }
        let real = if matches!(value.datatype, DataType::Int | DataType::Bool) {
            self.builder.ins().fcvt_from_sint(types::F64, part)
        } else {
            part
        };
        if target == DataType::Float {
            Ok(Self::scalar(target, real))
        } else if target == DataType::Complex {
            let zero = self.builder.ins().f64const(0.0);
            Ok(Self::number(target, vec![real, zero]))
        } else {
            Err(Error::new("Unsupported scalar cast target"))
        }
    }
    fn comparison(&mut self, operation: Elementary, a: &Number, b: &Number) -> Number {
        use Elementary::*;
        let integer = matches!(a.datatype, DataType::Int | DataType::Bool);
        let result = if integer {
            let cc = match operation {
                Equal => IntCC::Equal,
                NotEqual => IntCC::NotEqual,
                Greater => IntCC::SignedGreaterThan,
                GreaterEqual => IntCC::SignedGreaterThanOrEqual,
                Less => IntCC::SignedLessThan,
                LessEqual => IntCC::SignedLessThanOrEqual,
                _ => unreachable!(),
            };
            self.builder.ins().icmp(cc, a.parts[0], b.parts[0])
        } else {
            let cc = match operation {
                Equal => FloatCC::Equal,
                NotEqual => FloatCC::NotEqual,
                Greater => FloatCC::GreaterThan,
                GreaterEqual => FloatCC::GreaterThanOrEqual,
                Less => FloatCC::LessThan,
                LessEqual => FloatCC::LessThanOrEqual,
                _ => unreachable!(),
            };
            let real = self.builder.ins().fcmp(cc, a.parts[0], b.parts[0]);
            if a.datatype == DataType::Complex && matches!(operation, Equal | NotEqual) {
                let imaginary = self.builder.ins().fcmp(cc, a.parts[1], b.parts[1]);
                if operation == Equal {
                    self.builder.ins().band(real, imaginary)
                } else {
                    self.builder.ins().bor(real, imaginary)
                }
            } else {
                real
            }
        };
        let result = self.builder.ins().uextend(types::I32, result);
        Self::scalar(DataType::Bool, result)
    }
    fn checked_integer(&mut self, value: Value) -> Value {
        let minimum = self.builder.ins().f64const(-2147483648.0);
        let maximum = self.builder.ins().f64const(2147483648.0);
        let lower = self
            .builder
            .ins()
            .fcmp(FloatCC::GreaterThanOrEqual, value, minimum);
        let upper = self.builder.ins().fcmp(FloatCC::LessThan, value, maximum);
        let valid = self.builder.ins().band(lower, upper);
        self.guard(valid);
        self.builder.ins().fcvt_to_sint(types::I32, value)
    }
    fn magnitude_squared(&mut self, value: &Number) -> Value {
        let real = self.builder.ins().fmul(value.parts[0], value.parts[0]);
        let imaginary = self.builder.ins().fmul(value.parts[1], value.parts[1]);
        self.builder.ins().fadd(real, imaginary)
    }
    fn elementary(
        &mut self,
        operation: Elementary,
        arguments: &[Number],
        result: DataType,
    ) -> Result<Number, Error> {
        use Elementary::*;
        let a = &arguments[0];
        let x = a.parts[0];
        let integer = matches!(a.datatype, DataType::Int | DataType::Bool);
        let complex = a.datatype == DataType::Complex;
        if matches!(
            operation,
            Equal | NotEqual | Greater | GreaterEqual | Less | LessEqual
        ) {
            return Ok(self.comparison(operation, a, &arguments[1]));
        }
        let parts = match operation {
            Identity | Bool | Int | Float => a.parts.clone(),
            Complex => vec![x, arguments[1].parts[0]],
            Zero => self.zero(result)?.parts,
            Negate => a
                .parts
                .iter()
                .map(|v| {
                    if integer {
                        self.builder.ins().ineg(*v)
                    } else {
                        self.builder.ins().fneg(*v)
                    }
                })
                .collect(),
            Not => {
                let value = self.builder.ins().icmp_imm_s(IntCC::Equal, x, 0);
                vec![self.builder.ins().uextend(types::I32, value)]
            }
            And => vec![self.builder.ins().band(x, arguments[1].parts[0])],
            Or => vec![self.builder.ins().bor(x, arguments[1].parts[0])],
            Real => vec![x],
            Imaginary => vec![a.parts[1]],
            RealSquared => vec![self.builder.ins().fmul(x, x)],
            ImaginarySquared => vec![self.builder.ins().fmul(a.parts[1], a.parts[1])],
            Flip => vec![a.parts[1], x],
            Conjugate => {
                let zero = self.builder.ins().f64const(0.0);
                vec![x, self.builder.ins().fsub(zero, a.parts[1])]
            }
            Abs => {
                if integer {
                    let valid =
                        self.builder
                            .ins()
                            .icmp_imm_s(IntCC::NotEqual, x, i64::from(i32::MIN));
                    self.guard(valid);
                    let negative = self.builder.ins().icmp_imm_s(IntCC::SignedLessThan, x, 0);
                    let negated = self.builder.ins().ineg(x);
                    vec![self.builder.ins().select(negative, negated, x)]
                } else {
                    a.parts
                        .iter()
                        .map(|v| self.builder.ins().fabs(*v))
                        .collect()
                }
            }
            Square => {
                if complex {
                    let real = self.builder.ins().fmul(x, x);
                    let imaginary = self.builder.ins().fmul(a.parts[1], a.parts[1]);
                    let product = self.builder.ins().fmul(x, a.parts[1]);
                    let two = self.builder.ins().f64const(2.0);
                    vec![
                        self.builder.ins().fsub(real, imaginary),
                        self.builder.ins().fmul(two, product),
                    ]
                } else if integer {
                    vec![self.builder.ins().imul(x, x)]
                } else {
                    vec![self.builder.ins().fmul(x, x)]
                }
            }
            Add | Subtract => {
                let b = &arguments[1];
                a.parts
                    .iter()
                    .zip(&b.parts)
                    .map(|(left, right)| match (operation, integer) {
                        (Add, true) => self.builder.ins().iadd(*left, *right),
                        (Subtract, true) => self.builder.ins().isub(*left, *right),
                        (Add, false) => self.builder.ins().fadd(*left, *right),
                        _ => self.builder.ins().fsub(*left, *right),
                    })
                    .collect()
            }
            Multiply => {
                let b = &arguments[1];
                if complex {
                    let ac = self.builder.ins().fmul(x, b.parts[0]);
                    let bd = self.builder.ins().fmul(a.parts[1], b.parts[1]);
                    let bc = self.builder.ins().fmul(a.parts[1], b.parts[0]);
                    let ad = self.builder.ins().fmul(x, b.parts[1]);
                    vec![
                        self.builder.ins().fsub(ac, bd),
                        self.builder.ins().fadd(bc, ad),
                    ]
                } else if integer {
                    vec![self.builder.ins().imul(x, b.parts[0])]
                } else {
                    vec![self.builder.ins().fmul(x, b.parts[0])]
                }
            }
            Divide | Reciprocal => {
                let one;
                let (a, b) = if operation == Reciprocal {
                    one = self.constant(&if complex {
                        Constant::Complex([1.0, 0.0])
                    } else {
                        Constant::Float(1.0)
                    })?;
                    (&one, a)
                } else {
                    (a, &arguments[1])
                };
                if a.datatype == DataType::Complex && b.datatype == DataType::Complex {
                    let denominator = self.magnitude_squared(b);
                    let ac = self.builder.ins().fmul(a.parts[0], b.parts[0]);
                    let bd = self.builder.ins().fmul(a.parts[1], b.parts[1]);
                    let bc = self.builder.ins().fmul(a.parts[1], b.parts[0]);
                    let ad = self.builder.ins().fmul(a.parts[0], b.parts[1]);
                    let real = self.builder.ins().fadd(ac, bd);
                    let imaginary = self.builder.ins().fsub(bc, ad);
                    vec![
                        self.builder.ins().fdiv(real, denominator),
                        self.builder.ins().fdiv(imaginary, denominator),
                    ]
                } else {
                    a.parts
                        .iter()
                        .map(|v| self.builder.ins().fdiv(*v, b.parts[0]))
                        .collect()
                }
            }
            Remainder => {
                let y = arguments[1].parts[0];
                if integer {
                    let nonzero = self.builder.ins().icmp_imm_s(IntCC::NotEqual, y, 0);
                    let min = self
                        .builder
                        .ins()
                        .icmp_imm_s(IntCC::Equal, x, i64::from(i32::MIN));
                    let minus_one = self.builder.ins().icmp_imm_s(IntCC::Equal, y, -1);
                    let overflow = self.builder.ins().band(min, minus_one);
                    let safe = self.builder.ins().bnot(overflow);
                    let valid = self.builder.ins().band(nonzero, safe);
                    self.guard(valid);
                    vec![self.builder.ins().srem(x, y)]
                } else {
                    vec![self.host_scalar("hf_fmod", &[x, y])?]
                }
            }
            Power => {
                if complex {
                    let mut parts = a.parts.clone();
                    parts.extend(&arguments[1].parts);
                    let name = if arguments[1].datatype == DataType::Complex {
                        "hf_pow_cc"
                    } else {
                        "hf_pow_cf"
                    };
                    self.host_complex(name, &parts)?
                } else {
                    vec![self.host_scalar("hf_pow", &[x, arguments[1].parts[0]])?]
                }
            }
            Magnitude | SquaredMagnitude | ManhattanishSquared => {
                let magnitude = self.magnitude_squared(a);
                vec![match operation {
                    Magnitude => self.builder.ins().sqrt(magnitude),
                    ManhattanishSquared => self.builder.ins().fmul(magnitude, magnitude),
                    _ => magnitude,
                }]
            }
            Manhattan | Manhattanish => {
                let (x, y) = if operation == Manhattan {
                    (
                        self.builder.ins().fabs(x),
                        self.builder.ins().fabs(a.parts[1]),
                    )
                } else {
                    (x, a.parts[1])
                };
                vec![self.builder.ins().fadd(x, y)]
            }
            Min | Max | MinSquared | MaxSquared => {
                let (left, right, condition) = if matches!(operation, MinSquared | MaxSquared) {
                    let left = self.builder.ins().fmul(x, x);
                    let right = self.builder.ins().fmul(a.parts[1], a.parts[1]);
                    let condition =
                        self.builder
                            .ins()
                            .fcmp(FloatCC::GreaterThanOrEqual, left, right);
                    (left, right, condition)
                } else {
                    let right = arguments[1].parts[0];
                    let condition = self.builder.ins().fcmp(FloatCC::GreaterThan, right, x);
                    (x, right, condition)
                };
                let (yes, no) = match operation {
                    Min | MaxSquared => (left, right),
                    _ => (right, left),
                };
                vec![self.builder.ins().select(condition, yes, no)]
            }
            Truncate | Round | Floor | Ceil => {
                let mut parts = vec![];
                for value in &a.parts {
                    let rounded = match operation {
                        Floor => self.builder.ins().floor(*value),
                        Ceil => self.builder.ins().ceil(*value),
                        Round => {
                            let half = self.builder.ins().f64const(0.5);
                            let sum = self.builder.ins().fadd(half, *value);
                            self.builder.ins().trunc(sum)
                        }
                        _ => self.builder.ins().trunc(*value),
                    };
                    let value = self.checked_integer(rounded);
                    parts.push(if complex {
                        self.builder.ins().fcvt_from_sint(types::F64, value)
                    } else {
                        value
                    });
                }
                parts
            }
            Equal | NotEqual | Greater | GreaterEqual | Less | LessEqual => unreachable!(),
        };
        Ok(Self::number(result, parts))
    }
    fn helper(
        &mut self,
        name: &'static str,
        arguments: usize,
        complex_result: bool,
    ) -> Result<FuncRef, Error> {
        if let Some(function) = self.helpers.get(name) {
            return Ok(*function);
        }
        let mut signature = self.module.make_signature();
        signature
            .params
            .extend((0..arguments).map(|_| AbiParam::new(types::F64)));
        if complex_result {
            signature
                .params
                .push(AbiParam::new(self.module.target_config().pointer_type()));
        } else {
            signature.returns.push(AbiParam::new(types::F64));
        }
        let id = self
            .module
            .declare_function(name, Linkage::Import, &signature)?;
        let function = self.module.declare_func_in_func(id, self.builder.func);
        self.helpers.insert(name, function);
        Ok(function)
    }
    fn host_scalar(&mut self, name: &'static str, arguments: &[Value]) -> Result<Value, Error> {
        let helper = self.helper(name, arguments.len(), false)?;
        let call = self.builder.ins().call(helper, arguments);
        Ok(self.builder.inst_results(call)[0])
    }
    fn host_complex(
        &mut self,
        name: &'static str,
        arguments: &[Value],
    ) -> Result<Vec<Value>, Error> {
        let helper = self.helper(name, arguments.len(), true)?;
        let pointer = self.builder.ins().stack_addr(
            self.module.target_config().pointer_type(),
            self.scratch,
            0,
        );
        let mut arguments = arguments.to_vec();
        arguments.push(pointer);
        self.builder.ins().call(helper, &arguments);
        let pointer_type = self.module.target_config().pointer_type();
        Ok(vec![
            self.builder
                .ins()
                .stack_load(pointer_type, types::F64, self.scratch, 0),
            self.builder
                .ins()
                .stack_load(pointer_type, types::F64, self.scratch, 8),
        ])
    }
    fn math(
        &mut self,
        operation: Math,
        argument: &Number,
        result: DataType,
    ) -> Result<Number, Error> {
        let parts = if operation == Math::Atan2 {
            vec![self.host_scalar("hf_atan2", &[argument.parts[1], argument.parts[0]])?]
        } else if argument.datatype == DataType::Complex {
            self.host_complex(math::name(operation, true), &argument.parts)?
        } else {
            vec![self.host_scalar(math::name(operation, false), &argument.parts)?]
        };
        Ok(Self::number(result, parts))
    }
    fn result(&mut self) -> Result<(), Error> {
        let status = self.builder.use_var(self.status);
        let steps = self.builder.use_var(self.steps);
        let counter = self.engine_read("#numiter").parts[0];
        let inside = self.engine_read("#inside").parts[0];
        let solid = self.engine_read("#solid").parts[0];
        let fate = self.engine_read("#fate").parts[0];
        let mask = self
            .builder
            .ins()
            .imul_imm_s(inside, i64::from(FATE_INSIDE));
        let fate = self.builder.ins().bor(fate, mask);
        let index = self.engine_read("#index").parts[0];
        let z = self.engine_read("z");
        for (offset, value) in [
            (std::mem::offset_of!(RawResult, status), status),
            (std::mem::offset_of!(RawResult, steps), steps),
            (std::mem::offset_of!(RawResult, numiter), counter),
            (std::mem::offset_of!(RawResult, inside), inside),
            (std::mem::offset_of!(RawResult, solid), solid),
            (std::mem::offset_of!(RawResult, fate), fate),
            (std::mem::offset_of!(RawResult, index), index),
            (std::mem::offset_of!(RawResult, z), z.parts[0]),
            (std::mem::offset_of!(RawResult, z) + 8, z.parts[1]),
        ] {
            self.builder
                .ins()
                .store(MemFlagsData::trusted(), value, self.output, offset as i32);
        }
        Ok(())
    }
}
