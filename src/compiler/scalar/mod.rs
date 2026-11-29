//! Owned, scalar Cranelift kernels. This module does not initialize the viewer.
//!
//! ```
//! use hyperfractal::compiler::{analyze, parse, typed::FormulaKind, Limits};
//! use hyperfractal::compiler::scalar::{Context, Kernel, Status};
//! use std::sync::atomic::AtomicU32;
//!
//! let parsed = parse("Example {\nloop:\nz=z*z+#pixel\nbailout:\n|z|<4\n}",
//!                    &Limits::default()).unwrap();
//! let definition = analyze(&parsed.formulas[0], &parsed.source, FormulaKind::Orbit).unwrap();
//! let bindings = definition.default_bindings().unwrap();
//! let kernel = Kernel::compile(&bindings).unwrap();
//! let parameters = kernel.parameter_block(&bindings).unwrap();
//! let result = kernel.call(&Context {pixel: [2.0, 0.0], ..Context::default()},
//!                          &parameters, &AtomicU32::new(0)).unwrap();
//! assert_eq!(result.status, Status::Escaped);
//! assert_eq!((result.numiter, result.steps), (0, 1));
//! ```

mod lower;
mod math;

use std::{fmt, sync::atomic::AtomicU32};

use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{default_libcall_names, ModuleError};

use super::{
    bindings::{BindingError, Bindings, FunctionBinding},
    source::Location,
    typed::{Constant, ParameterId, Type},
};

pub const FATE_INSIDE: i32 = 0x20;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error {
    pub location: Option<Location>,
    pub message: String,
}
impl Error {
    fn new(message: impl Into<String>) -> Self {
        Self {
            location: None,
            message: message.into(),
        }
    }
}
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}
impl std::error::Error for Error {}
impl From<ModuleError> for Error {
    fn from(error: ModuleError) -> Self {
        Self::new(error.to_string())
    }
}
impl From<BindingError> for Error {
    fn from(error: BindingError) -> Self {
        Self {
            location: error.location,
            message: error.message,
        }
    }
}

/// Native C layout, copied into SSA locals before formula execution.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Context {
    pub pixel: [f64; 2],
    pub zwpixel: [f64; 2],
    pub center: [f64; 2],
    pub magnification: f64,
    pub tolerance: f64,
    pub maxiter: i32,
}
impl Default for Context {
    fn default() -> Self {
        Self {
            pixel: [0.0; 2],
            zwpixel: [0.0; 2],
            center: [0.0; 2],
            magnification: 1.0,
            tolerance: 1.0e-9,
            maxiter: 1000,
        }
    }
}

#[repr(u32)]
/// Orbit stop classification before final code; cancellation/errors skip final.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Escaped = 0,
    Interior = 1,
    Cancelled = 2,
    ArithmeticError = 3,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OrbitResult {
    pub status: Status,
    /// Legacy formula-visible counter, including changes made by final code.
    pub numiter: i32,
    /// Actual orbit-body executions, independent of user changes to #numiter.
    pub steps: u64,
    pub fate: i32,
    pub inside: bool,
    pub solid: bool,
    pub index: f64,
    pub z: [f64; 2],
}

#[repr(C)]
#[derive(Default)]
pub(super) struct RawResult {
    status: u32,
    numiter: i32,
    steps: u64,
    fate: i32,
    inside: i32,
    solid: i32,
    index: f64,
    z: [f64; 2],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParameterSlot {
    pub id: ParameterId,
    pub name: String,
    pub datatype: Type,
    pub offset: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParameterLayout {
    slots: Vec<ParameterSlot>,
    bytes: usize,
}
impl ParameterLayout {
    pub fn slots(&self) -> &[ParameterSlot] {
        &self.slots
    }
    pub fn bytes(&self) -> usize {
        self.bytes
    }
}

#[derive(Clone, Debug)]
/// Immutable values packed for a compatible kernel layout.
pub struct ParameterBlock {
    layout: ParameterLayout,
    cells: Box<[u64]>,
}

type KernelFn = unsafe extern "C" fn(*const Context, *const u64, *const u32, *mut RawResult);

struct Memory(Option<JITModule>);
impl Drop for Memory {
    fn drop(&mut self) {
        if let Some(module) = self.0.take() {
            // SAFETY: Native pointers are private and every call borrows their owner.
            unsafe { module.free_memory() };
        }
    }
}

/// Owns executable memory. Function choices are specialized; numeric values are not.
pub struct Kernel {
    _memory: Memory,
    function: KernelFn,
    layout: ParameterLayout,
    functions: Vec<FunctionBinding>,
    ir: String,
}
impl Kernel {
    pub fn compile(bindings: &Bindings<'_>) -> Result<Self, Error> {
        bindings.check_core_support()?;
        if bindings.definition().kind() != super::typed::FormulaKind::Orbit {
            return Err(Error::new("The scalar orbit ABI requires an orbit formula"));
        }
        let mut slots = vec![];
        let mut bytes = 0usize;
        for parameter in bindings
            .definition()
            .parameters()
            .iter()
            .filter(|p| p.datatype.is_core())
        {
            slots.push(ParameterSlot {
                id: parameter.id,
                name: parameter.name.clone(),
                datatype: parameter.datatype,
                offset: bytes,
            });
            bytes = bytes
                .checked_add(if parameter.datatype == Type::Complex {
                    16
                } else {
                    8
                })
                .ok_or_else(|| Error::new("Parameter layout is too large"))?;
        }
        i32::try_from(bytes)
            .map_err(|_| Error::new("Parameter layout exceeds native addressing limits"))?;
        let layout = ParameterLayout { slots, bytes };
        let mut builder =
            JITBuilder::with_flags(&[("opt_level", "none")], default_libcall_names())?;
        math::register(&mut builder);
        let mut memory = Memory(Some(JITModule::new(builder)));
        let module = memory.0.as_mut().expect("live executable owner");
        let (id, ir) = lower::define(module, bindings, &layout)?;
        module.finalize_definitions()?;
        let code = module.get_finalized_function(id);
        // SAFETY: define emits the host C ABI with these four pointer arguments.
        let function = unsafe { std::mem::transmute::<*const u8, KernelFn>(code) };
        Ok(Self {
            _memory: memory,
            function,
            layout,
            functions: bindings.functions().to_vec(),
            ir,
        })
    }
    pub fn layout(&self) -> &ParameterLayout {
        &self.layout
    }
    pub fn ir(&self) -> &str {
        &self.ir
    }
    pub fn parameter_block(&self, bindings: &Bindings<'_>) -> Result<ParameterBlock, Error> {
        if bindings.functions() != self.functions {
            return Err(Error::new("Function choices changed; recompile the kernel"));
        }
        let parameters = bindings.definition().parameters();
        let actual: Vec<_> = parameters
            .iter()
            .filter(|p| p.datatype.is_core())
            .map(|p| (p.id, p.name.as_str(), p.datatype))
            .collect();
        let expected: Vec<_> = self
            .layout
            .slots
            .iter()
            .map(|p| (p.id, p.name.as_str(), p.datatype))
            .collect();
        if actual != expected {
            return Err(Error::new(
                "Parameter schema does not match the compiled kernel",
            ));
        }
        let mut cells = vec![];
        for slot in &self.layout.slots {
            let value = bindings
                .values()
                .get(slot.id.0)
                .ok_or_else(|| Error::new("Missing parameter value"))?;
            match value {
                Constant::Float(v) => cells.push(v.to_bits()),
                Constant::Complex(v) => cells.extend(v.iter().map(|v| v.to_bits())),
                Constant::Int(v) => cells.push(integer_cell(*v)),
                Constant::Bool(v) => cells.push(integer_cell(i32::from(*v))),
                _ => {
                    return Err(Error::new(format!(
                        "{} has no scalar parameter representation",
                        slot.name
                    )))
                }
            }
        }
        Ok(ParameterBlock {
            layout: self.layout.clone(),
            cells: cells.into_boxed_slice(),
        })
    }
    pub fn call(
        &self,
        context: &Context,
        parameters: &ParameterBlock,
        cancelled: &AtomicU32,
    ) -> Result<OrbitResult, Error> {
        if context.maxiter < 0 {
            return Err(Error::new("maxiter must be nonnegative"));
        }
        if parameters.layout != self.layout {
            return Err(Error::new(
                "Parameter block layout does not match this kernel",
            ));
        }
        let mut result = RawResult::default();
        // SAFETY: All layouts and lengths match; aligned inputs and executable memory
        // remain alive for this synchronous call. Only result is written.
        unsafe {
            (self.function)(
                context,
                parameters.cells.as_ptr(),
                cancelled.as_ptr(),
                &mut result,
            )
        };
        let status = match result.status {
            0 => Status::Escaped,
            1 => Status::Interior,
            2 => Status::Cancelled,
            3 => Status::ArithmeticError,
            other => return Err(Error::new(format!("Invalid native result status {other}"))),
        };
        Ok(OrbitResult {
            status,
            numiter: result.numiter,
            steps: result.steps,
            fate: result.fate,
            inside: result.inside != 0,
            solid: result.solid != 0,
            index: result.index,
            z: result.z,
        })
    }
}

fn integer_cell(value: i32) -> u64 {
    let mut bytes = [0; 8];
    bytes[..4].copy_from_slice(&value.to_ne_bytes());
    u64::from_ne_bytes(bytes)
}
