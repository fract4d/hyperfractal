use cranelift::{
    codegen::ir::{MemFlagsData, UserFuncName},
    prelude::*,
};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{default_libcall_names, Linkage, Module, ModuleError};
use std::sync::atomic::{AtomicU32, Ordering};

#[path = "..\\src\\escape.rs"]
mod native;

type EscapeFn = unsafe extern "C" fn(f64, f64, u32, *const u32) -> i64;

/// Owns executable memory and the escape function compiled into it.
pub(crate) struct JitEscape {
    module: Option<JITModule>,
    function: EscapeFn,
}

// Builds the Mandelbrot loop in Cranelift IR and invokes its native implementation.
impl JitEscape {
    pub(crate) fn new() -> Result<Self, Box<ModuleError>> {
        let mut module = JITModule::new(JITBuilder::new(default_libcall_names())?);
        let mut context = module.make_context();
        context.func.signature = module.make_signature();
        context.func.signature.params.extend([
            AbiParam::new(types::F64),
            AbiParam::new(types::F64),
            AbiParam::new(types::I32),
            AbiParam::new(module.target_config().pointer_type()),
        ]);
        context
            .func
            .signature
            .returns
            .push(AbiParam::new(types::I64));
        let id = module.declare_function("escape", Linkage::Local, &context.func.signature)?;
        context.func.name = UserFuncName::user(0, id.as_u32());

        let mut builder_context = FunctionBuilderContext::new();
        let mut builder = FunctionBuilder::new(&mut context.func, &mut builder_context);
        let entry = builder.create_block();
        let header = builder.create_block();
        let check = builder.create_block();
        let load_flag = builder.create_block();
        let iterate = builder.create_block();
        let escaped = builder.create_block();
        let interior = builder.create_block();
        let cancelled = builder.create_block();
        builder.append_block_params_for_function_params(entry);
        builder.append_block_param(header, types::I32);
        builder.append_block_param(header, types::F64);
        builder.append_block_param(header, types::F64);

        builder.switch_to_block(entry);
        let real = builder.block_params(entry)[0];
        let imaginary = builder.block_params(entry)[1];
        let limit = builder.block_params(entry)[2];
        let flag_pointer = builder.block_params(entry)[3];
        let zero = builder.ins().iconst(types::I32, 0);
        let mask = builder.ins().iconst(types::I32, 63);
        let interior_result = builder.ins().iconst(types::I64, 0);
        let cancelled_result = builder.ins().iconst(types::I64, -1);
        let float_zero = builder.ins().f64const(0.0);
        let two = builder.ins().f64const(2.0);
        let four = builder.ins().f64const(4.0);
        builder
            .ins()
            .jump(header, &[zero.into(), float_zero.into(), float_zero.into()]);

        builder.switch_to_block(header);
        let iteration = builder.block_params(header)[0];
        let zr = builder.block_params(header)[1];
        let zi = builder.block_params(header)[2];
        let more = builder
            .ins()
            .icmp(IntCC::UnsignedLessThan, iteration, limit);
        builder.ins().brif(more, check, &[], interior, &[]);

        builder.switch_to_block(check);
        let masked_iteration = builder.ins().band(iteration, mask);
        let should_poll = builder.ins().icmp(IntCC::Equal, masked_iteration, zero);
        builder
            .ins()
            .brif(should_poll, load_flag, &[], iterate, &[]);

        builder.switch_to_block(load_flag);
        let flag = builder
            .ins()
            .atomic_load(types::I32, MemFlagsData::trusted(), flag_pointer);
        let stop = builder.ins().icmp(IntCC::NotEqual, flag, zero);
        builder.ins().brif(stop, cancelled, &[], iterate, &[]);

        builder.switch_to_block(iterate);
        let zr_squared = builder.ins().fmul(zr, zr);
        let zi_squared = builder.ins().fmul(zi, zi);
        let difference = builder.ins().fsub(zr_squared, zi_squared);
        let next_zr = builder.ins().fadd(difference, real);
        let twice_zr = builder.ins().fmul(two, zr);
        let product = builder.ins().fmul(twice_zr, zi);
        let next_zi = builder.ins().fadd(product, imaginary);
        let next_iteration = builder.ins().iadd_imm_u(iteration, 1);
        let next_zr_squared = builder.ins().fmul(next_zr, next_zr);
        let next_zi_squared = builder.ins().fmul(next_zi, next_zi);
        let magnitude_squared = builder.ins().fadd(next_zr_squared, next_zi_squared);
        let did_escape = builder
            .ins()
            .fcmp(FloatCC::GreaterThan, magnitude_squared, four);
        builder.ins().brif(
            did_escape,
            escaped,
            &[],
            header,
            &[next_iteration.into(), next_zr.into(), next_zi.into()],
        );

        builder.switch_to_block(escaped);
        let escaped_result = builder.ins().uextend(types::I64, next_iteration);
        builder.ins().return_(&[escaped_result]);
        builder.switch_to_block(interior);
        builder.ins().return_(&[interior_result]);
        builder.switch_to_block(cancelled);
        builder.ins().return_(&[cancelled_result]);
        builder.seal_all_blocks();
        builder.finalize(module.target_config());

        println!("Cranelift IR:\n{}", context.func.display());
        println!(
            "JIT optimization level: {:?}",
            module.isa().flags().opt_level()
        );
        module.define_function(id, &mut context)?;
        module.finalize_definitions()?;
        let code = module.get_finalized_function(id);
        // SAFETY: The host C ABI and F64/F64/I32/pointer -> I64 signature match EscapeFn.
        let function = unsafe { std::mem::transmute::<*const u8, EscapeFn>(code) };
        Ok(Self {
            module: Some(module),
            function,
        })
    }

    pub(crate) fn call(&self, real: f64, imaginary: f64, limit: u32, cancelled: &AtomicU32) -> i64 {
        // SAFETY: The signature matches; code and the aligned atomic flag stay alive during the call.
        unsafe { (self.function)(real, imaginary, limit, cancelled.as_ptr()) }
    }
}

// Releases executable memory only after the private function pointer can no longer be called.
impl Drop for JitEscape {
    fn drop(&mut self) {
        if let Some(module) = self.module.take() {
            // SAFETY: Calls borrow self synchronously; no call can outlive this owner.
            unsafe { module.free_memory() };
        }
    }
}

pub(crate) const CASES: [(f64, f64, u32, i64); 7] = [
    (0.0, 0.0, 1000, 0),
    (-1.0, 0.0, 1000, 0),
    (2.0, 0.0, 0, 0),
    (2.0, 0.0, 1, 0),
    (2.0, 0.0, 2, 2),
    (1.0, 1.0, 100, 2),
    (2.0, 0.0, u32::MAX, 2),
];

#[inline]
pub(crate) fn native_escape(real: f64, imaginary: f64, limit: u32, cancelled: &AtomicU32) -> i64 {
    match native::escape(real, imaginary, limit, cancelled) {
        native::Orbit::Interior => 0,
        native::Orbit::Escaped(iteration) => i64::from(iteration),
        native::Orbit::Cancelled => -1,
    }
}

#[allow(dead_code)] // Also compiled as a module by the benchmark.
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let escape = JitEscape::new()?;
    let cancelled = AtomicU32::new(0);
    for (real, imaginary, limit, expected) in CASES {
        let actual = escape.call(real, imaginary, limit, &cancelled);
        assert_eq!(actual, expected);
        assert_eq!(actual, native_escape(real, imaginary, limit, &cancelled));
        println!("escape({real}, {imaginary}, {limit}) = {actual}");
    }
    cancelled.store(1, Ordering::Relaxed);
    assert_eq!(escape.call(0.0, 0.0, u32::MAX, &cancelled), -1);
    println!("escape with cancellation requested = -1");
    println!("Native JIT calls matched all expected results.");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{sync::mpsc, thread, time::Duration};

    #[test]
    fn native_calls_handle_known_points_iteration_boundaries_and_unsigned_limits() {
        let escape = JitEscape::new().unwrap();
        let cancelled = AtomicU32::new(0);
        for (real, imaginary, limit, expected) in CASES {
            assert_eq!(escape.call(real, imaginary, limit, &cancelled), expected);
        }
        for real in [f64::NAN, f64::INFINITY] {
            assert_eq!(
                escape.call(real, 0.0, 10, &cancelled),
                native_escape(real, 0.0, 10, &cancelled)
            );
        }
        cancelled.store(1, Ordering::Relaxed);
        assert_eq!(escape.call(3.0, 0.0, 1, &cancelled), -1);
        assert_eq!(escape.call(0.0, 0.0, 0, &cancelled), 0);
    }

    #[test]
    fn native_grid_matches_rust_reference() {
        let escape = JitEscape::new().unwrap();
        let cancelled = AtomicU32::new(0);
        for limit in [0, 1, 2, 100] {
            for y in 0..=48 {
                for x in 0..=64 {
                    let real = -2.0 + f64::from(x) * 3.0 / 64.0;
                    let imaginary = -1.25 + f64::from(y) * 2.5 / 48.0;
                    assert_eq!(
                        escape.call(real, imaginary, limit, &cancelled),
                        native_escape(real, imaginary, limit, &cancelled),
                        "point ({real}, {imaginary}), limit {limit}",
                    );
                }
            }
        }
    }

    #[test]
    fn jit_cancels_inside_a_non_escaping_pixel() {
        let cancelled = AtomicU32::new(0);
        let (started, starting) = mpsc::sync_channel(0);
        let (finished, result) = mpsc::sync_channel(1);
        thread::scope(|scope| {
            scope.spawn(|| {
                let escape = JitEscape::new().unwrap();
                started.send(()).unwrap();
                finished
                    .send(escape.call(0.0, 0.0, u32::MAX, &cancelled))
                    .unwrap();
            });
            starting.recv_timeout(Duration::from_secs(5)).unwrap();
            thread::sleep(Duration::from_millis(10));
            cancelled.store(1, Ordering::Relaxed);
            assert_eq!(result.recv_timeout(Duration::from_secs(2)).unwrap(), -1);
        });
    }
}
