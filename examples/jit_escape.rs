use cranelift::{codegen::ir::UserFuncName, prelude::*};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{default_libcall_names, Linkage, Module, ModuleError};

type EscapeFn = unsafe extern "C" fn(f64, f64, u32) -> u32;

/// Owns executable memory and the escape function compiled into it.
struct JitEscape {
    module: Option<JITModule>,
    function: EscapeFn,
}

// Builds the Mandelbrot loop in Cranelift IR and invokes its native implementation.
impl JitEscape {
    fn new() -> Result<Self, Box<ModuleError>> {
        let mut module = JITModule::new(JITBuilder::new(default_libcall_names())?);
        let mut context = module.make_context();
        context.func.signature = module.make_signature();
        context.func.signature.params.extend([
            AbiParam::new(types::F64),
            AbiParam::new(types::F64),
            AbiParam::new(types::I32),
        ]);
        context
            .func
            .signature
            .returns
            .push(AbiParam::new(types::I32));
        let id = module.declare_function("escape", Linkage::Local, &context.func.signature)?;
        context.func.name = UserFuncName::user(0, id.as_u32());

        let mut builder_context = FunctionBuilderContext::new();
        let mut builder = FunctionBuilder::new(&mut context.func, &mut builder_context);
        let entry = builder.create_block();
        let header = builder.create_block();
        let iterate = builder.create_block();
        let escaped = builder.create_block();
        let interior = builder.create_block();
        builder.append_block_params_for_function_params(entry);
        builder.append_block_param(header, types::I32);
        builder.append_block_param(header, types::F64);
        builder.append_block_param(header, types::F64);

        builder.switch_to_block(entry);
        let real = builder.block_params(entry)[0];
        let imaginary = builder.block_params(entry)[1];
        let limit = builder.block_params(entry)[2];
        let zero = builder.ins().iconst(types::I32, 0);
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
        builder.ins().brif(more, iterate, &[], interior, &[]);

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
        builder.ins().return_(&[next_iteration]);
        builder.switch_to_block(interior);
        builder.ins().return_(&[zero]);
        builder.seal_all_blocks();
        builder.finalize(module.target_config());

        println!("Cranelift IR:\n{}", context.func.display());
        module.define_function(id, &mut context)?;
        module.finalize_definitions()?;
        let code = module.get_finalized_function(id);
        // SAFETY: The host C ABI and F64/F64/I32 -> I32 signature match EscapeFn.
        let function = unsafe { std::mem::transmute::<*const u8, EscapeFn>(code) };
        Ok(Self {
            module: Some(module),
            function,
        })
    }

    fn call(&self, real: f64, imaginary: f64, limit: u32) -> u32 {
        // SAFETY: The signature matches, and self owns the finalized code throughout this call.
        unsafe { (self.function)(real, imaginary, limit) }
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

const CASES: [(f64, f64, u32, u32); 7] = [
    (0.0, 0.0, 1000, 0),
    (-1.0, 0.0, 1000, 0),
    (2.0, 0.0, 0, 0),
    (2.0, 0.0, 1, 0),
    (2.0, 0.0, 2, 2),
    (1.0, 1.0, 100, 2),
    (2.0, 0.0, u32::MAX, 2),
];

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let escape = JitEscape::new()?;
    for (real, imaginary, limit, expected) in CASES {
        let actual = escape.call(real, imaginary, limit);
        assert_eq!(actual, expected);
        println!("escape({real}, {imaginary}, {limit}) = {actual}");
    }
    println!("Native JIT calls matched all expected results.");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rust_escape(real: f64, imaginary: f64, limit: u32) -> u32 {
        let (mut zr, mut zi) = (0.0, 0.0);
        for iteration in 0..limit {
            (zr, zi) = (zr * zr - zi * zi + real, 2.0 * zr * zi + imaginary);
            if zr * zr + zi * zi > 4.0 {
                return iteration + 1;
            }
        }
        0
    }

    #[test]
    fn native_calls_handle_known_points_iteration_boundaries_and_unsigned_limits() {
        let escape = JitEscape::new().unwrap();
        for (real, imaginary, limit, expected) in CASES {
            assert_eq!(escape.call(real, imaginary, limit), expected);
        }
        for real in [f64::NAN, f64::INFINITY] {
            assert_eq!(escape.call(real, 0.0, 10), rust_escape(real, 0.0, 10));
        }
    }

    #[test]
    fn native_grid_matches_rust_reference() {
        let escape = JitEscape::new().unwrap();
        for limit in [0, 1, 2, 100] {
            for y in 0..=48 {
                for x in 0..=64 {
                    let real = -2.0 + f64::from(x) * 3.0 / 64.0;
                    let imaginary = -1.25 + f64::from(y) * 2.5 / 48.0;
                    assert_eq!(
                        escape.call(real, imaginary, limit),
                        rust_escape(real, imaginary, limit),
                        "point ({real}, {imaginary}), limit {limit}",
                    );
                }
            }
        }
    }
}
