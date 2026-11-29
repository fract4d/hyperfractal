//! Reference scalar and SIMD four-point Cranelift escape kernels.

use cranelift::{
    codegen::ir::{BlockArg, MemFlagsData, UserFuncName},
    prelude::*,
};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{default_libcall_names, FuncId, Linkage, Module, ModuleError};
use std::sync::atomic::AtomicU32;

use crate::{
    escape::{Counts, Fractal, Points},
    jit,
};
type Escape4Fn = unsafe extern "C" fn(*const [f64; 2], u32, *const u32, *mut u32) -> u32;

/// Owns scalar and two-vector four-point kernels in the same executable module.
pub(crate) struct JitEscape4 {
    module: Option<JITModule>,
    scalar: Escape4Fn,
    simd: Escape4Fn,
}

// Compiles the batch kernels once and keeps their code alive during synchronous calls.
impl JitEscape4 {
    pub(crate) fn new(fractal: Fractal, opt_level: &str) -> Result<Self, Box<ModuleError>> {
        let builder = JITBuilder::with_flags(&[("opt_level", opt_level)], default_libcall_names())?;
        let mut module = JITModule::new(builder);
        let escape = jit::JitEscape::define(&mut module, fractal, false)?;
        let scalar = define_escape4(&mut module, Some(escape), fractal)?;
        let simd = define_escape4(&mut module, None, fractal)?;
        module.finalize_definitions()?;
        // SAFETY: Both definitions use the host C ABI and the exact Escape4Fn signature.
        let scalar = unsafe {
            std::mem::transmute::<*const u8, Escape4Fn>(module.get_finalized_function(scalar))
        };
        // SAFETY: The SIMD implementation has the same pointer-based ABI, not a vector ABI.
        let simd = unsafe {
            std::mem::transmute::<*const u8, Escape4Fn>(module.get_finalized_function(simd))
        };
        Ok(Self {
            module: Some(module),
            scalar,
            simd,
        })
    }

    /// Selects a callable once while borrowing its executable-memory owner.
    pub(crate) fn evaluator(&self, simd: bool) -> impl Fn(&Points, u32, &AtomicU32) -> Counts + '_ {
        let function = if simd { self.simd } else { self.scalar };
        move |points, limit, cancelled| self.call(function, points, limit, cancelled)
    }

    fn call(
        &self,
        function: Escape4Fn,
        points: &Points,
        limit: u32,
        cancelled: &AtomicU32,
    ) -> Counts {
        let mut counts = [0; 4];
        // SAFETY: Code, four input points, four output slots, and the aligned atomic
        // remain alive for the call; the input and output buffers do not overlap.
        let status = unsafe {
            function(
                points.as_ptr(),
                limit,
                cancelled.as_ptr(),
                counts.as_mut_ptr(),
            )
        };
        match status {
            0 => Some(counts),
            1 => None,
            _ => panic!("Invalid JIT escape4 status: {status}"),
        }
    }
}

// Frees both kernels only after no borrowed call can still be running.
impl Drop for JitEscape4 {
    fn drop(&mut self) {
        if let Some(module) = self.module.take() {
            // SAFETY: Private function pointers never outlive this owner.
            unsafe { module.free_memory() };
        }
    }
}

fn define_escape4(
    module: &mut JITModule,
    scalar: Option<FuncId>,
    fractal: Fractal,
) -> Result<FuncId, Box<ModuleError>> {
    let mut context = module.make_context();
    context.func.signature = module.make_signature();
    let pointer = module.target_config().pointer_type();
    for ty in [pointer, types::I32, pointer, pointer] {
        context.func.signature.params.push(AbiParam::new(ty));
    }
    context
        .func
        .signature
        .returns
        .push(AbiParam::new(types::I32));
    let name = if scalar.is_some() {
        "escape4_scalar"
    } else {
        "escape4_simd"
    };
    let id = module.declare_function(name, Linkage::Local, &context.func.signature)?;
    context.func.name = UserFuncName::user(0, id.as_u32());
    let scalar = scalar.map(|id| module.declare_func_in_func(id, &mut context.func));
    let mut builder_context = FunctionBuilderContext::new();
    let mut b = FunctionBuilder::new(&mut context.func, &mut builder_context);
    let entry = b.create_block();
    let cancelled = b.create_block();
    b.append_block_params_for_function_params(entry);
    b.switch_to_block(entry);
    let inputs = b.block_params(entry)[0];
    let limit = b.block_params(entry)[1];
    let flag = b.block_params(entry)[2];
    let outputs = b.block_params(entry)[3];
    let zero = b.ins().iconst(types::I32, 0);

    if let Some(function) = scalar {
        let minus_one = b.ins().iconst(types::I64, -1);
        for index in 0..4 {
            let real = b
                .ins()
                .load(types::F64, MemFlagsData::trusted(), inputs, index * 16);
            let imaginary =
                b.ins()
                    .load(types::F64, MemFlagsData::trusted(), inputs, index * 16 + 8);
            let call = b.ins().call(function, &[real, imaginary, limit, flag]);
            let result = b.inst_results(call)[0];
            let stop = b.ins().icmp(IntCC::Equal, result, minus_one);
            let next = b.create_block();
            b.ins().brif(stop, cancelled, &[], next, &[]);
            b.switch_to_block(next);
            let count = b.ins().ireduce(types::I32, result);
            b.ins()
                .store(MemFlagsData::trusted(), count, outputs, index * 4);
        }
        b.ins().return_(&[zero]);
    } else {
        let header = b.create_block();
        let check = b.create_block();
        let poll = b.create_block();
        let iterate = b.create_block();
        let finished = b.create_block();
        b.append_block_param(header, types::I32);
        for _ in 0..2 {
            for ty in [types::F64X2, types::F64X2, types::I64X2, types::I64X2] {
                b.append_block_param(header, ty);
            }
        }
        let float_zero = b.ins().f64const(0.0);
        let vector_zero = b.ins().splat(types::F64X2, float_zero);
        let integer_zero = b.ins().iconst(types::I64, 0);
        let counts_zero = b.ins().splat(types::I64X2, integer_zero);
        let minus_one = b.ins().iconst(types::I64, -1);
        let active = b.ins().splat(types::I64X2, minus_one);
        let two = b.ins().f64const(2.0);
        let two = b.ins().splat(types::F64X2, two);
        let four = b.ins().f64const(4.0);
        let four = b.ins().splat(types::F64X2, four);
        let mut coordinates = Vec::with_capacity(2);
        for pair in 0..2 {
            let mut load_pair = |offset| {
                let first = b
                    .ins()
                    .load(types::F64, MemFlagsData::trusted(), inputs, offset);
                let second = b
                    .ins()
                    .load(types::F64, MemFlagsData::trusted(), inputs, offset + 16);
                let vector = b.ins().splat(types::F64X2, first);
                b.ins().insertlane(vector, second, 1)
            };
            coordinates.push([load_pair(pair * 32), load_pair(pair * 32 + 8)]);
        }
        b.ins().jump(
            header,
            &[
                zero.into(),
                vector_zero.into(),
                vector_zero.into(),
                active.into(),
                counts_zero.into(),
                vector_zero.into(),
                vector_zero.into(),
                active.into(),
                counts_zero.into(),
            ],
        );

        b.switch_to_block(header);
        let state = b.block_params(header).to_vec();
        let iteration = state[0];
        let more = b.ins().icmp(IntCC::UnsignedLessThan, iteration, limit);
        let alive0 = b.ins().vany_true(state[3]);
        let alive1 = b.ins().vany_true(state[7]);
        let alive = b.ins().bor(alive0, alive1);
        let more = b.ins().band(more, alive);
        b.ins().brif(more, check, &[], finished, &[]);

        b.switch_to_block(check);
        let masked = b.ins().band_imm_u(iteration, 63);
        let should_poll = b.ins().icmp(IntCC::Equal, masked, zero);
        b.ins().brif(should_poll, poll, &[], iterate, &[]);
        b.switch_to_block(poll);
        let stop = b
            .ins()
            .atomic_load(types::I32, MemFlagsData::trusted(), flag);
        let stop = b.ins().icmp(IntCC::NotEqual, stop, zero);
        b.ins().brif(stop, cancelled, &[], iterate, &[]);

        b.switch_to_block(iterate);
        let next_iteration = b.ins().iadd_imm_u(iteration, 1);
        let wide_iteration = b.ins().uextend(types::I64, next_iteration);
        let iteration_vector = b.ins().splat(types::I64X2, wide_iteration);
        let mut next_state = vec![next_iteration.into()];
        for (pair, [real, imaginary]) in coordinates.into_iter().enumerate() {
            let base = 1 + pair * 4;
            let zr = state[base];
            let zi = state[base + 1];
            let active = state[base + 2];
            let counts = state[base + 3];
            let (zr, zi) = if fractal == Fractal::BurningShip {
                (b.ins().fabs(zr), b.ins().fabs(zi))
            } else {
                (zr, zi)
            };
            let zr_squared = b.ins().fmul(zr, zr);
            let zi_squared = b.ins().fmul(zi, zi);
            let difference = b.ins().fsub(zr_squared, zi_squared);
            let next_zr = b.ins().fadd(difference, real);
            let twice_zr = b.ins().fmul(two, zr);
            let product = b.ins().fmul(twice_zr, zi);
            let next_zi = b.ins().fadd(product, imaginary);
            let zr_squared = b.ins().fmul(next_zr, next_zr);
            let zi_squared = b.ins().fmul(next_zi, next_zi);
            let magnitude = b.ins().fadd(zr_squared, zi_squared);
            let escaped = b.ins().fcmp(FloatCC::GreaterThan, magnitude, four);
            let newly_escaped = b.ins().band(active, escaped);
            let counts = b.ins().bitselect(newly_escaped, iteration_vector, counts);
            let active = b.ins().band_not(active, escaped);
            // Freeze finished lanes so their state cannot overflow while partners continue.
            let float_mask = b.ins().bitcast(types::F64X2, MemFlagsData::new(), active);
            let next_zr = b.ins().bitselect(float_mask, next_zr, vector_zero);
            let next_zi = b.ins().bitselect(float_mask, next_zi, vector_zero);
            next_state.extend([next_zr, next_zi, active, counts].map(BlockArg::from));
        }
        b.ins().jump(header, &next_state);

        b.switch_to_block(finished);
        for (pair, offset) in [0_i32, 8].into_iter().enumerate() {
            for lane in 0..2 {
                let count = b.ins().extractlane(state[4 + pair * 4], lane);
                let count = b.ins().ireduce(types::I32, count);
                b.ins().store(
                    MemFlagsData::trusted(),
                    count,
                    outputs,
                    offset + i32::from(lane) * 4,
                );
            }
        }
        b.ins().return_(&[zero]);
    }
    b.switch_to_block(cancelled);
    let status = b.ins().iconst(types::I32, 1);
    b.ins().return_(&[status]);
    b.seal_all_blocks();
    b.finalize(module.target_config());
    module.define_function(id, &mut context)?;
    Ok(id)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        sync::{atomic::Ordering, mpsc},
        thread,
        time::Duration,
    };

    #[test]
    fn mixed_lanes_boundaries_and_nonfinite_inputs_match() {
        for fractal in Fractal::ALL {
            let escape4 = fractal.escape4();
            for opt_level in ["none", "speed"] {
                let compiled = JitEscape4::new(fractal, opt_level).unwrap();
                let scalar = compiled.evaluator(false);
                let simd = compiled.evaluator(true);
                let flag = AtomicU32::new(0);
                let points = [[3.0, 0.0], [2.0, 0.0], [0.0, 0.0], [1.0, 1.0]];
                for limit in [0, 1, 2, 63, 64, 65, 1000] {
                    let expected = escape4(&points, limit, &flag);
                    assert_eq!(scalar(&points, limit, &flag), expected);
                    assert_eq!(simd(&points, limit, &flag), expected);
                }
                assert_eq!(escape4(&points, 2, &flag), Some([1, 2, 0, 2]));
                for points in [
                    [
                        [f64::NAN, 0.0],
                        [f64::INFINITY, 0.0],
                        [0.0, f64::NEG_INFINITY],
                        [f64::MAX, 0.0],
                    ],
                    [[3.0, 0.0], [2.0, 0.0], [1.0, 1.0], [-3.0, 0.0]],
                ] {
                    for limit in [1, 2, 100, u32::MAX] {
                        // NaN lanes never escape, so use a bounded limit for that batch.
                        if points[0][0].is_nan() && limit == u32::MAX {
                            continue;
                        }
                        let expected = escape4(&points, limit, &flag);
                        assert_eq!(scalar(&points, limit, &flag), expected);
                        assert_eq!(simd(&points, limit, &flag), expected);
                    }
                }
                let ship_points = [[-1.0, -1.0], [-1.0, 1.0], [-1.5, -0.5], [3.0, 0.0]];
                for generated in [&scalar, &simd] {
                    assert_eq!(
                        generated(&ship_points, 100, &flag),
                        escape4(&ship_points, 100, &flag)
                    );
                }
                flag.store(1, Ordering::Relaxed);
                assert_eq!(escape4(&points, 0, &flag), Some([0; 4]));
                assert_eq!(escape4(&points, 100, &flag), None);
                for generated in [&scalar, &simd] {
                    assert_eq!(generated(&points, 0, &flag), Some([0; 4]));
                    assert_eq!(generated(&points, 100, &flag), None);
                }
            }
        }
    }

    #[test]
    fn grids_and_lane_permutations_match() {
        let batches: Vec<Points> = (0..49)
            .flat_map(|y| {
                (0..68).step_by(4).map(move |x| {
                    std::array::from_fn(|lane| {
                        [
                            -2.0 + (f64::from(x) + lane as f64 + 0.5) * 3.0 / 68.0,
                            -1.25 + (f64::from(y) + 0.5) * 2.5 / 49.0,
                        ]
                    })
                })
            })
            .collect();
        let flag = AtomicU32::new(0);
        for fractal in Fractal::ALL {
            let escape4 = fractal.escape4();
            for opt_level in ["none", "speed"] {
                let compiled = JitEscape4::new(fractal, opt_level).unwrap();
                let scalar = compiled.evaluator(false);
                let simd = compiled.evaluator(true);
                for limit in [0, 1, 2, 100] {
                    for points in &batches {
                        for shift in 0..4 {
                            let points = std::array::from_fn(|i| points[(i + shift) % 4]);
                            let expected = escape4(&points, limit, &flag);
                            assert_eq!(scalar(&points, limit, &flag), expected);
                            assert_eq!(simd(&points, limit, &flag), expected);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn cancellation_interrupts_each_implementation_inside_a_batch() {
        for fractal in Fractal::ALL {
            let escape4 = fractal.escape4();
            for implementation in 0..3 {
                let flag = AtomicU32::new(0);
                let (started, starting) = mpsc::sync_channel(0);
                let (finished, result) = mpsc::sync_channel(1);
                thread::scope(|scope| {
                    scope.spawn(|| {
                        let compiled = JitEscape4::new(fractal, "speed").unwrap();
                        let generated = compiled.evaluator(implementation == 2);
                        let points = [[3.0, 0.0], [0.0, 0.0], [2.0, 0.0], [-1.0, 0.0]];
                        started.send(()).unwrap();
                        let counts = if implementation == 0 {
                            escape4(&points, u32::MAX, &flag)
                        } else {
                            generated(&points, u32::MAX, &flag)
                        };
                        finished.send(counts).unwrap();
                    });
                    starting.recv_timeout(Duration::from_secs(5)).unwrap();
                    thread::sleep(Duration::from_millis(10));
                    flag.store(1, Ordering::Relaxed);
                    assert_eq!(result.recv_timeout(Duration::from_secs(2)).unwrap(), None);
                });
            }
        }
    }
}
