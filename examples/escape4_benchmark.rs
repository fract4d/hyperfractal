use cranelift::{
    codegen::ir::{BlockArg, MemFlagsData, UserFuncName},
    prelude::*,
};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{default_libcall_names, FuncId, Linkage, Module, ModuleError};
use std::{
    hint::black_box,
    sync::atomic::AtomicU32,
    time::{Duration, Instant},
};

#[path = "..\\src\\escape.rs"]
mod escape;
// Only the scalar IR definition is used outside tests, not its single-pixel wrapper.
#[cfg_attr(not(test), allow(dead_code))]
#[path = "..\\src\\jit.rs"]
mod jit;

type Points = [[f64; 2]; 4];
type Counts = Option<[u32; 4]>;
type Escape4Fn = unsafe extern "C" fn(*const [f64; 2], u32, *const u32, *mut u32) -> u32;

fn escape4(points: &Points, limit: u32, cancelled: &AtomicU32) -> Counts {
    let mut counts = [0; 4];
    for (point, count) in points.iter().zip(&mut counts) {
        match escape::escape(point[0], point[1], limit, cancelled) {
            escape::Orbit::Interior => {}
            escape::Orbit::Escaped(iteration) => *count = iteration,
            escape::Orbit::Cancelled => return None,
        }
    }
    Some(counts)
}

/// Owns scalar and two-vector four-point kernels in the same executable module.
struct JitEscape4 {
    module: Option<JITModule>,
    scalar: Escape4Fn,
    simd: Escape4Fn,
}

// Compiles the batch kernels once and keeps their code alive during synchronous calls.
impl JitEscape4 {
    fn new(opt_level: &str) -> Result<Self, Box<ModuleError>> {
        let builder = JITBuilder::with_flags(&[("opt_level", opt_level)], default_libcall_names())?;
        let mut module = JITModule::new(builder);
        let escape = jit::JitEscape::define(&mut module, false)?;
        let scalar = define_escape4(&mut module, Some(escape))?;
        let simd = define_escape4(&mut module, None)?;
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

    fn call(&self, simd: bool, points: &Points, limit: u32, cancelled: &AtomicU32) -> Counts {
        let mut counts = [0; 4];
        let function = if simd { self.simd } else { self.scalar };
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

fn grid(first: [f64; 2], last: [f64; 2], size: [u32; 2]) -> Vec<Points> {
    assert_eq!(size[0] % 4, 0);
    let mut batches = Vec::with_capacity((size[0] * size[1] / 4) as usize);
    for y in 0..size[1] {
        for x in (0..size[0]).step_by(4) {
            batches.push(std::array::from_fn(|lane| {
                [
                    first[0]
                        + (f64::from(x) + lane as f64 + 0.5) * (last[0] - first[0])
                            / f64::from(size[0]),
                    first[1] + (f64::from(y) + 0.5) * (last[1] - first[1]) / f64::from(size[1]),
                ]
            }));
        }
    }
    batches
}

fn measure(
    function: impl Fn(&Points) -> Counts,
    batches: &[Points],
    repeats: usize,
) -> (Duration, u64) {
    let function = black_box(function);
    let started = Instant::now();
    let mut checksum = 0u64;
    for _ in 0..repeats {
        for points in batches {
            let counts = black_box(function(black_box(points))).expect("Benchmark was cancelled");
            for count in counts {
                checksum = checksum.wrapping_add(u64::from(count));
            }
        }
    }
    black_box(checksum);
    (started.elapsed(), checksum)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let flag = AtomicU32::new(0);
    let initial = grid([-2.25, 1.3125], [1.25, -1.3125], [1024, 768]);
    let interior = grid([-0.2, -0.2], [0.2, 0.2], [64, 64]);
    let exterior = grid([2.5, -0.5], [3.5, 0.5], [128, 128]);
    let divergent = vec![[[3.0, 0.0], [0.0, 0.0], [2.0, 0.0], [-1.0, 0.0]]; 1024];
    println!("escape4: zero = interior; cancellation discards the whole batch.");
    println!("Four neighboring horizontal pixels per batch, except the divergent workload.");
    println!("Kernel-only release timings; nine rotating samples, median ms per pass.");
    for opt_level in ["none", "speed"] {
        let compiled = JitEscape4::new(opt_level)?;
        println!("\nCranelift opt_level={opt_level}");
        for (label, batches, limit) in [
            ("Initial view", initial.as_slice(), 1000),
            ("Initial view, low limit", initial.as_slice(), 100),
            ("Interior", interior.as_slice(), 1000),
            ("Immediate escape", exterior.as_slice(), 1000),
            ("Divergent lanes", divergent.as_slice(), 1000),
        ] {
            for points in batches {
                let expected = escape4(points, limit, &flag);
                assert_eq!(compiled.call(false, points, limit, &flag), expected);
                assert_eq!(compiled.call(true, points, limit, &flag), expected);
            }
            let calibration = measure(
                |p| escape4(p, black_box(limit), black_box(&flag)),
                batches,
                1,
            )
            .0
            .as_secs_f64();
            assert!(calibration > 0.0, "Benchmark calibration was too short");
            let repeats = (0.1 / calibration).ceil().clamp(1.0, 100_000.0) as usize;
            let mut times: [Vec<f64>; 3] = std::array::from_fn(|_| Vec::with_capacity(9));
            for sample in 0..9 {
                let mut checksums = [0; 3];
                for offset in 0..3 {
                    let implementation = (sample + offset) % 3;
                    let (duration, checksum) = match implementation {
                        0 => measure(
                            |p| escape4(p, black_box(limit), black_box(&flag)),
                            batches,
                            repeats,
                        ),
                        1 => measure(
                            |p| compiled.call(false, p, black_box(limit), black_box(&flag)),
                            batches,
                            repeats,
                        ),
                        _ => measure(
                            |p| compiled.call(true, p, black_box(limit), black_box(&flag)),
                            batches,
                            repeats,
                        ),
                    };
                    times[implementation].push(duration.as_secs_f64() * 1000.0 / repeats as f64);
                    checksums[implementation] = checksum;
                }
                assert_eq!(checksums[0], checksums[1]);
                assert_eq!(checksums[0], checksums[2]);
            }
            for samples in &mut times {
                samples.sort_by(f64::total_cmp);
            }
            println!(
                "{label}: {} points, limit={limit}, repeats={repeats}\n\
                 Rust={:.4} ms, scalar JIT={:.4} ms, SIMD JIT={:.4} ms\n\
                 SIMD speedup: Rust/SIMD={:.3}x, scalar JIT/SIMD={:.3}x\n\
                 ranges: Rust={:.4}..{:.4}, scalar={:.4}..{:.4}, SIMD={:.4}..{:.4} ms",
                batches.len() * 4,
                times[0][4],
                times[1][4],
                times[2][4],
                times[0][4] / times[2][4],
                times[1][4] / times[2][4],
                times[0][0],
                times[0][8],
                times[1][0],
                times[1][8],
                times[2][0],
                times[2][8],
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        sync::{atomic::Ordering, mpsc},
        thread,
    };

    #[test]
    fn mixed_lanes_boundaries_and_nonfinite_inputs_match() {
        for opt_level in ["none", "speed"] {
            let compiled = JitEscape4::new(opt_level).unwrap();
            let flag = AtomicU32::new(0);
            let points = [[3.0, 0.0], [2.0, 0.0], [0.0, 0.0], [1.0, 1.0]];
            for limit in [0, 1, 2, 63, 64, 65, 1000] {
                let expected = escape4(&points, limit, &flag);
                assert_eq!(compiled.call(false, &points, limit, &flag), expected);
                assert_eq!(compiled.call(true, &points, limit, &flag), expected);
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
                    assert_eq!(compiled.call(false, &points, limit, &flag), expected);
                    assert_eq!(compiled.call(true, &points, limit, &flag), expected);
                }
            }
            flag.store(1, Ordering::Relaxed);
            assert_eq!(escape4(&points, 0, &flag), Some([0; 4]));
            assert_eq!(escape4(&points, 100, &flag), None);
            for simd in [false, true] {
                assert_eq!(compiled.call(simd, &points, 0, &flag), Some([0; 4]));
                assert_eq!(compiled.call(simd, &points, 100, &flag), None);
            }
        }
    }

    #[test]
    fn grids_and_lane_permutations_match() {
        let batches = grid([-2.0, -1.25], [1.0, 1.25], [68, 49]);
        let flag = AtomicU32::new(0);
        for opt_level in ["none", "speed"] {
            let compiled = JitEscape4::new(opt_level).unwrap();
            for limit in [0, 1, 2, 100] {
                for points in &batches {
                    for shift in 0..4 {
                        let points = std::array::from_fn(|i| points[(i + shift) % 4]);
                        let expected = escape4(&points, limit, &flag);
                        assert_eq!(compiled.call(false, &points, limit, &flag), expected);
                        assert_eq!(compiled.call(true, &points, limit, &flag), expected);
                    }
                }
            }
        }
    }

    #[test]
    fn cancellation_interrupts_each_implementation_inside_a_batch() {
        for implementation in 0..3 {
            let flag = AtomicU32::new(0);
            let (started, starting) = mpsc::sync_channel(0);
            let (finished, result) = mpsc::sync_channel(1);
            thread::scope(|scope| {
                scope.spawn(|| {
                    let compiled = JitEscape4::new("speed").unwrap();
                    let points = [[3.0, 0.0], [0.0, 0.0], [2.0, 0.0], [-1.0, 0.0]];
                    started.send(()).unwrap();
                    let counts = if implementation == 0 {
                        escape4(&points, u32::MAX, &flag)
                    } else {
                        compiled.call(implementation == 2, &points, u32::MAX, &flag)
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
