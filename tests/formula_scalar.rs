//! Tests scalar JIT orbit results, runtime errors, and cancellation.

use hyperfractal::compiler::{
    analyze, parse,
    scalar::{Context, Kernel, OrbitResult, Status, FATE_INSIDE},
    typed::{Constant, Definition, FormulaKind},
    Limits,
};
use serde_json::Value;
use std::{
    collections::BTreeMap,
    fs,
    path::PathBuf,
    sync::{
        atomic::{AtomicU32, Ordering},
        mpsc, Arc,
    },
    thread,
    time::Duration,
};

fn definition(source: &str) -> Definition {
    let parsed = parse(source, &Limits::default()).unwrap();
    analyze(&parsed.formulas[0], &parsed.source, FormulaKind::Orbit).unwrap()
}
fn library(entry: &str) -> Definition {
    let source = fs::read_to_string(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("formulas")
            .join("gf4d.frm"),
    )
    .unwrap();
    let parsed = parse(&source, &Limits::default()).unwrap();
    let formula = parsed
        .formulas
        .iter()
        .find(|formula| formula.name == entry)
        .unwrap();
    analyze(formula, &parsed.source, FormulaKind::Orbit).unwrap()
}
fn evaluate(source: &str, context: Context) -> OrbitResult {
    let definition = definition(source);
    let bindings = definition.default_bindings().unwrap();
    let kernel = Kernel::compile(&bindings).unwrap();
    let parameters = kernel.parameter_block(&bindings).unwrap();
    kernel
        .call(&context, &parameters, &AtomicU32::new(0))
        .unwrap()
}
fn expression(expression: &str) -> OrbitResult {
    evaluate(
        &format!("t {{\ninit:\n z={expression}\nbailout:\n false\n}}"),
        Context::default(),
    )
}
fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 1.0e-12 * expected.abs().max(1.0),
        "{actual} != {expected}"
    );
}
fn reference(context: Context, ship: bool, bailout: f64) -> (Status, i32, u64, [f64; 2]) {
    let [mut real, mut imaginary] = context.zwpixel;
    let mut counter = 0;
    let mut steps = 0;
    loop {
        steps += 1;
        if ship {
            real = real.abs();
            imaginary = imaginary.abs();
        }
        let next_real = real * real - imaginary * imaginary + context.pixel[0];
        let next_imaginary = imaginary * real + real * imaginary + context.pixel[1];
        real = next_real;
        imaginary = next_imaginary;
        let continues = real * real + imaginary * imaginary < bailout;
        if !continues {
            break;
        }
        counter += 1;
        if counter >= context.maxiter {
            break;
        }
    }
    let status = if counter >= context.maxiter {
        Status::Interior
    } else {
        Status::Escaped
    };
    (status, counter, steps, [real, imaginary])
}

#[test]
fn bundled_orbits_match_scalar_states_and_legacy_boundaries() {
    for (name, ship) in [("Mandelbrot", false), ("Burning Ship", true)] {
        let definition = library(name);
        let mut bindings = definition.default_bindings().unwrap();
        let kernel = Kernel::compile(&bindings).unwrap();
        assert!(!kernel.ir().contains("call_indirect"));
        let bailout = definition
            .parameters()
            .iter()
            .find(|p| p.name == "@bailout")
            .unwrap()
            .id;
        for limit in [0, 1, 2, 20] {
            for y in -8..=8 {
                for x in -12..=8 {
                    let context = Context {
                        pixel: [f64::from(x) / 4.0, f64::from(y) / 4.0],
                        maxiter: limit,
                        ..Context::default()
                    };
                    let parameters = kernel.parameter_block(&bindings).unwrap();
                    let result = kernel
                        .call(&context, &parameters, &AtomicU32::new(0))
                        .unwrap();
                    let expected = reference(context, ship, 4.0);
                    assert_eq!(
                        (result.status, result.numiter, result.steps),
                        (expected.0, expected.1, expected.2)
                    );
                    assert_eq!(result.z, expected.3, "{name}: {:?}", context.pixel);
                    assert_eq!(result.inside, result.status == Status::Interior);
                    assert_eq!(result.fate, if result.inside { FATE_INSIDE } else { 0 });
                }
            }
        }
        let context = Context {
            pixel: [2.0, 0.0],
            maxiter: 3,
            ..Context::default()
        };
        let parameters = kernel.parameter_block(&bindings).unwrap();
        let boundary = kernel
            .call(&context, &parameters, &AtomicU32::new(0))
            .unwrap();
        assert_eq!(
            (boundary.status, boundary.numiter, boundary.steps),
            (Status::Escaped, 0, 1)
        );
        bindings.set_value(bailout, Constant::Float(9.0)).unwrap();
        let changed = kernel.parameter_block(&bindings).unwrap();
        let result = kernel.call(&context, &changed, &AtomicU32::new(0)).unwrap();
        assert_eq!((result.numiter, result.steps), (1, 2));
        assert_eq!(
            kernel
                .call(&context, &parameters, &AtomicU32::new(0))
                .unwrap(),
            boundary
        );
        let nonfinite = Context {
            pixel: [f64::NAN, 0.0],
            ..context
        };
        assert_eq!(
            kernel
                .call(&nonfinite, &parameters, &AtomicU32::new(0))
                .unwrap()
                .status,
            Status::Escaped
        );
    }
}

#[test]
fn function_specializations_have_independent_owners_and_fixed_calls() {
    let definition=definition("t {\ninit:\n z=#pixel\nloop:\n z=@f(z)\nbailout:\n false\ndefault:\n func f\n default=sin\n endfunc\n}");
    let function = definition.function_parameters()[0].id;
    let metadata = definition.function_parameters().to_vec();
    let mut bindings = definition.default_bindings().unwrap();
    let sine = Kernel::compile(&bindings).unwrap();
    let sine_values = sine.parameter_block(&bindings).unwrap();
    bindings.set_function(function, "cos").unwrap();
    assert!(sine.parameter_block(&bindings).is_err());
    let cosine = Kernel::compile(&bindings).unwrap();
    let cosine_values = cosine.parameter_block(&bindings).unwrap();
    assert_eq!(definition.function_parameters(), metadata);
    let context = Context {
        pixel: [0.5, 0.25],
        ..Context::default()
    };
    let stop = AtomicU32::new(0);
    let a = sine.call(&context, &sine_values, &stop).unwrap();
    let b = cosine.call(&context, &cosine_values, &stop).unwrap();
    close(a.z[0], 0.5f64.sin() * 0.25f64.cosh());
    close(a.z[1], 0.5f64.cos() * 0.25f64.sinh());
    close(b.z[0], 0.5f64.cos() * 0.25f64.cosh());
    close(b.z[1], -(0.5f64.sin() * 0.25f64.sinh()));
    assert_ne!(a.z, b.z);
    assert!(!sine.ir().contains("call_indirect"));
    assert!(!cosine.ir().contains("call_indirect"));
    drop(cosine);
    drop(bindings);
    drop(definition);
    assert_eq!(sine.call(&context, &sine_values, &stop).unwrap(), a);
}

#[test]
fn ssa_control_flow_projection_stores_and_side_effects_are_preserved() {
    let source="t {\ninit:\n int n=0\n int sum=0\n while n<3\n if n==1\n int local=7\n int m=0\n while m<2\n local=local+1\n m=m+1\n endwhile\n sum=sum+local\n else\n sum=sum+local+1\n endif\n n=n+1\n endwhile\n int a=0\n int b=0\n false && ((a=3)>0)\n true || ((b=4)>0)\n int short=a+b\n int v=(a=1)+(a=2)\n a=b=v\n z=(n,sum)\n real(z)=real(z=(3,4))+imag(z)\nbailout:\n false\nfinal:\n #index=short*100000+n*10000+sum*1000+a*100+b*10+v\n #fate=7\n #solid=true\n #inside=true\n}";
    let result = evaluate(source, Context::default());
    assert_eq!(result.z, [7.0, 4.0]);
    assert_eq!(result.index, 50333.0);
    assert_eq!(result.status, Status::Escaped);
    assert!(result.inside && result.solid);
    assert_eq!(result.fate, 7 | FATE_INSIDE);
    let conditional = evaluate(
        "t {\ninit:\n if (0,1)\n z=(5,6)\n else\n z=0\n endif\nbailout:\n false\n}",
        Context::default(),
    );
    assert_eq!(conditional.z, [5.0, 6.0]);
    let count = evaluate(
        "t {\ninit:\n #numiter=10\nbailout:\n false\nfinal:\n #index=#numiter\n #numiter=12\n}",
        Context {
            maxiter: 3,
            ..Context::default()
        },
    );
    assert_eq!(
        (count.status, count.numiter, count.steps),
        (Status::Interior, 12, 1)
    );
    assert_eq!(count.index, 10.0);
}

#[test]
fn coercions_elementary_math_and_nonfinite_domains_are_explicit() {
    for (code, expected) in [
        ("(1,2)*(3,4)", [-5.0, 10.0]),
        ("(1,2)/(3,4)", [0.44, 0.08]),
        ("sqr((1,2))", [-3.0, 4.0]),
        ("abs((-2,-3))", [2.0, 3.0]),
        ("flip((1,2))", [2.0, 1.0]),
        ("conj((1,2))", [1.0, -2.0]),
        ("real2((2,3))", [4.0, 0.0]),
        ("imag2((2,3))", [9.0, 0.0]),
        ("cmag((3,4))", [25.0, 0.0]),
        ("cabs((3,4))", [5.0, 0.0]),
        ("recip((3,4))", [0.12, -0.16]),
        ("atan2((0,1))", [std::f64::consts::FRAC_PI_2, 0.0]),
        ("min2((2,3))", [4.0, 0.0]),
        ("max2((2,3))", [9.0, 0.0]),
        ("manhattan((-2,3))", [5.0, 0.0]),
        ("manhattanish((-2,3))", [1.0, 0.0]),
        ("manhattanish2((2,3))", [169.0, 0.0]),
        ("bool((0,1))", [1.0, 0.0]),
        ("((1,999)<(2,-999))", [1.0, 0.0]),
        ("((1,2)==(1,3))", [0.0, 0.0]),
        ("round(-1.8)", [-1.0, 0.0]),
        ("round((-1.8,2.6))", [-1.0, 3.0]),
        ("floor((-1.2,2.6))", [-2.0, 2.0]),
        ("ceil((-1.2,2.6))", [-1.0, 3.0]),
        ("trunc((-1.8,2.6))", [-1.0, 2.0]),
        ("2147483647+1", [-2147483648.0, 0.0]),
        ("sqrt((-4,-0.0))", [0.0, 2.0]),
        ("exp((0,0))", [1.0, 0.0]),
        ("(0,0)^(0,0)", [0.0, 0.0]),
        ("2.0^3.0", [8.0, 0.0]),
    ] {
        let result = expression(code);
        assert_eq!(result.status, Status::Escaped, "{code}");
        close(result.z[0], expected[0]);
        close(result.z[1], expected[1]);
    }
    assert!(expression("log(-1.0)").z[0].is_nan());
    assert!(expression("1.0/0.0").z[0].is_infinite());
    assert_eq!(
        expression("min(0.0,-0.0)").z[0].to_bits(),
        (-0.0f64).to_bits()
    );
    assert_eq!(expression("max(0.0,-0.0)").z[0].to_bits(), 0.0f64.to_bits());
    for code in [
        "1%0",
        "-2147483648%-1",
        "abs(-2147483648)",
        "trunc(2147483648.0)",
        "trunc(log(-1.0))",
    ] {
        assert_eq!(expression(code).status, Status::ArithmeticError, "{code}");
    }
}

#[test]
fn direct_math_helpers_match_independent_values_and_legacy_branch_cuts() {
    // Independent cmath reference values away from branch cuts.
    for (name, expected) in [
        ("sin", [0.4070739913234487, 0.2804817641764754]),
        ("cos", [0.9628205308930272, -0.11858578787353008]),
        ("tan", [0.38113207427244283, 0.3382547432654715]),
        ("sinh", [0.3924066848326388, 0.31947873074156463]),
        ("cosh", [1.032_787_884_202_841, 0.12138561220787392]),
        ("tanh", [0.41063347084255636, 0.261_073_681_841_663_1]),
        ("asin", [0.3903162045220237, 0.318_962_433_304_818_4]),
        ("acos", [1.180_480_122_272_873, -0.318_962_433_304_818_4]),
        ("atan", [0.408_822_522_916_351_2, 0.26149213879567196]),
        ("asinh", [0.405_112_337_178_030_9, 0.28062956229180586]),
        ("acosh", [0.318_962_433_304_818_4, 1.180_480_122_272_873]),
        ("atanh", [0.37908687234202215, 0.337_370_471_111_776_3]),
        ("log", [-std::f64::consts::LN_2, 0.643_501_108_793_284_4]),
        ("exp", [1.425_194_569_035_48, 0.4408643429494386]),
        ("sqrt", [0.670_820_393_249_936_9, 0.22360679774997896]),
    ] {
        let result = expression(&format!("{name}((0.4,0.3))"));
        close(result.z[0], expected[0]);
        close(result.z[1], expected[1]);
    }
    let branch = expression("asin((2,0))");
    close(branch.z[0], std::f64::consts::FRAC_PI_2);
    close(branch.z[1], -1.3169578969248166);
    close(expression("log((-1,-0.0))").z[1], -std::f64::consts::PI);
    assert!(expression("(0,0)^0.0").z.iter().all(|part| part.is_nan()));
    let overflowing = expression("exp((1.0/0.0,0))");
    assert!(overflowing.z[0].is_infinite());
    assert!(overflowing.z[1].is_nan());
    assert!(expression("cotan((0,0))")
        .z
        .iter()
        .all(|part| part.is_nan()));
    for code in [
        "cotan((0.4,0.3))*tan((0.4,0.3))",
        "cotanh((0.4,0.3))*tanh((0.4,0.3))",
    ] {
        let result = expression(code);
        close(result.z[0], 1.0);
        close(result.z[1], 0.0);
    }
    let cosxx = expression("cosxx((0.4,0.3))");
    close(cosxx.z[0], 0.9628205308930272);
    close(cosxx.z[1], 0.11858578787353008);
    for name in ["asin", "acos", "acosh"] {
        assert!(expression(&format!("{name}(-2.0)")).z[0].is_nan());
    }
}

#[test]
fn parameter_layouts_and_explicit_default_promotions_are_checked() {
    let definition=definition("t {\nloop:\n z=@f(@x)+@n+@b+@c\nbailout:\n false\ndefault:\n float param x\n default=0.5\n endparam\n int param n\n default=2\n endparam\n bool param b\n default=true\n endparam\n complex param c\n default=(0.1,0.2)\n endparam\n complex func f\n argtype=float\n default=sin\n endfunc\n}");
    let mut bindings = definition.default_bindings().unwrap();
    let kernel = Kernel::compile(&bindings).unwrap();
    assert_eq!(kernel.layout().bytes(), 40);
    let values = kernel.parameter_block(&bindings).unwrap();
    let result = kernel
        .call(&Context::default(), &values, &AtomicU32::new(0))
        .unwrap();
    close(result.z[0], 0.5f64.sin() + 3.1);
    close(result.z[1], 0.2);
    let n = definition
        .parameters()
        .iter()
        .find(|p| p.name == "@n")
        .unwrap()
        .id;
    bindings.set_value(n, Constant::Int(-3)).unwrap();
    let c = definition
        .parameters()
        .iter()
        .find(|p| p.name == "@c")
        .unwrap()
        .id;
    bindings
        .set_value(c, Constant::Complex([0.6, -0.4]))
        .unwrap();
    let changed = kernel.parameter_block(&bindings).unwrap();
    close(
        kernel
            .call(&Context::default(), &changed, &AtomicU32::new(0))
            .unwrap()
            .z[0],
        0.5f64.sin() - 1.4,
    );
    let other = library("Mandelbrot");
    let other_bindings = other.default_bindings().unwrap();
    let other_kernel = Kernel::compile(&other_bindings).unwrap();
    let other_values = other_kernel.parameter_block(&other_bindings).unwrap();
    assert!(kernel
        .call(&Context::default(), &other_values, &AtomicU32::new(0))
        .is_err());
    let context = Context {
        pixel: [1.0, 2.0],
        zwpixel: [3.0, 4.0],
        center: [5.0, 6.0],
        magnification: 7.0,
        tolerance: 8.0,
        maxiter: 1,
    };
    let result = evaluate(
        "t {\ninit:\n z=#pixel+#zwpixel+#center\n real(z)=real(z)+#magn+#tolerance+#pi\nbailout:\n false\n}",
        context,
    );
    close(result.z[0], 24.0 + std::f64::consts::PI);
    assert_eq!(result.z[1], 12.0);
    assert!(kernel
        .call(
            &Context {
                maxiter: -1,
                ..Context::default()
            },
            &values,
            &AtomicU32::new(0)
        )
        .is_err());
}

#[test]
fn cancellation_interrupts_init_orbit_and_final_user_loops() {
    for (source, sentinel) in [
        ("t {\ninit:\n z=1\n while true\n endwhile\n}", 1.0),
        ("t {\nloop:\n z=2\n while true\n endwhile\n}", 2.0),
        (
            "t {\nbailout:\n true\nfinal:\n z=3\n while true\n endwhile\n}",
            3.0,
        ),
    ] {
        let flag = Arc::new(AtomicU32::new(0));
        let stop = flag.clone();
        let (ready_tx, ready_rx) = mpsc::channel();
        let (done_tx, done_rx) = mpsc::channel();
        let worker = thread::spawn(move || {
            let definition = definition(source);
            let bindings = definition.default_bindings().unwrap();
            let kernel = Kernel::compile(&bindings).unwrap();
            let values = kernel.parameter_block(&bindings).unwrap();
            ready_tx.send(()).unwrap();
            let result = kernel.call(
                &Context {
                    maxiter: 1,
                    ..Context::default()
                },
                &values,
                &stop,
            );
            done_tx.send(result).unwrap();
        });
        ready_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        thread::sleep(Duration::from_millis(100));
        flag.store(1, Ordering::Relaxed);
        let result = done_rx
            .recv_timeout(Duration::from_secs(3))
            .expect("JIT loop ignored cancellation")
            .unwrap();
        assert_eq!(result.status, Status::Cancelled);
        assert_eq!(result.z[0], sentinel);
        worker.join().unwrap();
    }
    let definition = library("Mandelbrot");
    let bindings = definition.default_bindings().unwrap();
    let kernel = Kernel::compile(&bindings).unwrap();
    let values = kernel.parameter_block(&bindings).unwrap();
    assert_eq!(
        kernel
            .call(&Context::default(), &values, &AtomicU32::new(1))
            .unwrap()
            .status,
        Status::Cancelled
    );
}

#[test]
fn compiler_corpus_has_verifier_clean_eligible_kernels_and_explicit_rejections() {
    let manifest: Value = serde_json::from_slice(
        &fs::read(
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("tests")
                .join("compiler_corpus")
                .join("manifest.json"),
        )
        .unwrap(),
    )
    .unwrap();
    let mut outcomes = BTreeMap::<String, usize>::new();
    let mut compiled = 0;
    let mut entries = 0;
    for file in manifest["files"].as_array().unwrap() {
        let path = file["path"].as_str().unwrap();
        let source = fs::read_to_string(
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("formulas")
                .join(path),
        )
        .unwrap();
        let parsed = parse(&source, &Limits::default()).unwrap();
        let kind = match file["kind"].as_str().unwrap() {
            "coloring" => FormulaKind::Coloring,
            "transform" => FormulaKind::Transform,
            _ => FormulaKind::Orbit,
        };
        for formula in &parsed.formulas {
            entries += 1;
            let definition = match analyze(formula, &parsed.source, kind) {
                Ok(definition) => definition,
                Err(_) => {
                    *outcomes.entry("semantic diagnostic".into()).or_default() += 1;
                    continue;
                }
            };
            let bindings = match definition.default_bindings() {
                Ok(bindings) => bindings,
                Err(_) => {
                    *outcomes
                        .entry("unresolved default binding".into())
                        .or_default() += 1;
                    continue;
                }
            };
            if let Err(error) = bindings.check_core_support() {
                assert!(Kernel::compile(&bindings).is_err());
                *outcomes.entry(error.message).or_default() += 1;
                continue;
            }
            if kind != FormulaKind::Orbit {
                assert!(Kernel::compile(&bindings).is_err());
                *outcomes.entry("non-orbit ABI".into()).or_default() += 1;
                continue;
            }
            let kernel = Kernel::compile(&bindings)
                .unwrap_or_else(|error| panic!("{path}::{}: {error}", formula.name));
            kernel.parameter_block(&bindings).unwrap();
            assert!(!kernel.ir().contains("call_indirect"));
            compiled += 1;
        }
    }
    eprintln!(
        "Scalar corpus: {compiled} compiled, {} explicitly rejected; reasons: {outcomes:?}",
        entries - compiled
    );
    assert_eq!(entries, 533);
    assert_eq!(compiled, 455);
}
