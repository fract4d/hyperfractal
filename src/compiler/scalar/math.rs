//! Host math helpers registered for scalar JIT kernels.

use crate::compiler::builtins::Math;
use cranelift_jit::JITBuilder;

type Complex = [f64; 2];

fn add(a: Complex, b: Complex) -> Complex {
    [a[0] + b[0], a[1] + b[1]]
}
fn sub(a: Complex, b: Complex) -> Complex {
    [a[0] - b[0], a[1] - b[1]]
}
fn mul(a: Complex, b: Complex) -> Complex {
    [a[0] * b[0] - a[1] * b[1], a[1] * b[0] + a[0] * b[1]]
}
fn square(a: Complex) -> Complex {
    [a[0] * a[0] - a[1] * a[1], 2.0 * (a[0] * a[1])]
}
fn div(a: Complex, b: Complex) -> Complex {
    let denominator = b[0] * b[0] + b[1] * b[1];
    [
        (a[0] * b[0] + a[1] * b[1]) / denominator,
        (a[1] * b[0] - a[0] * b[1]) / denominator,
    ]
}
fn log(a: Complex) -> Complex {
    [((a[0] * a[0] + a[1] * a[1]).sqrt()).ln(), a[1].atan2(a[0])]
}
fn exp(a: Complex) -> Complex {
    let magnitude = a[0].exp();
    [magnitude * a[1].cos(), magnitude * a[1].sin()]
}
fn sqrt(a: Complex) -> Complex {
    // Preserve the legacy branch and arithmetic order, including signed zero.
    if a[0] == 0.0 {
        let t = (a[1] / 2.0).abs().sqrt();
        [t, if a[1] >= 0.0 { t } else { -t }]
    } else {
        let t = (2.0 * ((a[0] * a[0] + a[1] * a[1]).sqrt() + a[0].abs())).sqrt();
        let u = t / 2.0;
        if a[0] > 0.0 {
            [u, a[1] / t]
        } else {
            [a[1].abs() / t, if a[1] >= 0.0 { u } else { -u }]
        }
    }
}
fn complex(operation: Math, z: Complex) -> Complex {
    match operation {
        Math::Log => log(z),
        Math::Exp => exp(z),
        Math::Sqrt => sqrt(z),
        Math::Sin => [z[0].sin() * z[1].cosh(), z[0].cos() * z[1].sinh()],
        Math::Cos => [z[0].cos() * z[1].cosh(), -(z[0].sin() * z[1].sinh())],
        Math::Cosxx => {
            let [a, b] = complex(Math::Cos, z);
            [a, 0.0 - b]
        }
        Math::Sinh => [z[0].sinh() * z[1].cos(), z[0].cosh() * z[1].sin()],
        Math::Cosh => [z[0].cosh() * z[1].cos(), z[0].sinh() * z[1].sin()],
        Math::Tan => div(complex(Math::Sin, z), complex(Math::Cos, z)),
        Math::Cotan => div(complex(Math::Cos, z), complex(Math::Sin, z)),
        Math::Tanh => div(complex(Math::Sinh, z), complex(Math::Cosh, z)),
        Math::Cotanh => div(complex(Math::Cosh, z), complex(Math::Sinh, z)),
        Math::Asin => mul(
            [0.0, -1.0],
            log(add(mul([0.0, 1.0], z), sqrt(sub([1.0, 0.0], square(z))))),
        ),
        Math::Acos => sub([std::f64::consts::FRAC_PI_2, 0.0], complex(Math::Asin, z)),
        Math::Atan => mul([0.0, 0.5], log(div(add([0.0, 1.0], z), sub([0.0, 1.0], z)))),
        Math::Asinh => log(add(z, sqrt(add([1.0, 0.0], square(z))))),
        Math::Acosh => log(add(
            z,
            mul(sqrt(sub(z, [1.0, 0.0])), sqrt(add(z, [1.0, 0.0]))),
        )),
        Math::Atanh => {
            let difference = sub(log(add([1.0, 0.0], z)), log(sub([1.0, 0.0], z)));
            [difference[0] * 0.5, difference[1] * 0.5]
        }
        Math::Atan2 => [z[1].atan2(z[0]), 0.0],
    }
}

macro_rules! unary {
    ($($name:ident,$complex_name:ident,$operation:ident,$body:expr);* $(;)?) => {
        $(extern "C" fn $name(x:f64) -> f64 { ($body)(x) }
        unsafe extern "C" fn $complex_name(real:f64,imaginary:f64,out:*mut Complex) {
            // SAFETY: The JIT supplies an aligned, live 16-byte stack slot.
            unsafe {out.write(complex(Math::$operation,[real,imaginary]))};
        })*
        pub(super) fn register(builder:&mut JITBuilder) {
            $(builder.symbol(stringify!($name),$name as *const u8);
              builder.symbol(stringify!($complex_name),$complex_name as *const u8);)*
            builder.symbol("hf_atan2",hf_atan2 as *const u8);
            builder.symbol("hf_pow",hf_pow as *const u8);
            builder.symbol("hf_fmod",hf_fmod as *const u8);
            builder.symbol("hf_pow_cf",hf_pow_cf as *const u8);
            builder.symbol("hf_pow_cc",hf_pow_cc as *const u8);
        }
        pub(super) fn name(operation:Math,is_complex:bool) -> &'static str {
            match operation { $(Math::$operation=>if is_complex {stringify!($complex_name)}else{stringify!($name)},)*
                Math::Atan2=>"hf_atan2" }
        }
    }
}
unary! {
    hf_log,hf_log_c,Log,f64::ln;
    hf_exp,hf_exp_c,Exp,f64::exp;
    hf_sqrt,hf_sqrt_c,Sqrt,f64::sqrt;
    hf_sin,hf_sin_c,Sin,f64::sin;
    hf_cos,hf_cos_c,Cos,f64::cos;
    hf_cosxx,hf_cosxx_c,Cosxx,f64::cos;
    hf_tan,hf_tan_c,Tan,f64::tan;
    hf_cotan,hf_cotan_c,Cotan,|x:f64|x.cos()/x.sin();
    hf_sinh,hf_sinh_c,Sinh,f64::sinh;
    hf_cosh,hf_cosh_c,Cosh,f64::cosh;
    hf_tanh,hf_tanh_c,Tanh,f64::tanh;
    hf_cotanh,hf_cotanh_c,Cotanh,|x:f64|x.cosh()/x.sinh();
    hf_asin,hf_asin_c,Asin,f64::asin;
    hf_acos,hf_acos_c,Acos,f64::acos;
    hf_atan,hf_atan_c,Atan,f64::atan;
    hf_asinh,hf_asinh_c,Asinh,f64::asinh;
    hf_acosh,hf_acosh_c,Acosh,f64::acosh;
    hf_atanh,hf_atanh_c,Atanh,f64::atanh;
}
extern "C" fn hf_atan2(y: f64, x: f64) -> f64 {
    y.atan2(x)
}
extern "C" fn hf_pow(x: f64, y: f64) -> f64 {
    x.powf(y)
}
extern "C" fn hf_fmod(x: f64, y: f64) -> f64 {
    x % y
}
unsafe extern "C" fn hf_pow_cf(real: f64, imaginary: f64, power: f64, out: *mut Complex) {
    let [a, b] = log([real, imaginary]);
    let radius = (a * power).exp();
    let angle = b * power;
    // SAFETY: The JIT supplies an aligned, live 16-byte stack slot.
    unsafe { out.write([radius * angle.cos(), radius * angle.sin()]) };
}
unsafe extern "C" fn hf_pow_cc(real: f64, imaginary: f64, x: f64, y: f64, out: *mut Complex) {
    let result = if real == 0.0 && imaginary == 0.0 {
        [0.0, 0.0]
    } else {
        exp(mul([x, y], log([real, imaginary])))
    };
    // SAFETY: The JIT supplies an aligned, live 16-byte stack slot.
    unsafe { out.write(result) };
}
