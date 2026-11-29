//! End-to-end CLI argument handling, formula lookup, and PNG output tests.

use std::{
    fs::{self, File},
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};

struct Files {
    params: PathBuf,
    png: PathBuf,
}

impl Files {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let stem = format!(
            "hyperfractal-cli-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        );
        let params = std::env::temp_dir().join(stem).with_extension("hf");
        let png = params.with_extension("png");
        Self { params, png }
    }

    fn command(&self) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_hyperfractal"));
        command.arg(&self.params).arg("--render").arg(&self.png);
        command
    }
}

impl Drop for Files {
    fn drop(&mut self) {
        for path in [&self.params, &self.png] {
            if let Err(error) = fs::remove_file(path) {
                if error.kind() != std::io::ErrorKind::NotFound {
                    eprintln!("Cannot clean up {}: {error}", path.display());
                }
            }
        }
    }
}

struct Directory(PathBuf);

impl Directory {
    fn new() -> Self {
        let path = Files::new().params.with_extension("dir");
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}

impl Drop for Directory {
    fn drop(&mut self) {
        if let Err(error) = fs::remove_dir_all(&self.0) {
            eprintln!("Cannot clean up {}: {error}", self.0.display());
        }
    }
}

fn constant_formula(entry: &str, count: u32) -> String {
    format!(
        "{entry} {{\nloop:\nz = #pixel\nbailout:\nfalse\nfinal:\n#numiter = {}\n}}\n",
        count - 1
    )
}

fn color(count: u8) -> [u8; 4] {
    [
        count.wrapping_mul(9),
        count.wrapping_mul(5),
        80u8.wrapping_add(count.wrapping_mul(13)),
        255,
    ]
}

fn assert_failure(output: Output, message: &str) {
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains(message), "{stderr}");
}

fn read_png(path: &Path) -> (png::OutputInfo, Vec<u8>) {
    let mut reader = png::Decoder::new(std::io::BufReader::new(File::open(path).unwrap()))
        .read_info()
        .unwrap();
    let mut pixels = vec![0; reader.output_buffer_size().unwrap()];
    let info = reader.next_frame(&mut pixels).unwrap();
    pixels.truncate(info.buffer_size());
    (info, pixels)
}

fn assert_image_fixture(name: &str) {
    let fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join(name);
    let files = Files::new();
    let output = Command::new(env!("CARGO_BIN_EXE_hyperfractal"))
        .arg(fixture.with_extension("hf"))
        .arg("--render")
        .arg(&files.png)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{name}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let (expected_info, expected) = read_png(&fixture.with_extension("png"));
    let (actual_info, actual) = read_png(&files.png);
    assert_eq!(
        (
            actual_info.width,
            actual_info.height,
            actual_info.color_type,
            actual_info.bit_depth
        ),
        (
            expected_info.width,
            expected_info.height,
            expected_info.color_type,
            expected_info.bit_depth
        ),
        "{name}: image format changed"
    );
    assert_eq!(
        (expected_info.color_type, expected_info.bit_depth),
        (png::ColorType::Rgba, png::BitDepth::Eight)
    );
    assert_eq!(
        actual.len(),
        expected.len(),
        "{name}: pixel buffer size changed"
    );
    if let Some(index) = actual
        .as_chunks::<4>()
        .0
        .iter()
        .zip(expected.as_chunks::<4>().0.iter())
        .position(|(actual, expected)| actual != expected)
    {
        let start = index * 4;
        assert_eq!(
            &actual[start..start + 4],
            &expected[start..start + 4],
            "{name}: first differing pixel at ({}, {})",
            index % actual_info.width as usize,
            index / actual_info.width as usize
        );
    }
}

#[test]
fn default_mandelbrot_matches_checked_in_png() {
    assert_image_fixture("default_mandelbrot");
}

#[test]
fn zoomed_burning_ship_matches_checked_in_png() {
    assert_image_fixture("zoomed_burning_ship");
}

#[test]
fn file_selected_formulas_match_reference_pngs() {
    for fixture in [
        "formula_mandelbrot",
        "formula_burning_ship",
        "formula_functions",
    ] {
        assert_image_fixture(fixture);
    }
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("formula_functions.png");
    let (info, pixels) = read_png(&path);
    let step = 3.0 / 19.0;
    for y in 0..info.height {
        for x in 0..info.width {
            let re = 1.0 + (f64::from(x) + 0.5 - 19.0 / 2.0) * step + 0.1;
            let im = -0.25 - (f64::from(y) + 0.5 - 11.0 / 2.0) * step - 0.2;
            let cosine = [re.cos() * im.cosh(), -(re.sin() * im.sinh())];
            let mut count = 0;
            for n in 0..12 {
                let z = [cosine[0] * 1.2 + f64::from(n), cosine[1] * 1.2];
                let continues = n + 1 < 7 && z[0] * z[0] + z[1] * z[1] < 4.0;
                if !continues {
                    count = n + 1;
                    break;
                }
            }
            let shade = count as u8;
            let expected = if count == 0 {
                [0, 0, 0, 255]
            } else {
                [
                    shade.wrapping_mul(9),
                    shade.wrapping_mul(5),
                    80u8.wrapping_add(shade.wrapping_mul(13)),
                    255,
                ]
            };
            let start = ((y * info.width + x) * 4) as usize;
            assert_eq!(
                &pixels[start..start + 4],
                expected,
                "independent cosine reference at ({x}, {y})"
            );
        }
    }
}

#[test]
fn formula_json_selection_and_runtime_failures_are_reported() {
    let files = Files::new();
    let library = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("formula_controls.frm");
    let valid = serde_json::json!({"x":0,"y":0,"width":1,"xsize":3,"ysize":1,"iterations":2,
        "formula":{"file":library,"entry":"Dynamic"}});
    for (change, message) in [
        (serde_json::json!({"entry":"missing"}), "entry"),
        (
            serde_json::json!({"file":"nonexistent-formula.frm"}),
            "Cannot find formula",
        ),
        (
            serde_json::json!({"parameters":{"scale":0}}),
            "declared bounds",
        ),
        (
            serde_json::json!({"functions":{"warp":"missing"}}),
            "signature",
        ),
        (
            serde_json::json!({"entry":"BadInteger"}),
            "arithmetic error",
        ),
        (
            serde_json::json!({"entry":"BadCounter"}),
            "invalid escape counter",
        ),
    ] {
        let mut invalid = valid.clone();
        for (key, value) in change.as_object().unwrap() {
            invalid["formula"][key] = value.clone();
        }
        fs::write(&files.params, serde_json::to_vec(&invalid).unwrap()).unwrap();
        assert_failure(files.command().output().unwrap(), message);
        assert!(!files.png.exists());
    }
    let mut both = valid.clone();
    both["function"] = serde_json::json!("mandelbrot");
    fs::write(&files.params, serde_json::to_vec(&both).unwrap()).unwrap();
    assert_failure(files.command().output().unwrap(), "exactly one");
    let mut neither = valid;
    neither.as_object_mut().unwrap().remove("formula");
    fs::write(&files.params, serde_json::to_vec(&neither).unwrap()).unwrap();
    assert_failure(files.command().output().unwrap(), "exactly one");
}

#[test]
fn formula_search_path_is_ordered_and_explicit_paths_bypass_it() {
    let directory = Directory::new();
    for name in ["first", "second", "params"] {
        fs::create_dir(directory.0.join(name)).unwrap();
    }
    fs::write(
        directory.0.join("second").join("probe.frm"),
        constant_formula("Probe", 7),
    )
    .unwrap();
    fs::write(
        directory.0.join("params").join("probe.frm"),
        constant_formula("Probe", 9),
    )
    .unwrap();
    let files = Files::new();
    let params_path = directory.0.join("params").join("view.hf");
    let mut parameters = serde_json::json!({
        "x":0,"y":0,"width":1,"xsize":1,"ysize":1,"iterations":20,
        "formula":{"file":"probe.frm","entry":"Probe"}
    });
    let command = |paths: [&str; 2]| {
        let mut command = Command::new(env!("CARGO_BIN_EXE_hyperfractal"));
        command
            .current_dir(&directory.0)
            .arg(&params_path)
            .arg("--render")
            .arg(&files.png);
        for path in paths {
            command.arg("--formula-path").arg(path);
        }
        command
    };
    fs::write(&params_path, serde_json::to_vec(&parameters).unwrap()).unwrap();
    let output = command(["first", "second"]).output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(read_png(&files.png).1, color(7));
    fs::write(
        directory.0.join("first").join("probe.frm"),
        constant_formula("Probe", 3),
    )
    .unwrap();
    for (paths, count) in [(["first", "second"], 3), (["second", "first"], 7)] {
        let output = command(paths).output().unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(read_png(&files.png).1, color(count));
    }
    for (path, count) in [
        (PathBuf::from(".").join("probe.frm"), 9),
        (directory.0.join("first").join("probe.frm"), 3),
    ] {
        parameters["formula"]["file"] = serde_json::json!(path);
        fs::write(&params_path, serde_json::to_vec(&parameters).unwrap()).unwrap();
        let output = command(["second", "first"]).output().unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(read_png(&files.png).1, color(count));
    }
    parameters["formula"]["file"] = serde_json::json!("probe.frm");
    fs::write(&params_path, serde_json::to_vec(&parameters).unwrap()).unwrap();
    fs::write(
        directory.0.join("first").join("probe.frm"),
        constant_formula("Other", 3),
    )
    .unwrap();
    assert_failure(
        command(["first", "second"]).output().unwrap(),
        "missing or ambiguous",
    );
    parameters["formula"]["file"] = serde_json::json!("missing.frm");
    fs::write(&params_path, serde_json::to_vec(&parameters).unwrap()).unwrap();
    assert_failure(
        command(["first", "second"]).output().unwrap(),
        "Cannot find formula missing.frm in search path: first, second",
    );
}

#[test]
fn startup_and_function_aliases_resolve_gf4d_through_the_formula_search_path() {
    let directory = Directory::new();
    fs::create_dir(directory.0.join("override")).unwrap();
    fs::write(
        directory.0.join("override").join("gf4d.frm"),
        constant_formula("Mandelbrot", 3) + &constant_formula("Burning Ship", 7),
    )
    .unwrap();
    let files = Files::new();
    let mut startup = Command::new(env!("CARGO_BIN_EXE_hyperfractal"));
    startup
        .current_dir(&directory.0)
        .arg("--render")
        .arg(&files.png);
    assert_failure(startup.output().unwrap(), "Cannot find formula gf4d.frm");
    let output = startup
        .arg("--formula-path")
        .arg("override")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let (info, pixels) = read_png(&files.png);
    assert_eq!((info.width, info.height), (1024, 768));
    assert!(pixels
        .as_chunks::<4>()
        .0
        .iter()
        .all(|pixel| *pixel == color(3)));
    for (function, count) in [("mandelbrot", 3), ("burning_ship", 7)] {
        fs::write(
            &files.params,
            serde_json::to_vec(&serde_json::json!({
                "x":2,"y":0,"width":1,"xsize":1,"ysize":1,"iterations":20,
                "function":function
            }))
            .unwrap(),
        )
        .unwrap();
        let output = files
            .command()
            .current_dir(&directory.0)
            .arg("--formula-path")
            .arg("override")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(read_png(&files.png).1, color(count));
    }
    fs::create_dir(directory.0.join("formulas")).unwrap();
    fs::write(
        directory.0.join("formulas").join("gf4d.frm"),
        constant_formula("Mandelbrot", 1) + &constant_formula("Burning Ship", 2),
    )
    .unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_hyperfractal"))
        .current_dir(&directory.0)
        .arg("--render")
        .arg(&files.png)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(read_png(&files.png)
        .1
        .as_chunks::<4>()
        .0
        .iter()
        .all(|pixel| *pixel == color(1)));
    fs::write(
        &files.params,
        serde_json::to_vec(&serde_json::json!({
            "x":0,"y":0,"width":1,"xsize":1,"ysize":1,"iterations":20,
            "formula":{"file":"gf4d.frm","entry":"Burning Ship"}
        }))
        .unwrap(),
    )
    .unwrap();
    let output = files.command().current_dir(&directory.0).output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(read_png(&files.png).1, color(2));
}

#[test]
fn executable_renders_both_functions_and_exits_with_a_complete_png() {
    for extension in ["hf", "params"] {
        let mut files = Files::new();
        files.params.set_extension(extension);
        for (function, expected) in [
            ("mandelbrot", [27, 15, 119, 255]),
            ("burning_ship", [0, 0, 0, 255]),
        ] {
            fs::write(&files.params, format!(r#"{{"x":-1,"y":-1,"width":1,"xsize":1,"ysize":1,"function":"{function}","iterations":100}}"#)).unwrap();
            fs::write(&files.png, b"previous output").unwrap();
            let output = files.command().output().unwrap();
            assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
            assert!(String::from_utf8_lossy(&output.stdout).contains("Saved"));
            let (info, pixels) = read_png(&files.png);
            assert_eq!((info.width, info.height), (1, 1));
            assert_eq!(pixels, expected);
        }
    }
}

#[test]
fn executable_reports_argument_parameter_and_output_failures() {
    let files = Files::new();
    assert_failure(
        Command::new(env!("CARGO_BIN_EXE_hyperfractal"))
            .arg("--render")
            .output()
            .unwrap(),
        "--render needs",
    );
    assert_failure(files.command().output().unwrap(), "Cannot read");
    assert!(!files.png.exists());
    fs::write(&files.params, b"{").unwrap();
    assert_failure(files.command().output().unwrap(), "Invalid parameters");
    fs::write(
        &files.params,
        r#"{"x":0,"y":0,"width":1,"xsize":1,"ysize":1,"function":"unknown"}"#,
    )
    .unwrap();
    assert_failure(files.command().output().unwrap(), "unknown variant");
    fs::write(
        &files.params,
        r#"{"x":0,"y":0,"width":1,"xsize":0,"ysize":1,"function":"mandelbrot"}"#,
    )
    .unwrap();
    assert_failure(files.command().output().unwrap(), "Image dimensions");
    assert!(!files.png.exists());
    fs::write(
        &files.params,
        r#"{"x":0,"y":0,"width":1,"xsize":1,"ysize":1,"function":"mandelbrot"}"#,
    )
    .unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_hyperfractal"))
        .arg(&files.params)
        .arg("--render")
        .arg(files.params.join("image.png"))
        .output()
        .unwrap();
    assert_failure(output, "Cannot save");
}
