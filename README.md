# hyperfractal
An incremental CPU formula-based fractal viewer with headless PNG rendering.

## Running

Run `cargo run --release` to open the Mandelbrot image in a desktop window.
Startup searches for `gf4d.frm` and selects its `Mandelbrot` entry. The default
formula search directory is `formulas`, relative to the working directory, so
running from the repository root finds the supplied library.
Pass a JSON parameter file (`.hf`) to choose the initial view:

```text
hyperfractal foo.hf
hyperfractal foo.hf --render foo.png
cargo run --release -- foo.hf --render foo.png
```

`--render` renders with the same CPU JIT kernels and palette, saves a complete RGBA
PNG, and exits without opening a window or requiring a GPU. Without a parameter
file, it renders the default Mandelbrot view. Existing output files are overwritten.
Invalid arguments, files, parameters, rendering failures, and write failures are
reported on stderr with a nonzero exit status. Use `--help` for command usage.
Viewer render-completion timing messages are silent by default; add `--debug`
to enable them. Errors are always reported, and the PNG save confirmation is unchanged.

The `.hf` extension is the parameter-file convention; existing `.params` files
remain readable. The JSON format is unchanged.

Example `foo.hf`:

```json
{
  "x": -0.5,
  "y": 0.0,
  "width": 3.5,
  "xsize": 1024,
  "ysize": 768,
  "function": "mandelbrot",
  "iterations": 1000
}
```

`x` and `y` specify the center in fractal coordinates; `width` is the horizontal
view span, not a pixel count. `xsize` and `ysize` are image dimensions in pixels;
the vertical span follows their aspect ratio. `function` is `mandelbrot` or
`burning_ship` (the display names `Mandelbrot` and `Burning Ship` also work).
These are aliases for the `Mandelbrot` and `Burning Ship` entries in `gf4d.frm`,
resolved through the same formula search path; they are not special renderers.
All view/dimension fields are required; `iterations` defaults to 1000.
Specify exactly one of `function` or `formula` (see below).
Unknown fields/functions are rejected. Dimensions must be 1 through 4096, view
bounds finite, width positive, and iterations a positive signed 32-bit integer.

Completed tiles appear while background workers calculate the remaining image.
The top **File** menu provides:

- **Open...**: load a `.hf` file, including its view and formula bindings.
- **Save**: write the current settings to the open parameter file, or prompt for
  a filename if there is none.
- **Save As...**: save to another `.hf` file and make it the current file.
- **Save Image...**: export the completed current image as a PNG; enabled once
  rendering finishes.
- **Exit**: close the viewer and cancel/join its workers.

File selection uses native dialogs. Cancelling does not change the current file
or view; file errors are logged and shown in the sidebar. Parameter saves include
the view, parameter overrides, and function overrides; unmodified bindings retain
their source defaults. Formula
references are saved as absolute paths so Save As preserves the selected library
regardless of the destination directory or search order. Saves replace files only
after writing succeeds. Opening a parameter file preserves its explicit settings
rather than resetting them to formula defaults.

Press **R** to cancel the current calculation and restart it. The window remains
interactive during rendering; resizing scales the image without recalculating it.
Use the **Fractal** drop-down to choose **Mandelbrot** or **Burning Ship**. Switching
resets the center, view span, iteration limit, parameter values, and function
choices to the selected formula's defaults, cancels the old generation, and
clears the image for the new render. Press **Home** for the same reset on the
current formula. Pixel resolution is retained. Zooming and restarting retain
the selection and current settings.
Click within the image with the left mouse button to recenter on that point and
zoom in 2x on release, or with the right button to recenter and zoom out 2x.
Left-click and drag to draw a selection rectangle anchored at the initial click.
It grows along the dominant drag axis, keeps the image's aspect ratio, and stays
within the image. Release to zoom so that selection fills the image. Dragging works
in all directions; press **Esc** to cancel. Zero-area selections do nothing.
Each navigation cancels the previous calculation and clears the image for the new
view. Clicks outside the image are ignored; numeric-limit errors leave the current
view active.

The application uses
`dear-app` to manage winit window/input handling and WGPU 30 rendering,
including managed font textures. A compatible GPU driver is required for the viewer.

The initial image is 1024 x 768, with 1000 iterations per pixel and f64 arithmetic.
Mandelbrot starts with `z = 0` and iterates `z = z*z + c`. Burning Ship instead
takes the absolute values of both components of `z` before squaring on each
iteration: `z = (abs(Re(z)) + i*abs(Im(z)))^2 + c`.
Their default formula bailout stops when the squared magnitude is at least four.
Default view parameters are set by `RenderSpec::default_view()` in `src/fractal.rs`;
drag-to-pan and GPU calculation are
not implemented yet. Requested dimensions must be between 1 and 4096 on each
axis and fit the active GPU's texture limits.

## Rendering design

- A persistent worker pool uses one fewer logical CPU than available (at least
  one worker). A coordinator prepares image storage off the GUI thread.
- Each worker compiles the selected formula with the Cranelift scalar backend and
  caches its last specialization across render requests. Compilation and
  executable-memory ownership stay on that
  worker thread; shutdown joins workers after their final calls. Compilation errors
  use the existing logged, on-screen render-failure path, without a Rust fallback.
  Mandelbrot, Burning Ship, and all other formulas follow the same compiler and
  renderer path. Numeric changes reuse compiled code; changing the definition or
  function choices compiles a new specialization without reparsing the library.
- Workers calculate private 64 x 64 RGBA tiles. A bounded, cancellation-aware
  results queue transfers ownership to the GUI; workers never modify its live
  image or access ImGui/GPU objects.
- Tile calculation batches four neighboring horizontal pixels into four scalar
  formula calls. Short batches
  at row/tile edges duplicate the last valid point and discard the padding results.
- Tile geometry is validated at construction with assertions for internal
  inconsistencies. Render-parameter validation still returns recoverable errors;
  buffer-size overflow after dimension validation is an internal invariant failure.
- The GUI integrates and uploads only changed rectangles, with a 1 MiB pixel
  budget and approximately 2 ms update budget per frame. Individual driver calls
  and allocations can exceed the time budget; this is not a real-time guarantee.
- Render-generation IDs reject obsolete tiles. Restart clears the display and
  cancellation interrupts both computation and blocked publication. Each generation
  owns an atomic cancellation flag; formula kernels poll it at orbit and user-loop
  backedges. Cancelling
  also disconnects a channel to wake publishers blocked on the results queue.
- Background wakeups keep progress moving without continuously redrawing an idle
  image. Errors are logged and shown instead of leaving progress silently stalled.
- The CPU image survives GPU device recovery and is uploaded incrementally to a
  newly registered texture.

A maximum-size RGBA image needs 64 MiB of CPU storage plus GPU storage. In-flight
tiles and result queues are bounded by worker count. Buffer allocation failure
may terminate the process; recovering from out-of-memory conditions is not a goal.
Future image-reading
algorithms should use immutable input snapshots or completed-pass buffers,
separate from the image being written; arbitrary reads of an unfinished image
would make results dependent on thread scheduling.

## Development

`src/cli.rs` handles command-line options and usage. `src/persistence.rs` owns
the parameter-file schema, loading/saving, and shared atomic file writes.
`src/main.rs` chooses startup loading; the GUI uses persistence directly.

Run `cargo test` for parameter parsing, PNG output, both fractals' correctness,
tile assembly, restart/cancellation, bounded updates, and shutdown tests.
Run `cargo clippy --all-targets -- -D warnings`
and `cargo fmt --check` before submitting changes.

### Formula compiler compatibility corpus

`formulas` contains the legacy formula libraries;
`tests/compiler_corpus` contains normalized compiler-test expectations, parameter
schemas, and a coverage report.
Run `cargo test --test compiler_corpus` for source/manifest consistency checks.
See [the corpus documentation](tests/compiler_corpus/README.md) for Python-oracle
regeneration, compatibility checks, known diagnostics, and unverified stages.

### Formula language frontend (stage 2)

The standalone `hyperfractal::compiler` library preprocesses and parses formula
libraries without initializing the viewer, a GPU, or the JIT:

```rust
use hyperfractal::compiler::{parse, Diagnostic, Limits};

fn main() -> Result<(), Diagnostic> {
    let output = parse("Example {\ninit:\nz = 0\nloop:\nz = z*z + #pixel\n}\n",
                       &Limits::default())?;
    for diagnostic in &output.diagnostics {
        eprintln!("{diagnostic}");
    }
    for formula in &output.formulas {
        if formula.is_valid() {
            println!("{}: {} sections", formula.name, formula.sections.len());
        }
    }
    Ok(())
}
```

A custom lexer feeds a LALRPOP parser generated at build time; Python is not
required to build or run it. The syntax tree uses Rust enums for expressions,
declarations, control flow, settings, parameter/function declarations, and all
orbit/coloring/transform/parameter-file sections. Numeric literals retain their
spelling for later semantic analysis. Assignment and power associate right;
`&&` and `||` share a precedence level, as in the legacy language.

Preprocessing supports definitions/conditionals, token-splitting continuations,
and `::` Base64 blocks decoded as Latin-1. Directive keywords are case-insensitive;
macro names retain legacy case-sensitive matching. Syntax spans are byte offsets
in `output.source.text`; `original_location`, `original_span`, and
`expanded_location` map them to the original input or expanded text. Decoded
characters are anchored to their encoded block's start in the original source.

Syntax errors are retained per formula and in the file diagnostic list; recovery
preserves subsequent statements, sections, and formulas. A formula with errors
has `is_valid() == false` and must not proceed to compilation. Loose text outside
formulas, which the legacy parser silently discarded, produces file-level warnings
without invalidating otherwise valid entries. Malformed/unterminated encoded
blocks and unmatched directives return explicit errors.

Default `Limits` cap input and expanded text at 4 MiB each, tokens at 1,000,000,
and syntax/AST nesting at 128. Limits are checked before excessive expansion and
while constructing trees, including long operator chains, not only parentheses.
Run `cargo test --test formula_frontend` for migrated preprocessing/token/syntax
cases, all 533 library entries, recovery, source maps, and limit-boundary checks.

Parsing alone does not resolve names/types or imply executable support.

### Formula semantic analysis (phase 3)

`compiler::analyze(&formula, &output.source, FormulaKind::Orbit)` produces an owned,
reusable `typed::Definition`; use `Coloring`, `Transform`, or `Gradient` for those
formula kinds. Syntax/semantic errors return diagnostics (the first semantic error
followed by warnings accumulated before it). Successful definitions expose warnings,
typed sections, resolved symbols, and GUI parameter/function descriptors.

Analysis normalizes Fractint sections, uses case-insensitive names and aliases,
and preserves formula-wide zero-initialized locals, assignment values, RHS-first
assignment evaluation, writable components, and short-circuit control flow.
Conversions are explicit in the typed tree; overload selection uses the first
compatible signature, not the closest match. Captions, hints, headings, symmetry,
and switch settings remain metadata rather than executable statements.

Function calls retain stable function-parameter IDs. `definition.default_bindings()`
creates separate values and builtin choices; `bindings.set_function(id, "cos")`
validates the established signature without reparsing or changing the definition.
Compatible source-default implementations retain any argument promotions explicitly
in their `FunctionBinding`; GUI replacement choices match the signature exactly.
`set_value` checks types, finite numeric values, enum indices, and scalar min/max
bounds. Source defaults remain unchanged, including RGB triplets. Legacy builtin
defaults such as `default=#center` have no constant GUI value: these are represented
explicitly as `Constant::Unavailable`, with their typed initializer retained.
Supply their values through `definition.bindings_with(&[(id, value)], &[])`.
This API also accepts function-choice overrides when a legacy default does not
implement its declared signature.

The model retains every legacy logical type. `check_core_support` on a definition
and its bindings reports unsupported executable features instead of silently
lowering them. Core lowering strategies cover bool, signed 32-bit int, float64,
and complex; hyper/color/resources/arrays, randomness, repeat/until, and nonempty
global execution remain deferred. Wider integer literals are preserved but flagged
as unsupported, never truncated. Selected function implementations are also checked.
These checks are **not** JIT compilation or a guarantee of a renderable orbit ABI.

Run `cargo test --test formula_semantics` for all 533 library outcomes, GUI schemas,
warning facts, 174 migrated semantic inputs, ordered overloads/conversions, typed-tree
invariants, and binding edge cases. Builtin signatures and lowering strategies live
in one production registry, not runtime test fixtures. Its generated signature data
can be checked or refreshed with:

```text
python tools\export_builtin_registry.py C:\path\to\gnofract4d
python tools\export_builtin_registry.py C:\path\to\gnofract4d --update
```

### Scalar formula execution (phase 4)

`compiler::scalar::Kernel::compile(&bindings)` specializes an analyzed orbit
definition into an owned Cranelift kernel. Bool/int/float/complex expressions,
projection stores, nested if/while, and side-effecting short circuits use SSA
variables and explicit blocks. Elementary operations are inlined; transcendental
operations use fixed direct host-ABI helpers, not runtime function-parameter
dispatch. Arithmetic order and legacy complex branch conventions are preserved.

Create an immutable numeric snapshot with `kernel.parameter_block(&bindings)`,
then call `kernel.call(&context, &parameters, &cancelled)` with a scalar `Context`
and `AtomicU32` cancellation flag. Context supplies pixel/zwpixel/center,
magnification, tolerance, and a nonnegative maximum iteration count. Numeric
binding changes create another snapshot without recompilation; function-choice
changes require another kernel. Kernels own their executable memory and may
outlive the source definition. Keep compilation and calls on the owning worker.

The result separates stop `status`, formula-visible `numiter`, actual body
`steps`, final `fate`, `inside`, `solid`, `index`, and `z`. The legacy orbit is a
do-while: it executes once even at a zero limit, and a failing bailout breaks
before incrementing `numiter`. Inside/stop classification is computed before
final code; final may modify the counter or fate, including the `0x20` inside bit.
Cancellation polls the orbit and every user-while backedge, including init/final.
Cancellation and arithmetic errors skip final and return the current state.
Invalid integer remainder/abs/conversion operations return `ArithmeticError`
rather than trapping; floating NaN/Inf follows the formula's comparisons.

Bundled formulas continue while magnitude squared is **less than four**.
This deliberately differs from the existing viewer's **greater-than-four**
escape rule and one-based count. The formula rendering adapter described below
performs count conversion; existing builtin kernels and PNG expectations remain unchanged.

Run `cargo test --test formula_scalar` for execution, parameter snapshots,
function specialization/ownership, math domains, and cancellation. For the
compile-only corpus report:

```text
cargo test --test formula_scalar compiler_corpus -- --nocapture
```

All 455 eligible default-bound orbit definitions compile and verify. The other
78 entries have explicit outcomes: 36 unsupported executable definitions, 41
outside the orbit ABI, and the known OrbitTrace semantic error. Corpus-wide
compilation does not imply corpus-wide numerical execution equivalence.

### Formula rendering and controls (phase 5)

Both the viewer and `--render` use orbit formulas:

```json
{
  "x": -0.5,
  "y": 0.0,
  "width": 3.5,
  "xsize": 1024,
  "ysize": 768,
  "iterations": 1000,
  "formula": {
    "file": "gf4d.frm",
    "entry": "Mandelbrot",
    "parameters": {"bailout": 4.0},
    "functions": {"bailfunc": "cmag"}
  }
}
```

Bare filenames such as `gf4d.frm` are searched in each formula directory in order.
The default search path is `formulas`, relative to the working directory.
Repeat `--formula-path DIR` to replace it with an explicit ordered list:

```text
hyperfractal foo.hf --formula-path custom --formula-path formulas
hyperfractal --formula-path C:\path\to\formulas
```

Explicit relative paths, such as `.\local.frm` or `subdir\local.frm`, resolve
relative to the JSON file and bypass the search path. Absolute paths also bypass
it. A missing file reports the searched directories; an existing but unreadable
or invalid library produces an error rather than falling back to another copy.
Entry and binding names are case-insensitive; the `@` prefix is optional.
Unspecified bindings retain source defaults. Bool/int/float parameters accept
their corresponding JSON values, complex parameters accept `[real, imaginary]`,
and enum parameters accept an index or a label. Bounds, types, enum labels,
function signatures, unknown names, and unsupported execution are validated.
Formula iteration limits must be positive and fit a signed 32-bit integer.
Provide context-dependent defaults explicitly in JSON.

**Formula controls** are always visible in a scrollable vertical panel to the
right of the image. Startup loads `gf4d.frm` through the search path and displays
the Mandelbrot controls without opening a file picker. The initial image already
uses the formula compiler; editing controls never switches renderer modes.

Click **Choose formula file...** to open a native file selection dialog.
Cancelling keeps the current view and settings. Choose a **Fractal** entry or click
**Use entry**. Schema-driven controls expose numeric, complex, bool, enum, and
function values, with labels above the fields and hint/bounds tooltips.
The **Fractal** menu lists the selected library's entries, including Mandelbrot
and Burning Ship in `gf4d.frm`.
Switching entries, choosing a file, **Use entry**, and **Home** all restore defaults.
View defaults honor `center`/`xycenter`, `xcenter`, `ycenter`, `magn`/`magnitude`
(horizontal span), and `maxiter`. Missing settings use center `[-0.5, 0]`,
span `3.5`, and 1000 iterations. Invalid defaults are reported without replacing
the current view. Editing individual controls retains the current view.
Invalid edits are logged and shown without replacing the current view.

Libraries are parsed once per explicit load; analyzed entries are cached and
shared immutably. Each worker owns its last specialized formula kernel.
Numeric-only edits and zoom/restart create new immutable parameter snapshots
without reparsing or regenerating code. Function edits cancel the old generation
and compile replacement code on each worker from the existing definition.
New library loads create new definitions and specializations.

All formula batches initially use four scalar calls. Context uses each pixel,
the view center, magnification
`3.5 / width`, zero `zwpixel`, and the scalar default tolerance `1e-9`.
The fixed palette uses `numiter + 1` for non-solid points without the inside
fate bit; inside/solid points are black. This honors final fate changes and the
formula's actual bailout, including its comparison at the escape boundary.
Invalid escape counters and integer arithmetic errors are explicit render
failures, not black pixels or fallback calculations. Coloring formulas,
transforms, composition, resource/color execution, and generic SIMD remain
outside this phase.

`cargo test` includes formula image goldens for Mandelbrot, Burning Ship, and
selected cosine parameters, independent numerical/pixel references, schema
controls, kernel reuse, live function/value replacement, cancellation, and shutdown.
For example:

```text
cargo run -- tests\fixtures\formula_functions.hf --render formula.png
cargo run -- tests\fixtures\formula_mandelbrot.hf
```

Python is needed only for regeneration, not building or running the Rust compiler.
Existing `function` JSON fields remain supported as formula-entry aliases.

### Image regression fixtures

`tests/fixtures` contains paired JSON parameters and reference PNGs for the default
Mandelbrot view and a zoomed Burning Ship view, both at 128 x 96 with 1000 iterations.
Run `cargo test --test cli matches_checked_in_png` to regenerate them into temporary
files and compare dimensions, format, and every decoded RGBA pixel exactly.
PNG compression and metadata differences do not affect the comparison. Failures
report the first differing pixel's coordinates and RGBA values.

Only update reference images after reviewing an intentional rendering change:

```text
cargo run --release -- tests\fixtures\default_mandelbrot.hf --render tests\fixtures\default_mandelbrot.png
cargo run --release -- tests\fixtures\zoomed_burning_ship.hf --render tests\fixtures\zoomed_burning_ship.png
```

## Cranelift JIT

Run `cargo run --example jit_escape` to build the Mandelbrot escape loop from
inline Cranelift IR, compile it to native machine code in memory, and call it.
The example prints the generated IR and checks results for known points.
Run `cargo test --example jit_escape` for iteration-boundary cases and comparison
against a Rust reference over a grid of points.

The native signature is `extern "C" fn(f64, f64, u32, *const u32) -> i64`:
zero means no escape within the iteration limit, positive results are the escaping
iteration, and -1 means cancelled. The pointer addresses an `AtomicU32` flag.
Both kernels poll cancellation every 64 iterations; Rust uses relaxed atomic loads
and Cranelift uses its sequentially consistent `atomic_load` instruction.
The owning JIT module and borrowed atomic flag stay alive throughout each call.
The scalar example's safe wrapper returns `Orbit` variants. These hard-coded
Rust and JIT kernels remain historical references for tests and standalone
benchmarks; the viewer uses the formula compiler described above.
Generated code runs with the process's privileges, not in a sandbox.
The Rust, scalar JIT, and SIMD batch kernels implement both fractals; the existing
benchmark workloads remain Mandelbrot workloads.

### Benchmark

Run `cargo bench --bench escape_benchmark` to compare the actual Rust
kernel with the JIT, including cancellation polling against the same zero flag.
The benchmark checks every point against Rust before measurement. Criterion
handles warm-up, sampling, statistical estimates, and confidence intervals for
initial-view, interior, and immediately escaping points. It also measures an
indirect Rust call to distinguish call
overhead from kernel execution. Compilation, point allocation, GPU work, and
multi-threaded rendering are excluded. Cranelift uses its default optimization
settings (`none`). `cargo bench` uses optimized builds.

Both suites report time per full workload pass and throughput in pixels per second.
Criterion is a development-only dependency; it is not linked into the viewer.
HTML reports and measurement data are saved under `target/criterion/`.
To save and compare a named baseline:

```sh
cargo bench --bench escape4_benchmark -- --save-baseline before
cargo bench --bench escape4_benchmark -- --baseline before
```

Append a filter after `--` to run selected cases, for example
`cargo bench --bench escape4_benchmark -- immediate_escape`.
Criterion runs cases separately rather than using the former rotating-order harness.

### Four-point SIMD experiment

Run `cargo bench --bench escape4_benchmark` to compare `escape4` in
plain Rust, four sequential scalar Cranelift calls inside one native batch call,
and two `F64X2` vectors processing all four pixels in lockstep. The scalar batch
reuses the scalar IR generator. Neither experimental batch implementation is
used by the viewer.

Each implementation takes four `[real, imaginary]` points, an iteration limit,
and the same atomic cancellation flag, and returns `Option<[u32; 4]>`. Counts are
one-based; zero means no escape within the limit. Cancellation discards the whole
batch (`None`); a zero limit still returns four zero counts. SIMD lane masks retain
each pixel's first escape iteration while other lanes continue. Cancellation is
polled every 64 iterations; concurrently cancelled runs can stop at different
points because scalar and SIMD execution orders differ.
The batch C ABI takes input, flag, and output pointers plus the iteration limit;
its `u32` return is a status (zero for success, one for cancellation), while the
four counts are written to the output buffer.

The benchmark checks every batch against Rust before timing, and Criterion
measures all three implementations separately at Cranelift
optimization levels `none` and `speed`. Inputs normally group four neighboring
horizontal pixels; an additional mixed interior/exterior workload demonstrates
lane divergence. Compilation, input allocation, GPU work, and worker scheduling
are excluded. There are no performance pass/fail thresholds.
Run `cargo test --bin hyperfractal jit4::tests` for mixed-lane, iteration-boundary,
nonfinite-input, grid/permutation, and cross-thread cancellation regression tests.

# Desired features
- can use GPU
- support Windows, Linux
- compile user-supplied functions (same language as gnofract4d?)
- higher precision possible (double double, quad double)

# Implementation direction
- main program in Rust
- compile via JIT library rather than requiring external C compiler
