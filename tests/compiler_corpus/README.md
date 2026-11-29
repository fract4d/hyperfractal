# Formula compiler compatibility corpus

Stage 1 provides fixtures, not a Rust formula compiler. The sources and input
strings are reused from gnofract4d. Regeneration needs that repository; ordinary
Rust consistency tests need neither Python nor a sibling checkout.

## Contents

- [The root formulas directory](../../formulas/): byte-for-byte copies of all 14
  formula-language libraries.
  `.frm`/`.ufm` contain orbit formulas, `.cfrm`/`.ucl` coloring formulas, and
  `.uxf` transforms. Coloring files are not native C source.
- `manifest.json`: 533 entries with stable `filename::formula-name` identities,
  source lines and SHA-256 fingerprints, section/node inventories, discovered
  parameter types/defaults/metadata, function signatures/default bindings/choices,
  typed operation and conversion facts, warnings, and per-stage outcomes.
  A failed analysis explicitly marks its parameter schema incomplete.
- `cases.json`: statically resolved inputs from the legacy compiler tests,
  preprocessed text, tokens, normalized syntax, semantic facts and diagnostics.
  Original file/test/line provenance and precedence-equivalence pairs are retained.
  The complete selected-test-method catalog and unresolved inputs are explicit.
- `language.json`: legacy types, implicit conversions, and ordered standard-library
  overload signatures. Resolution uses the first compatible signature.
- `coverage.json`: entry-level diagnostic inventory, stage totals, feature matrix,
  and test categories: preprocessing, syntax, names/types, parameters, control flow,
  builtins, and execution.

`sterling2.txt` is recorded separately as a non-formula companion, with its source
fingerprint; it is not copied into the language corpus.

All 533 entries parse. **532 analyze and generate C independently with their
default function bindings.** `experiments.cfrm::OrbitTrace` fails analysis with
`Unknown function plot on line 1057`; C generation is therefore not attempted.
The isolated C-generation path follows the legacy `fc.compile_one` implementation.
Generated C and Python IR objects, temporaries, and labels are not fixture outputs.
Defaults retain the legacy source-level values, including RGB triplets for some
color parameters; they are not a flattened native parameter block, and no missing
alpha component is invented.

## Refresh and validate

From the hyperfractal repository root:

```text
python tools\export_compiler_corpus.py C:\path\to\gnofract4d --check
python -m unittest tools.test_export_compiler_corpus
cargo test --test compiler_corpus
cargo test --test formula_frontend
cargo test --test formula_semantics
cargo test --test formula_scalar
```

`--check` is the default and does not modify checked-in fixtures. It reimports the
legacy frontend and independently evaluates every entry and extracted test input;
missing/added/changed sources, entries, diagnostics, or oracle implementation
fingerprints cause a nonzero exit status. Run this in compatibility CI wherever
the legacy checkout is available. Rust-only CI checks fixture/source fingerprints,
identities, schemas, coverage, and diagnostic consistency in `compiler_corpus`;
the separate frontend/semantic/scalar suites run the Rust implementation.
The Python tests exercise missing-entry, new-failure, and unexpected-success drift.
The stage-2 frontend test runs the actual Rust preprocessor, lexer, and generated
parser against these fixtures. It checks full normalized syntax for migrated
cases and every library entry's name, line, sections, and syntax feature counts.
Legacy-discarded file-level text is reported as Rust warnings; formula-local
syntax errors invalidate that formula and do not prevent recovering later entries.
The phase-3 semantic test runs actual Rust analysis: all 532 successful libraries
match parameter/function schemas and normalized warning facts, and `OrbitTrace`
retains its unknown-function diagnostic. It also checks all 174 parse-valid migrated
semantic inputs (148 legacy successes and 26 diagnostics), every conversion and
ordered overload, typed-tree consistency, and parameter/function binding validation.
Warning messages/counts are compared independently of diagnostic ordering and
legacy synthetic line numbers; Rust diagnostics use original-source locations.
Migrated error cases check outcomes and meaningful source lines, not legacy
temporary names or canonical control-flow IR shape.

The phase-4 scalar suite compiles and verifies all 455 eligible default-bound
orbit definitions. The remaining 78 entries have explicit outcomes: 36 unsupported
executable definitions, 41 outside the orbit ABI, and the known semantic failure.
`cargo test --test formula_scalar compiler_corpus -- --nocapture` prints rejection
reasons. Separate execution tests compare Mandelbrot/Burning Ship states with
independent scalar references and exercise control flow, coercions, math domains,
function specialization, parameter snapshots, counters/fate, and cancellation.
This is not a claim of execution equivalence for every compiled corpus entry.

Phase 5 connects scalar orbit kernels to the viewer/headless renderer. Tests in
`tests/fixtures` include formula-selected Mandelbrot/Burning Ship and a
parameterized cosine formula. Their PNGs retain `< 4` bailout and legacy
counter-to-palette conversion (`numiter + 1`, inside/solid black), independently
of the older builtin `> 4` goldens. Worker tests cover specialization reuse,
numeric snapshots, live replacement of infinite user loops, and shutdown.
These renderer tests do not expand the compiler's executable type/feature scope
or establish native-C oracle equivalence.

Production builtin signature data is generated independently of these fixtures:

```text
python tools\export_builtin_registry.py C:\path\to\gnofract4d
python tools\export_builtin_registry.py C:\path\to\gnofract4d --update
```

For an intentional compatibility change:

```text
python tools\export_compiler_corpus.py C:\path\to\gnofract4d --update
```

Review the source, semantic, diagnostic, and coverage changes before committing.
The exporter never removes obsolete fixtures automatically; remove obsolete files
explicitly after review. Output is deterministic and does not contain machine paths
or timestamps. `--output` selects a destination repository root: libraries go into
its `formulas/` directory and expectations into `tests/compiler_corpus/`.
Python 3.6 or newer and the legacy repository's bundled parser
modules suffice; the exporter does not import the platform-bound test harness.

## Boundaries and known gaps

The method catalog covers seven test modules. Inputs are extracted through a
restricted Python AST evaluator, not by executing arbitrary test code.
Dynamic generated expressions and a manual environment-dependent experiment are
listed under `unextracted_inputs`; methods testing Python-only data structures
may have no formula-string input. Type/overload facts are exported directly as
portable language tables rather than retaining Python objects.

Migrated legacy execution cases preserve assertions' expected stdout and section,
where statically available, but **have not been compiled or executed by the scalar
suite**. `null`
stdout means a dynamically constructed reference, not an expected runtime result.
Successful C generation does not establish successful native compilation,
execution, or Cranelift lowering. Legacy native-C execution remains explicitly
unverified, and the oracle feature matrix reports zero native-verified entries;
the Rust scalar suite's compilation/execution coverage is reported separately.

The migrated `repeat/until` parser case also includes an independent analysis
probe documenting the legacy semantic gap. A `global` section can be translated,
but the legacy default C execution template does not interpolate it; its runtime
behavior must not be inferred from C-generation success.
Rust analysis preserves typed repeat/global structures but explicitly rejects their
core lowering. Hyper/color/resource/array operations and randomness are likewise
retained with unsupported-execution diagnostics. Large integer literals, including
the legacy `testReallyBigInt` input, retain their spelling and semantic structure but
cannot execute in the initial signed-32-bit backend. No lossy truncation is performed.
Legacy `default=#center` produces a `null` constant GUI default; Rust preserves
this as an unavailable constant plus a typed initializer and requires an explicit
value when binding. Image calls with two scalar coordinates preserve both coordinates
in a complex constructor; image execution itself remains deferred.

Later Rust stages should compare specialized backend results against these
expectations as well. Do not treat fixture
consistency tests as a substitute for running that implementation. Function
parameters remain symbolic in analysis; selecting another standard-library
implementation regenerates specialized code without reparsing the source.
