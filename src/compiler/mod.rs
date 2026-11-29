//! Formula-language frontend and reusable semantic definitions.
//! Parsing and analysis do not generate executable code.
//!
//! ```
//! use hyperfractal::compiler::{parse, Diagnostic, Limits};
//!
//! let library = parse("Example {\ninit:\nz = 0\nloop:\nz = z*z + #pixel\n}\n",
//!                     &Limits::default())?;
//! assert!(library.diagnostics.is_empty());
//! assert!(library.formulas[0].is_valid());
//! assert_eq!(library.formulas[0].name, "Example");
//! # Ok::<(), Diagnostic>(())
//! ```
//!
//! Function choices are bound without reparsing or changing the typed definition:
//! ```
//! use hyperfractal::compiler::{analyze, parse, typed::FormulaKind, Limits};
//! let library = parse(
//!     "Example {\nloop:\nz=@f(z)\nbailout:\n|z|<4\ndefault:\nfunc f\ndefault=sin\nendfunc\n}",
//!     &Limits::default()).unwrap();
//! let definition = analyze(&library.formulas[0], &library.source, FormulaKind::Orbit).unwrap();
//! let function = definition.function_parameters()[0].id;
//! let mut bindings = definition.default_bindings().unwrap();
//! bindings.set_function(function, "cos").unwrap();
//! bindings.check_core_support().unwrap();
//! assert_eq!(definition.function_parameters()[0].default, "sin");
//! ```

mod analyze;
pub mod builtins;
pub mod lexer;
pub mod scalar;
pub mod typed;
pub use analyze::analyze;
pub mod bindings;
mod parser;
pub mod source;
pub mod syntax;

pub use parser::{parse, ParseOutput};
pub use source::{preprocess, Diagnostic, Limits, Location, PreprocessedSource, Severity, Span};
