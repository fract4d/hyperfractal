//! Formula-language frontend. Parsing does not imply executable support.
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

pub mod lexer;
mod parser;
pub mod source;
pub mod syntax;

pub use parser::{parse, ParseOutput};
pub use source::{preprocess, Diagnostic, Limits, Location, PreprocessedSource, Severity, Span};
