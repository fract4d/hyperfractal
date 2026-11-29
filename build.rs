//! Generates the formula parser from the LALRPOP grammar at build time.

fn main() {
    let grammar = std::path::Path::new("src")
        .join("compiler")
        .join("grammar.lalrpop");
    println!("cargo:rerun-if-changed={}", grammar.display());
    lalrpop::Configuration::new()
        .use_cargo_dir_conventions()
        .process()
        .expect("generate formula parser");
}
