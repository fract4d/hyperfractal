# hyperfractal
Experiment for a new fractal generation program. Not functional yet

## Running

Run `cargo run` to open the Hello UI in a desktop window. The application uses
`dear-app` to manage winit window/input handling and WGPU 30 rendering,
including managed font textures. A compatible GPU driver is required.
Fractal generation is not implemented yet.

# Desired features
- can use GPU
- support Windows, Linux
- compile user-supplied functions (same language as gnofract4d?)
- higher precision possible (double double, quad double)

# Implementation direction
- main program in Rust
- compile via JIT library rather than requiring external C compiler
