# hyperfractal
HyperFractal is a fractal viewing program designed to draw beautiful images of the
Mandelbrot set and many others. You can write your own funtions which will be compiled
on the fly to native code for your computer. 

![Default HyperFractal UI showing Mandelbrot and formula controls](images/default-ui.png)

## Status
Pre-Alpha. Anything may change without notice, most everything contains bugs, and 
a lot of functionality is missing.

## Features
- Cross-platform and should eventually run on Windows, Linux and Mac. Only Windows and Linux tested so far
- JIT compiler takes simple formulas like `z = z*z + c` and compiles on the fly to native code for your system
- Formula language is a dialect of the one used by [UltraFractal](https://www.ultrafractal.com/) 
and a superset of the Fractint parser.
- Multithreaded rendering

### Missing features relative to Gnofract 4D
- Undo/redo
- Antialiasing
- Auto-deepening
- Formula browser
- Animations
- Coloring algorithms
- 4D options
- Many more

## History 
HyperFractal is a descendent of the [Gnofract 4D](https://fract4d.github.io/gnofract4d) program,
by the same primary author.

HyperFractal is a from-scratch rewrite of Gnofract4D, using different technologies:

- Rust in place of Python and C
- Dear imGUI in place of the GTK+ GUI toolkit.
- Cranelift JIT compiler in place of generating C code

When you see a Rust rewrite mentioned in 2026, it's a safe bet that agents were involved,
and this codebase is no exception- quite a lot of the code was generated. 
I have mixed feelings about the whole thing, but nowadays I don't think I'd
ever find the time to do this entirely by hand. 🤷‍♂️


See [agent-readme.md](agent-readme.md) for more long-winded usage and technical documentation.
