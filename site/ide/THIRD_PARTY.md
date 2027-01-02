# Optional browser IDE components

Course source and editor integration are separate from third-party runtimes. Dependencies are locked in `package-lock.json`; their JavaScript licenses accompany the generated assets.

- CodeMirror 6, Lezer, et al. — MIT; https://codemirror.net/ and https://lezer.codemirror.net/.
- browsercc 0.1.1 — MIT; https://github.com/BertalanD/browsercc. The upstream toolchain includes LLVM/Clang, LLD and libc++ (Apache-2.0 WITH LLVM-exception), WASI libc (Apache-2.0 WITH LLVM-exception/MIT/BSD components): https://github.com/llvm/llvm-project and https://github.com/WebAssembly/wasi-libc. Build source is in the upstream browsercc project. No changes to the compiler assets are made here.
- browser_wasi_shim 0.4.2 — MIT OR Apache-2.0; https://github.com/bjorn3/browser_wasi_shim.
- Pyodide 0.27.7 — MPL-2.0; source and build instructions: https://github.com/pyodide/pyodide/tree/0.27.7 (Python/CPython and third-party package licenses remain their own). https://www.python.org/psf/license/. Optional wheels use official Pyodide distribution.

Runtime binaries are built/downloaded only when deploying the optional IDE. No sources typed by the learner go to a compilation service. Python packages can be downloaded from the versioned official Pyodide CDN. Neither WASI C++ nor Pyodide exercises run native NVIDIA CUDA kernels.
