# MatrixLab — CUDA & Qt

**Project 6 | Matrix Multiplication | Source code README**

## 1. Project overview

MatrixLab is a C++17 / Qt 6 Widgets desktop application that implements and benchmarks seven CPU matrix multiplication algorithms and seven corresponding CUDA GPU implementations. It supports rectangular integer matrices A (m × p) and B (p × n), producing C (m × n).

The application provides random matrix generation, an algorithm selector, source-code viewing, matrix previews, runtime measurements, a logarithmic performance chart, and result comparison. The CUDA implementation is compiled into a separate Windows DLL loaded at runtime.

## 2. Project files

| File | Purpose |
|---|---|
| `matrix_cuda.cu` | CUDA kernels, GPU recursion, Strassen helpers, device memory management and exported GPU dispatch function. |
| `matrix_algorithms.h` | Seven CPU implementations, dimension validation and CPU dispatch. |
| `main.cpp` | Qt interface, matrix generation, CPU/GPU execution, worker processes, timing and result visualization. |
| `CMakeLists.txt` | Builds the Qt executable and CUDA DLL; copies the DLL and source files beside the executable. |
| `matrix_background.png` | Optional graphical background asset. |
| `test_cpu.cpp`, `test_cuda.cpp` | Optional verification targets referenced by CMake; their source files must be available to enable those targets. |

## 3. Algorithm selection

The following numbers are the application’s displayed algorithm numbers. CUDA modes 0–6 correspond to CPU indices 0–6; the GUI maps GPU indices 7–13 to those modes.

| CPU # | GPU # | CUDA mode | Algorithm |
|---:|---:|---:|---|
| 1 | 8 | 0 | Brute force (GPU: 8 × 8 thread blocks) |
| 2 | 9 | 1 | Brute force threaded (GPU: 16 × 16 blocks) |
| 3 | 10 | 2 | Rectangular recursive MPN (GPU: four streams) |
| 4 | 11 | 3 | Padded threaded Strassen, cutoff 64 |
| 5 | 12 | 4 | Padded threaded Strassen, cutoff 128 |
| 6 | 13 | 5 | Unpadded sequential Strassen, cutoff 256 |
| 7 | 14 | 6 | Unpadded threaded Strassen, cutoff 256 |

Both brute-force GPU variants execute parallel kernels. The sequential Strassen GPU variant runs its recursive products without the seven-way host-thread/stream split, not without GPU parallelism.

## 4. Requirements and build configuration

The supplied CMake configuration targets Windows for CUDA support. Its default settings are:

- CMake 3.19 or newer; C++17.
- Qt 6.5 or newer with Core and Widgets, using a compatible MSVC Qt kit.
- NVIDIA CUDA Toolkit 13.5 (`nvcc.exe`), a compatible NVIDIA driver and GPU.
- NVIDIA GeForce RTX 5060 as the configured GPU target; CUDA architecture `sm_120`.
- Visual Studio 2026 Community C++ toolset (MSVC x64), with a compatible Windows SDK and CUDA-supported host compiler.

Install the necessary software and keep the four required source files together in the project directory. Adjust the CMake cache variables if your installation or GPU differs from the supplied defaults. Actual toolkit/compiler compatibility depends on the installed versions.

### Option A — Qt Creator

1. Open `CMakeLists.txt` in Qt Creator.
2. Select the installed Qt 6 MSVC x64 Desktop kit and configure the project.
3. If necessary, change the `CUDA_NVCC`, `CUDA_ARCH` or `MSVC_ROOT` CMake cache settings.
4. Build the project in Release mode and run `MatrixLabYellow`.

### Option B — command line (Windows)

Open an x64 Visual Studio Developer Command Prompt. With CMake and Ninja installed and available on PATH, run from the project directory:

```bat
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="C:/Qt/<version>/msvc2022_64"
cmake --build build
build\MatrixLabYellow.exe
```

Replace the example Qt path (including `<version>` and the kit folder if different) with the actual compatible Qt installation. Use a fresh build directory if switching kits or generators.

CMake settings that may require overrides:

| Variable | Supplied default |
|---|---|
| `CUDA_NVCC` | `C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.5/bin/nvcc.exe` |
| `CUDA_ARCH` | `sm_120` |
| `MSVC_ROOT` | `C:/Program Files/Microsoft Visual Studio/18/Community/VC/Tools/MSVC` |

CMake selects the newest toolset folder under `MSVC_ROOT` and invokes `nvcc` with that compiler. The build generates `matrix_cuda.dll` and copies it and the two algorithm source files beside the executable. If running outside Qt Creator, ensure Qt runtime DLLs and platform plugins are available; the project also includes a Qt install/deployment script.

## 5. Running MatrixLab

1. Set **C Rows** (m), **C Columns** (n), and **Shared p**, or enable **Random p**.
2. Click **Generate Random** to create A and B with integer values from 1 to 100. Click it again after changing dimensions.
3. Choose a CPU or CUDA algorithm from the selector and click **Run**.
4. Inspect the runtime, output matrix preview and selected source code. Matrix previews display up to 8 rows and 8 columns; the computation uses the complete matrices.
5. For a direct comparison, select dimensions no greater than 128 in all three axes, generate matrices, then click **Compare All**. The application executes the 14 variants on identical inputs, comparing each complete result with CPU brute force.
6. Use **Stop** to terminate a running worker process if needed. Large single-algorithm tests may require considerable time or memory.

### Execution and CUDA design

`main.cpp` starts a separate instance of the application in `--matrix-worker` mode. Inputs and outputs are serialized to temporary files. The worker dispatches CPU algorithms directly or loads `matrix_cuda.dll` using Qt's `QLibrary` and resolves the exported function `multiplyCUDAAlgorithm`.

GPU inputs are flattened to row-major arrays, transferred to device memory, processed, and copied back to the host. The CUDA kernels use distinct leading dimensions for rectangular arrays: A uses p, while B and C use n. Device buffers are released through their owning C++ objects.

The recursive GPU version assigns four distinct output quadrants to four CUDA streams, using a conventional GPU kernel when m × p × n is at most 128³. Padded Strassen uses the next power of two and trims the output; unpadded Strassen uses q = min(m, p, n), handles odd square sizes and calculates the remaining rectangular contributions separately. Parallel Strassen can distribute seven independent products across host threads and CUDA streams.

### Benchmark timing and interpretation

- CPU: the elapsed time covers the CPU algorithm dispatch and computation, including internal allocations and padding where applicable.
- CUDA: measured time includes host array conversion, device allocation, host/device transfers, GPU operations, synchronization, and result conversion. It excludes DLL loading and worker-process disk I/O.
- The live elapsed-time display during execution is a worker wall-clock indicator; completed benchmark results use the measured algorithm time.
- Compare results on identical matrix dimensions and inputs. GPU speedups depend on workload, memory, launch overhead, padding and hardware; smaller cutoffs are not automatically faster.

## 6. Limits, verification and troubleshooting

| Limit | Behavior in the supplied code |
|---|---|
| Dimensions | Each of m, p and n is between 1 and 10,000. |
| Combined matrix storage | Rejects m × p + p × n + m × n above 250,000,000 elements. Additional temporary memory is not covered by this limit. |
| Compare All | All three dimensions must be at most 128. Use individual runs for larger cases. |
| Padded Strassen | Rejects padded square dimensions larger than 8,192. Memory allocation can still fail below this limit. |
| Large calculations | The GUI warns about expensive allocations and operations before proceeding. |

**Verification:** begin with a small rectangular input such as m = 4, p = 5, n = 6. Run Compare All and check the status for “All results match” or a mismatch warning. This is a suggested verification procedure, not a claim that a test has already been run. Optional test targets are disabled by default; set `MATRIXLAB_BUILD_TESTS=ON` only when the referenced test sources are present.

| Symptom | Check |
|---|---|
| CUDA compiler not found | Check `CUDA_NVCC` and the installed toolkit path. |
| MSVC toolset or `cl.exe` not found | Check `MSVC_ROOT` and install the compatible x64 C++ tools. |
| Qt configuration or startup fails | Check the Qt kit, CMake prefix path and runtime deployment. |
| CUDA DLL load fails | Ensure `matrix_cuda.dll` is beside the executable and its dependencies are available. |
| CUDA error code / memory failure | Check driver, architecture, available GPU memory and dimensions. Try a smaller matrix or an unpadded method. |
| Source viewer cannot read a file | Keep `matrix_cuda.cu` and `matrix_algorithms.h` next to the executable. |

## 7. AI-assisted development disclosure

The CUDA implementation and Qt framework development were AI-generated using OpenAI ChatGPT, as disclosed in the MatrixLab project documentation. The CPU algorithm header integrates the project's CPU implementations into the benchmark application. Refer to the separate MatrixLab references and AI-assisted development disclosure for the original algorithm authorship and individual AI-assisted implementations.

This README describes the supplied source and CMake configuration. It does not certify successful compilation, GPU compatibility or benchmark correctness on a particular system. The source files have not been modified for this README.
