# MatrixLab — Eight CPU Matrix Multiplication Implementations

**Project 6 | Matrix Multiplication | Standalone C++ Source Code**

## 1. Project overview

MatrixLab investigates the theoretical complexity and experimental performance of eight standalone CPU matrix multiplication implementations. The project compares conventional multiplication, loop-order optimization, multithreading, rectangular divide-and-conquer recursion, and hybrid Strassen multiplication with and without zero padding.

Each implementation computes `C = A × B`, where A has dimensions `m × p`, B has dimensions `p × n`, and C has dimensions `m × n`. The original programs use `std::vector<std::vector<int>>` for matrix storage and `std::chrono::steady_clock` for runtime measurements in milliseconds.

This README accompanies `MatrixLab_Eight_Implementations_Source_Code_Submission.pdf`. It documents the eight standalone programs, not the separate Qt live-scalability application or CUDA project.

## 2. Source files and algorithm selection

The filenames below are suggested names for saving the eight independent programs. Each program has its own `main()` function and must be compiled separately.

| ID | Title as supplied | Suggested source filename | Distinguishing implementation feature |
|---:|---|---|---|
| 1 | Brute Force Original | `implementation_1.cpp` | Conventional `i-j-k` loop ordering; sequential |
| 2 | Brute Force Original Switched | `implementation_2.cpp` | Conventional `i-k-j` loop ordering; sequential |
| 3 | Brute Force Threaded AI CODE | `implementation_3.cpp` | `i-j-k` multiplication with independent output-row groups |
| 4 | Naive Recursive MPN Threaded ORIGINAL | `implementation_4.cpp` | Index-based rectangular recursion with four top-level workers |
| 5 | Strassen Cutoff Padded Threaded Original | `implementation_5.cpp` | Power-of-two padding; cutoff 128; seven top-level product workers when enabled |
| 6 | Strassen Cutoff Sequential Not Threaded | `implementation_6.cpp` | No padding; cutoff 256; sequential products |
| 7 | Strassen Cutoff Threaded Sequential Original | `implementation_7.cpp` | No padding; cutoff 256; seven top-level product workers when enabled |
| 8 | Strassen Padded Threaded with Cutoff Original | `implementation_8.cpp` | Power-of-two padding; cutoff 64; seven top-level product workers when enabled |

All eight numbered implementations are present and distinct. They are eight implementation variants, not eight fundamentally different mathematical algorithms. In particular, #1 and #2 differ in loop ordering, #5 and #8 in cutoff, and #6 and #7 in threading. The numbering follows the latest eight-program submission.

## 3. Algorithm design and complexity

### #1 and #2 — Conventional multiplication

Both calculate each output element from products of the corresponding row of A and column of B. Version #1 uses the `i-j-k` order, which traverses B vertically in the innermost loop. Version #2 switches the two inner loops to `i-k-j`, accessing B and C along contiguous rows and reusing `A[i][k]`. This may improve spatial locality, cache-line utilization, prefetching and compiler vectorization without changing the number of scalar multiplications or asymptotic work.

### #3 — Threaded brute force

The program obtains a suggested worker count through `std::thread::hardware_concurrency()`, falls back to four if the returned count is zero, and caps the count at the number of rows. Each worker computes a disjoint group of output rows. All created threads are joined before the multiplication function returns. Thread creation, scheduling, uneven row distribution and shared hardware resources can limit the attainable speedup.

### #4 — Naive recursive MPN multiplication

The three dimensions are independently divided into floor and remainder halves. Eight recursive products contribute to four output quadrants. Index offsets are passed rather than allocating copies of the input quadrants. A zero-sized subproblem returns immediately; the scalar base case is reached when `m == 1 && p == 1 && n == 1`. The initial parallel call creates four workers, one for each output quadrant; each performs its two contributions sequentially. Further recursive calls are nonparallel. This avoids overlapping writes to the same output elements and uncontrolled recursive thread creation.

### #5 and #8 — Padded hybrid Strassen

The largest of the three original dimensions is rounded up to the next power of two, and both input matrices are copied into zero-filled squares. Strassen partitions its input into quadrants, calculates ten sum/difference matrices (`S1`–`S10`), computes seven products (`P1`–`P7`) and combines them into four output quadrants. Conventional `i-k-j` multiplication replaces recursion at dimensions of 128 or below (#5) or 64 or below (#8). The initial parallel branch requires `n >= 256` and the parallel flag; recursive child calls do not create additional workers. The supplied code allocates eight quadrant matrices before checking the cutoff, so even its conventional base case incurs those allocations.

The padded result remains square in these standalone programs; the printed preview is restricted to the original result dimensions. There is no explicit trimming operation in their timed sections. Crossing a power-of-two boundary can sharply increase storage and computation, while different original dimensions within the same padding interval have the same internal square size.

### #6 and #7 — Hybrid Strassen without padding

The wrapper selects the largest common square, `q = min(m, p, n)`, performs Strassen on that square and uses conventional loops for the remaining shared dimension, rows and columns. Odd square dimensions above the cutoff are handled by computing the `(n-1) × (n-1)` core and adding omitted contributions. Both versions use conventional `i-k-j` multiplication at square dimensions of 256 or below. Version #6 is sequential; #7 permits seven top-level product workers in its parallel branch. The base-case return precedes the threading branch, so a square core at or below the cutoff does not activate those workers.

| Implementations | Computational work |
|---|---|
| #1, #2, #3 | Θ(mpn); Θ(n³) for square inputs |
| #4 | Θ(mpn) scalar multiplication work; Θ(n³) for square inputs with constant-overhead index subdivision |
| #5, #8 | Θ(s^log₂7) for padded square dimension s, with a fixed cutoff |
| #6, #7 | Θ(q^log₂7) for the square core, plus conventional remainder work; Θ(n^log₂7) for square inputs |

The standard square Strassen recurrence is `T(n) = 7T(n/2) + Θ(n²)`, giving an exponent of approximately 2.8074. These work bounds do not imply equivalent elapsed times or guaranteed parallel speedups. Rectangular remainder work, memory allocation, loop ordering, padding, recursion and thread management affect practical performance.

## 4. Requirements and compilation

- C++17-compatible compiler, such as GCC, Clang or MSVC.
- C++ standard library, including vectors, threads and chrono.
- A 64-bit build and sufficient system memory are recommended for large matrices.
- No Qt, CUDA, third-party matrix library or external runtime dependency is required for these standalone programs.

Save each implementation separately. Example using GCC on Linux, WSL or a compatible MinGW environment:

```sh
g++ -O3 -std=c++17 -pthread implementation_1.cpp -o implementation_1
./implementation_1

g++ -O3 -std=c++17 -pthread implementation_7.cpp -o implementation_7
./implementation_7
```

Replace the implementation number to compile any other variant. On Windows the executable may be named with `.exe`. Use identical optimization settings for comparable benchmarks. Do not link all eight source files into one executable because each defines its own `main()` and some use the same function names.

The first two supplied programs do not explicitly include `<cstdlib>` and `<ctime>` despite using `rand`, `srand` and `time`. If the compiler reports missing declarations, add those standard headers locally; the submitted source listing is preserved as supplied. These commands are build instructions, not a claim that a new compilation has been performed.

## 5. Running the programs

1. Open the desired standalone `.cpp` file.
2. Set `numX`, `numY` and `numZ` in `main()` to the desired values of m, p and n, respectively.
3. Compile that program with optimization enabled and run the executable.
4. Read the reported runtime in milliseconds and inspect the calculated output.

The supplied default dimensions are `numX = 5000`, `numY = 5001`, and `numZ = 5002` for all eight programs. Inputs are generated with `rand() % 100 + 1` and seeded with `srand(time(0))`.

Versions #1–#3 print every result element and report runtime before and after printing. Versions #4–#8 display up to the first 5 × 5 result elements and report the runtime. Printing is outside the measured multiplication interval, but printing millions of elements can still substantially increase overall application execution time.

For an initial correctness check, start with a small rectangular input such as m = 4, p = 5, n = 6. For a classroom scalability demonstration, use smaller dimensions than the original 5000-size defaults. A suggested sweep is m = 64, 128, 192, 256, 320, 384, 448 with p = m + 1 and n = m + 2. The standalone programs do not automatically execute this sweep; the separate MatrixLab Qt application provides automated sweeps and live plots.

## 6. Benchmark timing and interpretation

The original timers surround the multiplication call. Their exact coverage differs by implementation:

| IDs | Operations inside the original timed interval | Operations outside the interval |
|---|---|---|
| #1–#3 | Result allocation, conventional multiplication, worker creation/joining for #3 | Input generation and output printing |
| #4 | Recursive multiplication and worker creation/joining | Initial C allocation, input generation, output printing |
| #5, #8 | Strassen computation, internal temporary allocations and thread management | Original/padded input preparation, initial padded C allocation and preview printing |
| #6, #7 | Complete no-padding wrapper, including C allocation, square-core multiplication, remainder handling and applicable threading | Input generation and preview printing |

The standalone timers are not identical end-to-end measurements of the full cost of producing C. For fair comparisons, use identical input matrices and consistent timing boundaries that include algorithm-specific preparation and result conversion when applicable. Since `time(0)` seeds each standalone program separately, unchanged programs do not guarantee identical inputs between executions. A fixed seed or shared saved matrices are recommended for controlled experiments.

For reporting runtime versus input size, record repeated measurements, use the median as the representative result and retain the minimum and maximum to describe variability. The original programs report a single measured runtime per execution. The separate Qt application automates repeat trials and graphing; those features are not part of these eight standalone sources.

Speedup at a given input size is calculated as `baseline runtime / implementation runtime`, with #1 as the conventional baseline. The fastest variant may change with input size, padding boundaries, compiler settings, thread count and hardware.

## 7. Limitations, verification and troubleshooting

- The original programs use signed `int` arithmetic. Large values or dimensions can overflow intermediate Strassen sums/products even when a final answer would fit. The standalone sources do not implement a general overflow guard. Use smaller dimensions and values for validation or use a suitably wider arithmetic type in a separately modified version.
- Large padded matrices and Strassen temporaries can require substantial memory. The default dimensions produce an 8192 × 8192 padded square in #5 and #8. Allocation may fail or execution may take considerable time.
- Scalar-level recursive multiplication in #4 can require a very large number of function calls; the original default may be impractical for a demonstration.
- #1–#3 assume nonempty rectangular inputs when indexing the first row; #4–#8 are driven by positive dimensions in their standalone `main()` functions. The no-padding wrappers explicitly reject empty or incompatible matrices.
- To verify results, run all variants on identical small input matrices and compare every original output element with #1. Include odd dimensions, rectangular shapes and dimensions near the cutoffs. For padded results, compare only the original `m × n` region. A printed 5 × 5 preview alone cannot establish complete correctness.
- If compilation fails, verify the selected C++ standard, required headers and thread support. If performance is unexpectedly poor, confirm Release/`-O3` settings, reduce the test dimensions and avoid concurrent benchmarks or background workloads.

The source-code submission was checked for the presence of all eight numbered variants, distinct implementation logic, and the supplied cutoff values. No new compilation or numerical correctness benchmark is claimed by this README.

## 8. References and AI-assisted development disclosure

The source comments identify the original implementations, AI-assisted debugging and AI-generated demonstration variants. Version #3 is labeled `AI CODE`. Versions #6 and #7 include the statement `AI CREATED CODE BASED ON CODE 4 FOR DEMO PURPOSES`; that disclosure applies to #7 despite the word `Original` in its title. Versions #4, #5 and #8 include AI-debugging acknowledgments for relevant implementation details. Versions #1 and #2 retain their original timing/debug comments.

The padded Strassen source comments refer to the Cormen textbook (equation/page references as supplied), the class coin-collection algorithm and the following pseudocode reference:

- [Strassen's Algorithm Pseudocode — Scribd](https://www.scribd.com/document/813051577/Strassens-Algorithm-Pseudocode) (as cited in the supplied code; original textbook source not identified in those comments).
- OpenAI ChatGPT — AI-assisted technical discussion, debugging and demonstration implementation development, as disclosed in the source comments and separate MatrixLab references and AI-assisted development disclosure.

This README documents the supplied source; it does not change the algorithms, establish independent authorship, or certify runtime results on a particular machine.
