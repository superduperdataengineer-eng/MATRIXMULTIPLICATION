# MatrixLab — Live Scalability (White Edition)

A C++17 / Qt 6 Widgets dashboard for the eight supplied CPU matrix multiplication implementations. The user interface follows the supplied MatrixLab layout reference, with a white background, blue accents, source panel, input/output previews, live timer, result summary and eight simultaneous runtime-vs-input-size line graphs (4 columns × 2 rows), plus a ninth live combined comparison panel. No Qt Charts or CUDA dependency is needed.

## Qt Creator (Windows)

1. Extract the ZIP to a normal writable directory.
2. Start Qt Creator and open `CMakeLists.txt` from the extracted `MatrixLabLive` folder.
3. Choose your installed **Desktop Qt 6.2 or newer** C++ kit (e.g. your Qt 6.5+ MinGW or MSVC kit). Choose a **Release** build configuration for representative timings.
4. Configure and build the project. Select **MatrixLabLive** as the run target and run it. CMake automatically builds `MatrixLabWorker` as a dependency; both executables must remain in the same directory. The Worker is a console helper, not the GUI run target.
5. Click **Run All 8** for the complete benchmark, or choose one algorithm and click **Run Selected**. The default sweep is m = 64, 128, 192, 256, 320, 384, 448; A = m × (m+1), B = (m+1) × (m+2). Three trials per input are enabled by default. For a faster classroom demonstration, select one trial.

Command-line alternative (from the project directory, with Qt installed and configured):

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

If CMake cannot find Qt, select a Qt Creator kit or pass `-DCMAKE_PREFIX_PATH=<path to your Qt compiler kit>`; use the Qt kit's matching compiler. On Windows, run the application through Qt Creator or deploy the Qt runtime libraries with `windeployqt` before launching outside the kit environment. No prebuilt Windows executable is included.

## Dashboard

- **Run Selected** replaces the selected algorithm's chart data only. Other charts remain visible. **Run All 8** clears all eight series and benchmarks in increasing input-size order.
- Each finished trial contributes its measured runtime. The plotted point is the current median of completed trials; hollow markers indicate incomplete trial sets. The shaded region and whiskers show observed minimum/maximum. The running trial has a live elapsed timer and chart position marker. No synthetic timings are drawn while multiplication is still executing.
- **Stop** terminates the isolated worker process, discarding the incomplete trial and preserving completed measurements. The GUI remains responsive. A separate worker avoids unsafe forced cancellation of std::threads inside the numerical algorithms.
- Double-click an individual chart to enlarge it. The ninth **Combined Scalability — Live** panel sits beside the eight individual charts. Click its **Maximize** button, double-click its chart, or use the existing **Combined Graph** toolbar button to open a maximized non-modal comparison window. It updates during the sweep and can be restored or closed without stopping the benchmark. The preview and maximized view use the exact same per-algorithm median samples and colors as the eight individual charts. The logarithmic/linear control is synchronized between both combined views. Distinct line patterns identify #6 and #8 without changing their colors. No values are estimated or reconstructed from screenshots.
- **Export CSV** saves all successful trial runtimes, median, minimum, maximum, exact dimensions, seed, value bound, timing mode and checksum. Speedup is against algorithm #1 at the same input dimension, when its measurement exists.
- Use the splitter handles to resize the top preview area, graphs and summary, or adjust the width of the combined chart panel. The dashboard opens maximized.
- Change start/end/step, dimension offsets, seed, maximum input value or trial count as desired. When benchmark settings change, a prompt prevents incompatible old results from being combined with new ones.

## Algorithm IDs (new order, as supplied)

| ID | Implementation | Details |
|---|---|---|
| 1 | Brute Force Original | i-j-k |
| 2 | Brute Force Original Switched | i-k-j |
| 3 | Brute Force Threaded (AI CODE) | i-j-k, hardware-concurrency row chunks |
| 4 | Naive Recursive MPN Threaded ORIGINAL | index-based rectangular split, four top-level workers |
| 5 | Strassen Cutoff Padded Threaded Original | cutoff 128, threading threshold 256 |
| 6 | Strassen Cutoff Sequential Not Threaded | no padding, cutoff 256 |
| 7 | Strassen Cutoff Threaded Sequential Original | no padding, cutoff 256, seven top-level product workers when active |
| 8 | Strassen Padded Threaded with Cutoff Original | cutoff 64, threading threshold 256 |

These IDs follow the latest pasted code, not the numbering in the earlier seven-chart presentation. The source panel displays the integrated algorithm files; #5 and #8 share a parameterized padded implementation and #6 and #7 share the no-padding implementation. The supplied AI-authorship notes and source reference are preserved where applicable. The GUI and integration were AI-assisted. No CUDA algorithms are included because the eight supplied variants are CPU implementations.

## Benchmark methodology and changes from standalone programs

- The original arithmetic, loop ordering, cutoff values, quadrant equations, index splits, and top-level threading strategies are retained. Standalone `main()` functions and global output matrices are replaced with a dispatcher and local output matrices. Shared helper functions and exception-safe thread joining are used. The padded variants intentionally retain the pre-base-case quadrant allocations in the supplied source. Output padding is trimmed for comparison and previews.
- Inputs use deterministic `std::mt19937` rather than `rand()/time(0)`, so every algorithm receives identical matrices for the same settings. The default values are 1–100. This improves fairness and repeatability; the random number sequence differs from the original code.
- **End-to-end (fair)** (default): times multiplication, output allocation, padding/copying and trimming, excluding input generation, process launch, output serialization, preview drawing and checksum. **Original code timing** reproduces the supplied timing boundaries more closely: padded variants exclude padding setup and trimming, and #4 excludes its initial result allocation. Comparisons between timing modes are not mixed.
- Each trial is a fresh process; this gives a consistent isolation strategy but differs from repeated calls within one process. The displayed live timer includes worker startup/input generation and is not the plotted compute time.
- A conservative memory cap and signed 32-bit overflow guard may reject large Strassen jobs (especially padded jobs). Reduce dimensions or maximum input value if necessary. Large input sweeps can take a very long time, particularly the scalar-recursive implementation. For class, use the default sweep rather than 5000×5001×5002.
- Per-size checksums are compared across available algorithm outputs; checksum agreement is a useful sanity check, not a proof of correctness. A disagreement is marked in the summary tooltip and algorithm name color. The separate self-test performs full element-by-element comparisons to an independent reference.
- All graphs start empty: only actual successful benchmark measurements from the user's computer appear. Timing will vary by processor, compiler, optimization, operating system and system load.

## Validation and known limitations

The standalone C++ benchmark engine was compiled with GCC 14.2 in Release mode. Its self-test passed **152 full matrix comparisons** (19 dimension combinations × 8 implementations), including odd sizes, rectangular inputs and cutoff transitions. The JSON result protocol was also smoke-tested. Qt development libraries were unavailable in the authoring environment, so the Qt Widgets GUI, including the new combined view, was not compiled, launched or visually verified there. Build and test with your Qt Creator kit before presenting.

To test the numerical engine without Qt:

```sh
cmake -S . -B build-core -DMATRIXLAB_BUILD_GUI=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build-core --config Release
ctest --test-dir build-core -C Release --output-on-failure
```

## Files

- `main.cpp`: Qt Widgets window, live sweeps, process control, previews, CSV.
- `chart_widget.h`: custom QPainter charts, median and min/max calculations.
- `worker.cpp`: isolated numerical worker and correctness tests.
- `matrix_algorithms.h`: algorithm dispatch, safety limits, timing, checksums.
- `algorithms/`: adapted numerical implementations and helpers.
- `resources.qrc`: embeds the source files in the GUI.
- `CMakeLists.txt`: Qt Creator/CMake build configuration.
