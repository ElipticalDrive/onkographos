# fractal-explorer

Interactive fractal explorer in C++ with SFML and Dear ImGui: Mandelbrot and Julia sets, IFS fractals, L-systems, and IFS morphing animations.

## Features

- **Complex fractals:** Mandelbrot, Julia (right-click the Mandelbrot set to pick *c*), Burning Ship, Multibrot (*z^n + c*)
  and the Newton fractal (*z^n − 1*). Smooth (band-free) coloring, built-in palettes and a palette editor with
  `.pal` files, multithreaded rendering, and a zoom animation from the start view into the current view.
- **IFS:** chaos game with per-transform colors and automatic fitting; built-in Sierpinski triangle (default),
  Barnsley fern, Heighway dragon and fractal tree; coefficient editor; load/save `.ifs`.
- **IFS animation:** morphing through two or more IFS fractals (built-ins, `.ifs` files or an `.anim` scenario),
  frames previewed while they are generated and saved as numbered PNG/BMP files.
- **L-systems:** axiom, rules, angle and iterations in the panel or from `.lsys`; turtle graphics with branches;
  built-in Koch curve (default), Heighway dragon and plant.
- **Saving images:** the current view as PNG/BMP, optionally larger than the window (up to 8x) with supersampling
  antialiasing (up to 4x4 samples per pixel).

**Controls:** mouse wheel or `+`/`-` zoom at the cursor, drag or arrow keys pan, `R`/`Home` resets the view,
right click on the Mandelbrot set opens the Julia set for that point.

## Building

```bash
git clone --recurse-submodules <url>
# or in an existing clone of the repository
git submodule update --init --recursive
```

**Linux (Ubuntu/Debian)** — install SFML dependencies first:

```bash
sudo apt install build-essential cmake libx11-dev libxrandr-dev libxcursor-dev libxi-dev \
  libudev-dev libgl1-mesa-dev libfreetype-dev libharfbuzz-dev
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/bin/fractal-explorer
```

**Windows (Visual Studio 2026)**: *File → Open → Folder* and select the repository directory (VS detects CMake automatically),
or from the command line:

```bat
cmake -S . -B build
cmake --build build --config Release
build\bin\Release\fractal-explorer.exe
```

**Tests** (headless) are built when `FE_BUILD_TESTS` is on:

```bash
cmake -S . -B build -DFE_BUILD_TESTS=ON
cmake --build build -j
ctest --test-dir build --output-on-failure   # on Windows add -C Release
```

## Project structure

| Directory      | CMake target       | Owner      | Contents |
|----------------|--------------------|------------|----------|
| `src/core`     | `fe_core`          | shared     | `Image` (+ `downsample`, `drawFitted`), `Color`, `FractalRenderer`, `LineReader`, `ParseError`, `saveImage` |
| `src/app`      | `fractal-explorer` | Jakub      | window, event loop, menu, panel, status bar, file dialogs, high-resolution save |
| `src/complex`  | `fe_complex`       | Jakub      | Mandelbrot, Julia, Newton, palettes and palette editor, zoom animation, multithreaded rendering |
|                |                    | Patryk     | Burning Ship, Multibrot |
| `src/ifs`      | `fe_ifs`           | Marcel     | IFS, chaos game, built-in IFS, transition animation |
| `src/lsystem`  | `fe_lsystem`       | Patryk     | L-systems, turtle graphics |
| `tests`        | `core_tests` …     | everyone   | headless tests (`core`, `complex`, `ifs`, `lsystem`) |
| `data`         | –                  | everyone   | sample `.ifs`, `.lsys`, `.anim`, `.pal` files |

Each module has its own `CMakeLists.txt`. New `.cpp` files go only in your own directory.

## Formatting and static analysis

The project includes `.clang-format` and `.clang-tidy` configuration files in the root directory.

Install the tools (Ubuntu/Debian):

```bash
sudo apt install clang-format clang-tidy
```

**clang-format** — automatic code formatting:

```bash
# Format a single file:
clang-format -i src/app/App.cpp

# Format all project files:
find src tests -name '*.cpp' -o -name '*.hpp' | xargs clang-format -i
```

**clang-tidy** — static analysis (only `src/`, skips `third_party/`):

```bash
# Generate the compilation database (once, or after CMake changes):
cmake -S . -B build -DCMAKE_EXPORT_COMPILE_COMMANDS=ON

# Check a single file:
clang-tidy -p build src/app/App.cpp

# Check the entire project:
find src -name '*.cpp' | xargs clang-tidy -p build
```

Headers from `third_party/` are automatically ignored via `HeaderFilterRegex` in `.clang-tidy`.

> **Note:** clang-tidy ships its own compiler front-end. If you build with GCC and see
> `file not found` errors for project headers, pass the source include path explicitly:
> ```bash
> find src -name '*.cpp' | xargs clang-tidy -p build --extra-arg=-Isrc
> ```

## API documentation (Doxygen)

Install Doxygen (`sudo apt install doxygen`), then from the repository root:

```bash
doxygen                              # or: cmake --build build --target docs
xdg-open build-docs/html/index.html  # Windows: start build-docs\html\index.html
```

Document headers with Doxygen comments: `/** ... */` above a class or function (the first sentence is the
brief description), `///` for one-liners, `///<` after a member. Useful commands: `@param`, `@return`,
`@throws`, `@code ... @endcode`, `@todo`. Every header starts with a `/** @file ... */` block.

## Rules

1. **`FractalRenderer` is the contract.** The application only knows this interface. You implement your mode by overriding its methods, starting from a stub in your directory.
2. **`render()` only computes.** It must not call ImGui or SFML — it draws exclusively to `Image`.
3. **`drawControls()` only draws widgets.** Returns `true` when parameters changed. The same applies to `onZoom`, `onDrag`, `onClick`, and `tick`: `true` means the image needs to be recalculated.
4. **File errors** are reported via `ParseError` with a line number. Files are read through `LineReader`. The application shows an error dialog and does not crash.
5. **Changes to `src/core`** require agreement from all three team members, since they affect everyone.
6. **Git:** each person works on their own branch (`jakub/...`, `marcel/...`, `patryk/...`) and opens pull requests to `main`. `main` always compiles.

## File formats

Sample files for every format are in `data/`. In all formats `#` starts a comment and blank lines are skipped;
errors are reported with the line number.

`.ifs`: one transformation per line — `a b c d e f p`, where x' = ax + by + e, y' = cx + dy + f, and p is the
relative probability (weights need not sum to 1).

`.lsys` (`heading` is optional: the initial direction in degrees, 0 = right, 90 = up):

```
axiom F
rule F=F+F-F-F+F
angle 90
iterations 4
```

`.anim` (IFS animation scenario; see `data/sierpinski_paproc.anim`):

```
800 600 200000     # frame width, height, points per frame
2                  # number of fractals (at least 2)
3                  # fractal 1: number of transforms, then the "a b c d e f p" rows
0.5 0 0 0.5 0    0   1
0.5 0 0 0.5 0.5  0   1
0.5 0 0 0.5 0.25 0.5 1
100                # frames of the transition to the next fractal
4                  # fractal 2 ...
...
```

`.pal` (palette; one stop per line, positions in [0, 1) increasing, colors 0–255):

```
# position r g b
0.0    0   7 100
0.5  255 170   0
```
