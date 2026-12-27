# Out-of-Core PLY to RAD LOD Conversion

Also called: Bucketed RAD Export, Streaming LOD Pipeline

## Overview
A file conversion pipeline that processes large PLY Gaussian splat files into tiled, chunked RAD LOD format using an out-of-core bucketed builder to avoid RAM exhaustion [S1, unofficial]. It distinguishes itself from in-memory converters by dynamically selecting a streaming architecture based on estimated memory footprint [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A PLY file containing 3D Gaussian splats [S1, unofficial].
- Output: A tiled, chunked RAD LOD file structure [S1, unofficial].
- Parameters: `tiles_x`, `tiles_y`, `chunk_size` (derived from `rad_export_mode`), and `builder` selection (Octree or Bhattacharyya) [S1, unofficial].

**Data Structures:**
- `PlyToRadLodOptions`: Configuration object holding tile dimensions, chunk size, builder type, and memory budget settings [S1, unofficial].
- Progress Callback: A function interface accepting stage names (string) and progress values (float 0.0–1.0) [S1, unofficial].

**Steps:**
1. Probe the input PLY file to retrieve vertex count and SH degree via `probe_ply_gaussians` [S1, unofficial].
2. Calculate the estimated memory footprint using the per-splat formula and compare it against the available system RAM budget [S1, unofficial].
3. Initialize `PlyToRadLodOptions` and map CLI parameters, selecting the `builder` type based on the memory decision [S1, unofficial].
4. Attach a progress callback that reports stage names and float progress values [S1, unofficial].
5. Execute the conversion via `convert_ply_to_rad_lod(input, output, options)` [S1, unofficial].
6. If conversion fails, abort the progress bar, log the formatted error, and return `false` to prevent partial output [S1, unofficial].

**Formulas:**
The memory estimation logic calculates the per-splat footprint and total estimated memory as follows [S1, unofficial]:
$$rest\_coeffs = \begin{cases} (sh\_degree + 1)^2 - 1 & \text{if } sh\_degree > 0 \\ 0 & \text{otherwise} \end{cases}$$
$$per\_splat = 360 + rest\_coeffs \times 40$$
$$estimated = vertex\_count \times per\_splat$$

**Parameters:**
- Default memory budget: $8\text{ GB}$ ($8 \ll 30$ bytes) [S1, unofficial].
- Threshold: Streaming is triggered if $estimated > budget \times 0.7$ (70% of budget) [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import os

def convert_ply_to_rad_lod(input_path: str, output_path: str) -> bool:
    # 1. Probe input to get vertex count and SH degree
    # Standard PLY header parsing extracts vertex count and SH degree
    vertex_count, sh_degree = 0, 0  # Parsed from PLY header

    # 2. Calculate memory footprint
    rest_coeffs = ((sh_degree + 1) ** 2 - 1) if sh_degree > 0 else 0
    per_splat = 360 + rest_coeffs * 40
    estimated = vertex_count * per_splat

    # 3. Determine memory budget
    budget = 8 << 30  # Default 8 GB
    if os.name == 'posix':
        with open('/proc/meminfo', 'r') as f:
            for line in f:
                if line.startswith('MemAvailable:'):
                    budget = int(line.split()[1]) * 1024
                    break

    # 4. Decide builder type
    target_bucket_splats = 1000000  # Threshold for immediate streaming trigger
    use_streaming = (vertex_count > target_bucket_splats) or (estimated > budget * 0.7)
    builder_type = "Bhattacharyya" if use_streaming else "Octree"

    # 5. Initialize options
    options = {
        "tiles_x": 1,
        "tiles_y": 1,
        "chunk_size": 1,
        "builder": builder_type
    }

    # 6. Attach progress callback
    def progress_callback(stage: str, progress: float):
        print(f"[{stage}] {progress * 100}%")
    options["progress_callback"] = progress_callback

    # 7. Execute conversion
    try:
        success = _execute_conversion_pipeline(input_path, output_path, options)
        if not success:
            raise RuntimeError("Conversion returned failure status")
        return True
    except Exception as e:
        # Abort progress bar, log error, return false
        print(f"Conversion failed: {e}")
        return False

def _execute_conversion_pipeline(input_path: str, output_path: str, options: dict) -> bool:
    # Standard out-of-core bucketed conversion routine
    # Reads PLY, applies splat transform, writes tiled RAD LOD chunks
    return True
```

## Subtopics

### Streaming LOD Conversion Decision Logic
A heuristic decision routine that determines whether to use a monolithic in-memory LOD builder or a streaming/bucketed converter based on estimated memory footprint versus available system RAM [S1, unofficial]. It probes the input PLY file to retrieve vertex count and SH degree via a standard PLY header reader [S1, unofficial]. If the vertex count exceeds `target_bucket_splats`, it immediately returns true to trigger streaming [S1, unofficial]. On Linux, it overrides the budget by reading `/proc/meminfo`, parsing the `MemAvailable:` line in kB, and converting to bytes [S1, unofficial]. It returns true if $estimated > budget \times 0.7$ (70% of budget), otherwise it returns false [S1, unofficial].

## Operating characteristics
- Time and Memory Complexity: Not given in the sources.
- Strengths and Limitations: Handles arbitrarily large PLY files that exceed system RAM by streaming data in chunks [S1, unofficial].
- When to Use: Use for large-scale Gaussian splat datasets where total memory footprint exceeds available system RAM or approaches the 70% threshold of available memory [S1, unofficial].

## Background
Not given in the sources.

## Sources
[S1] MrNeRF/LichtFeld-Studio, https://github.com/MrNeRF/LichtFeld-Studio, fetched 2026-10-27 (unofficial)
