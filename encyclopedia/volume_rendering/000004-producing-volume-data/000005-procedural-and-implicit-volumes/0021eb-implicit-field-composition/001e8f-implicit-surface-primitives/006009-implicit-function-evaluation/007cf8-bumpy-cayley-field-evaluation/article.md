# Bumpy Cayley Field Evaluation

Also called: Bumpy Cayley Iso-surface Field Generation

## Overview
Bumpy Cayley Field Evaluation is a CUDA kernel that generates a volumetric scalar field representing the implicit surface defined by the Bumpy Cayley function, serving as input for iso-surface extraction [S1, unofficial]. It implements a fixed polynomial equation with direct output formatting (clamping or half-precision conversion) tailored for immediate consumption by downstream rendering pipelines [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** Integer grid dimensions `volume_size_x`, `volume_size_y`, `volume_size_z` (default 128×128×128, minimum 4) [S1, unofficial].
- **Input:** Template parameters `clamp` (bool, default true) and `half_float` (bool, default false) [S1, unofficial].
- **Input:** `iso` threshold for downstream extraction (default 0.5) [S1, unofficial].
- **Output:** A linear array indexed by `index = ix + iy*field_row_pitch + iz*field_slice_pitch`, where `field_row_pitch = field_x` and `field_slice_pitch = field_x*field_y` [S1, unofficial]. The array type matches the kernel's template parameter (e.g., `unsigned char` or `float`) [S1, unofficial].

**Data Structures:**
The output is a 1D linearized representation of a 3D grid. The pitch values determine the memory layout, ensuring contiguous storage for the Z-slice and Y-row [S1, unofficial].

**Steps:**
1. **Thread Indexing:** Each thread computes its global integer coordinates `ix`, `iy`, `iz` based on block and thread indices [S1, unofficial].
2. **Boundary Check:** If `ix >= field_x` or `iy >= field_y` or `iz >= field_z`, the thread terminates [S1, unofficial].
3. **Normalization:** Compute normalized coordinates `x`, `y`, `z` in the range `[-1, 1]`:
   $$ x = 2 \cdot \frac{ix}{field\_x} - 1 $$
   $$ y = 2 \cdot \frac{iy}{field\_y} - 1 $$
   $$ z = 2 \cdot \frac{iz}{field\_z} - 1 $$
   [S1, unofficial]
4. **Field Evaluation:** Compute the scalar value `f` using the Bumpy Cayley equation:
   $$ f = 16xyz + 4x^2 + 4y^2 + 4z^2 - 1 $$
   [S1, unofficial]
   The source code contains commented-out additions of high-frequency sinusoidal terms (e.g., `0.2f*sinf(33.f*x)*cosf(39.1f*y)*sinf(37.3f*z)`) which are not part of the base algorithm unless explicitly uncommented [S1, unofficial].
5. **Clamping (Optional):** If `clamp` is true, scale `f` by 255 and clamp to `[0, 255]`:
   $$ f = 255 \cdot f $$
   $$ f = \max(0, \min(255, f)) $$
   [S1, unofficial]
6. **Type Conversion and Storage:**
   - If `half_float` is true, convert `f` to half-precision float (`__float2half_rn`) and store at the computed linear index [S1, unofficial].
   - Otherwise, store `f` as a standard float at the computed linear index [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def bumpy_cayley_kernel(output, field_x, field_y, field_z, field_row_pitch, field_slice_pitch, clamp, half_float, blocks_y, blockDim_x, blockDim_y, threadIdx_x, threadIdx_y, blockIdx_x, blockIdx_y):
    ix = blockIdx_x * blockDim_x + threadIdx_x
    iy = (blockIdx_y % blocks_y) * blockDim_y + threadIdx_y
    iz = blockIdx_y // blocks_y

    if ix < field_x and iy < field_y and iz < field_z:
        # Step 3: Normalization
        x = 2.0 * (ix / field_x) - 1.0
        y = 2.0 * (iy / field_y) - 1.0
        z = 2.0 * (iz / field_z) - 1.0

        # Step 4: Field Evaluation
        f = 16.0 * x * y * z + 4.0 * x * x + 4.0 * y * y + 4.0 * z * z - 1.0

        # Step 5: Clamping
        if clamp:
            f = 255.0 * f
            if f > 255.0:
                f = 255.0
            if f < 0.0:
                f = 0.0

        # Step 6: Storage
        index = ix + iy * field_row_pitch + iz * field_slice_pitch

        if half_float:
            output[index] = float_to_half(f)
        else:
            output[index] = f

def float_to_half(f):
    # Standard IEEE 754 half-precision conversion [G]
    import struct
    return struct.unpack('e', struct.pack('f', f))[0]
```
*Note: The source uses `__float2half_rn` which is a CUDA intrinsic. The pseudocode abstracts this as `float_to_half` [S1, unofficial].*

**Parameters:**
- `volume_size_x`, `volume_size_y`, `volume_size_z`: Dimensions of the volumetric grid. Default: 128×128×128. Minimum: 4 [S1, unofficial].
- `iso`: The threshold value for iso-surface extraction. Default: 0.5 [S1, unofficial].
- `blocks_y`: Number of blocks in the Y dimension, calculated as `(volume_size_y + 31) / 32` [S1, unofficial].
- `blockDim_x`, `blockDim_y`: Thread block dimensions, typically 32×32 [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Clamping:** If `clamp` is true, values outside `[0, 255]` are truncated [S1, unofficial].
- **Grid Dimensions:** The minimum dimension is 4 [S1, unofficial].
- **Storage Type:** The output array type is determined by the kernel's template parameter, not the `clamp` flag [S1, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
- **Time:** $O(N)$, where $N = \text{volume\_size\_x} \times \text{volume\_size\_y} \times \text{volume\_size\_z}$. Each voxel is processed by a single thread [S1, unofficial].
- **Memory:** $O(N)$ for the output field data. Grid dimensions and pitches are passed as kernel arguments [S1, unofficial].

**Measured Performance:**
Not given in the sources.

**Strengths and Limitations:**
- **Strengths:** Efficient parallel generation of a specific implicit surface. Direct output formatting reduces post-processing overhead [S1, unofficial].
- **Limitations:** Fixed to the Bumpy Cayley function [S1, unofficial].

**When to Use:**
- Use when specifically generating the Bumpy Cayley implicit surface for iso-surface extraction in a CUDA-based pipeline [S1, unofficial].

**When Not to Use:**
- Use a general implicit field evaluator if the surface function needs to be changed [S1, unofficial].

## Background
The Bumpy Cayley Field Evaluation method originates from the HP-MC (Hybrid Parallel Marching Cubes) project, specifically the `texture_cuda` application [S1, unofficial]. It is designed to generate volumetric data for visualization and iso-surface extraction using CUDA [S1, unofficial]. The method is part of a larger framework that supports multiple rendering modes (OpenGL, CUDA non-indexed, CUDA indexed) [S1, unofficial].

## Sources
[S1] https://github.com/sintefmath/hpmc/blob/v2.0-development/apps/texture_cuda/texture_cuda.cu, fetched 2026-11-08 (unofficial)
