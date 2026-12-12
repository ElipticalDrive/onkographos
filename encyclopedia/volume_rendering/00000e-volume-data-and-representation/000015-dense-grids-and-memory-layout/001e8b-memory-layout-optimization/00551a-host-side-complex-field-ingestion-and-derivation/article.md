# Host-side Complex Field Ingestion and Derivation

Also called: ADR-0008/0010 ingestion contract, Complex Field Packing, Complex to Interleaved Float Packing, Host-side volume data model & complex field derivation, Pack1DComplexArray, deriveField

## Overview
This method defines the host-side ingestion contract for converting a 3D array of complex numbers into a 1D float array with interleaved real and imaginary components, formatted for OpenGL 3D texture compatibility [S1, unofficial]. It computes magnitude statistics on the host while deferring the actual magnitude and phase computation to the GPU shader stage at render time [S2, unofficial]. It differs from sibling methods like [Voxel Buffer Memory Layout and Loop Optimization](1598-voxel-buffer-memory-layout-and-loop-optimization.md) by focusing specifically on the complex-to-real conversion and statistical derivation rather than general loop unrolling or cache blocking, and from [Volume Interleaving](2174-volume-interleaving.md) by enforcing a strict real-imaginary interleaving pattern for OpenGL compatibility rather than arbitrary component packing [S1, S2, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A contiguous array of complex numbers of type `T` (e.g., `double`), size $N = n_x \times n_y \times n_z$ [S2, unofficial].
- Input: `GridDims` struct containing dimensions $n_x, n_y, n_z$ (32-bit unsigned integers) [S2, unofficial].
- Output: A 1D float array of size $2N$, where elements at even indices $2i$ store the real part and odd indices $2i+1$ store the imaginary part of the $i$-th complex input [S1, S2, unofficial].
- Output: A `MagnitudeRange` struct containing `minPositive` (least strictly positive magnitude, 0 if all zero) and `max` (greatest magnitude, 0 if all zero) [S2, unofficial].

**Data Structures:**
- `GridDims`:
  - `std::uint32_t nx`: X dimension.
  - `std::uint32_t ny`: Y dimension.
  - `std::uint32_t nz`: Z dimension.
  - Indexing: 0-based, x-fastest. Linear index $idx = x + n_x(y + n_z z)$ [S2, unofficial].
- `MagnitudeRange`:
  - `float minPositive`: Minimum strictly positive magnitude.
  - `float max`: Maximum magnitude.
- `array1D`: `float*` pointer to the output buffer [S1, unofficial].

**Steps:**
1. Validate input and output sizes:
   - Input size must equal $n_x \times n_y \times n_z$ [S2, unofficial].
   - Output size must equal $2 \times (n_x \times n_y \times n_z)$ [S2, unofficial].
2. Initialize statistics:
   - `maxMag` = 0 (type `T`) [S2, unofficial].
   - `minPos` = 0 (type `T`) [S2, unofficial].
   - `anyPositive` = false (boolean) [S2, unofficial].
3. Iterate $i$ from 0 to $N-1$:
   - Let $z = \text{in}[i]$ [S2, unofficial].
   - Compute magnitude $m = |z|$ in precision `T` [S2, unofficial].
   - Update `maxMag`: if $m > \text{maxMag}$, set `maxMag` = $m$ [S2, unofficial].
   - Update `minPos`: if $m > 0$ and (`anyPositive` is false or $m < \text{minPos}$), set `minPos` = $m$ and `anyPositive` = true [S2, unofficial].
   - Write real part: $\text{out}[2i] = \text{static\_cast<float>}(z.\text{real}())$ [S2, unofficial].
   - Write imaginary part: $\text{out}[2i+1] = \text{static\_cast<float>}(z.\text{imag}())$ [S2, unofficial].
4. Return `MagnitudeRange`:
   - `minPositive` = `static_cast<float>(anyPositive ? minPos : T(0))` [S2, unofficial].
   - `max` = `static_cast<float>(maxMag)` [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
from typing import NamedTuple, Tuple

class GridDims:
    def __init__(self, nx: int, ny: int, nz: int):
        self.nx = nx
        self.ny = ny
        self.nz = nz
    def count(self) -> int:
        return self.nx * self.ny * self.nz

class MagnitudeRange(NamedTuple):
    minPositive: float
    max: float

def derive_field(in_complex: list, dims: GridDims) -> Tuple[MagnitudeRange, list]:
    n = dims.count()
    if len(in_complex) != n:
        raise ValueError("deriveField: input size != count")
    out_floats = [0.0] * (2 * n)
    max_mag = 0.0
    min_pos = 0.0
    any_positive = False
    for i in range(n):
        z = in_complex[i]
        mag = abs(z)
        if mag > max_mag:
            max_mag = mag
        if mag > 0.0:
            if not any_positive or mag < min_pos:
                min_pos = mag
                any_positive = True
        out_floats[2 * i] = float(z.real())
        out_floats[2 * i + 1] = float(z.imag())
    min_positive_val = min_pos if any_positive else 0.0
    return MagnitudeRange(minPositive=min_positive_val, max=float(max_mag)), out_floats
```

**Parameters:**
- `arrSize1D` (int): Unified dimension size of the cubic volume (used in CUDA kernel bounds check `index < arrSize1D^3`) [S1, unofficial].
- `T`: Template parameter for input precision (e.g., `double`). Magnitude range is computed in `T` before narrowing to `float` to preserve input-precision accuracy [S2, unofficial].

**Edge Cases and Pitfalls:**
- **Indexing Error:** A comment in source [S1, unofficial] incorrectly states "real value at odd indicies and imaginary values at even indicies". The code places real at even ($2i$) and imaginary at odd ($2i+1$) [S1, unofficial]. Implementers must follow the code layout for OpenGL compatibility [S1, unofficial].
- **All-Zero Field:** If the field is all zero, `minPositive` must be 0 [S2, unofficial].
- **Size Mismatch:** Input size must exactly equal `dims.count()` and output size must equal `2 * dims.count()`, enforced via runtime assertions [S2, unofficial].

## Subtopics

### Host-side Complex Array Preparation for CUDA FFT
Prepares host-side memory buffers and populates them with volume data for subsequent CUDA FFT execution [S1, unofficial]. It calculates host complex array size as `sizeof(cufftComplex) * sDataSize^3` and real array size as `sizeof(float) * sDataSize^3` [S1, unofficial]. It allocates `sHostComplexArray` on the host using `malloc` [S1, unofficial]. It copies extracted volume data into the real component (x) of the host complex array and explicitly zeros the imaginary component (y) [S1, unofficial]. The fixed volume dimension `sDataSize` is set to 256, defining the cubic processing grid for CUDA [S1, unofficial]. The layout is a 1D array of `cufftComplex` structs with contiguous interleaved floats [S1, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
- Time: $O(N)$, where $N$ is the total number of voxels ($n_x n_y n_z$), as each voxel is visited once for conversion and statistics [S2, unofficial].
- Memory: $O(N)$ for the output interleaved float array ($2N$ floats) and $O(1)$ auxiliary space for statistics [S2, unofficial].

**Measured Performance:**
- Not given in the sources.

**Scaling:**
- Scales linearly with volume size [S2, unofficial].

**Strengths and Limitations:**
- **Strengths:** Derives necessary magnitude statistics in a single pass, avoiding a second pass or GPU round-trip for min/max calculation [S2, unofficial]. Ensures OpenGL 3D texture compatibility through strict interleaving [S1, unofficial].
- **Limitations:** Host-side computation may become a bottleneck for very large volumes if not parallelized (e.g., via CUDA kernels as hinted by [S1, unofficial]'s thread index calculation, though the primary method is described as host-side) [S1, S2, unofficial]. Precision loss occurs when narrowing from `T` to `float` for storage, though statistics are computed in `T` [S2, unofficial].

**When to Use:**
- Use when rendering complex-valued volumes where magnitude/phase are derived in-shader and OpenGL textures are the target [S1, S2, unofficial].
- Do not use if the volume is purely real-valued or if magnitude statistics are not needed for normalization [S2, unofficial].

## Background
Originating from Marwan Abdellah's Master's Thesis "High Performance Fourier Volume Rendering on Graphics Processing Units" (2011) [S1, unofficial] and the steubengineer/imaginaryVolumes project [S2, unofficial], this method addresses the need to ingest complex-valued scientific data into GPU-accelerated rendering pipelines. The CUDA FFT preparation variant ([S1, unofficial]) supports Fourier-based rendering workflows, while the general ingestion contract ([S2, unofficial]) supports modern Vulkan/OpenGL hybrid pipelines that defer complex arithmetic to the shader stage.

## Sources
[S1] marwan-abdellah/cuFVR, https://github.com/marwan-abdellah/cuFVR, fetched 2026-10-26 (unofficial)
[S2] steubengineer/imaginaryVolumes, https://github.com/steubengineer/imaginaryVolumes, fetched 2026-10-26 (unofficial)
