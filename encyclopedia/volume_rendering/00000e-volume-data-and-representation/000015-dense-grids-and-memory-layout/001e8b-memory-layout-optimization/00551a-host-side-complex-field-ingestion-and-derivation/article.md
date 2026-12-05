# Host-side Complex Field Ingestion and Derivation

Also called: ADR-0008/0010 ingestion contract, Complex Field Packing, Complex to Interleaved Float Packing, Host-side volume data model & complex field derivation, Pack1DComplexArray, deriveField

## Overview
This method defines the host-side ingestion contract for complex-valued volume data, packing a complex field into a flat interleaved array of floats and computing magnitude statistics [S2, unofficial]. It solves the problem of preparing complex scalar fields for GPU rendering by separating the host-side data transformation from the GPU-side derivation of magnitude and phase, which are computed in-shader at render time rather than stored on the host [S2, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A contiguous array of complex numbers of template precision $T$ (e.g., `std::complex<double>`), with size $N = \text{dims.count()}$ [S2, unofficial].
- Input: `GridDims` structure defining the volume dimensions [S2, unofficial].
- Output: A flat interleaved array of floats `out` of size $2N$, where each complex number is split into real and imaginary components [S2, unofficial].
- Output: `MagnitudeRange` struct containing `minPositive` and `max` magnitude values [S2, unofficial].

**Data Structures:**
- `GridDims`:
  - Fields: `std::uint32_t nx, ny, nz` [S2, unofficial].
  - Indexing: 0-based, x-fastest. Index calculation: $idx = x + nx \times (y + ny \times z)$ [S2, unofficial].
  - Helper: `dims.count()` returns $nx \times ny \times nz$ [S2, unofficial].
- `MagnitudeRange`:
  - Fields: `float minPositive`, `float max` [S2, unofficial].
  - `minPositive`: The least strictly positive magnitude $|z|$ found in the input. If the field is all-zero, this is $0$ [S2, unofficial].
  - `max`: The greatest magnitude $|z|$ found in the input. If the field is all-zero, this is $0$ [S2, unofficial].

**Algorithm Steps:**
1. Validate that the input complex array size equals `dims.count()` and the output float array size equals $2 \times$ `dims.count()` [S2, unofficial].
2. Initialize `maxMag` to $0$ and `minPos` to $0$. Initialize a boolean flag `anyPositive` to `false` [S2, unofficial].
3. Loop over each element $i$ from $0$ to $N-1$:
   a. Let $z = \text{in}[i]$ be the complex number at index $i$ [S2, unofficial].
   b. Store the real part of $z$ in `out[2*i]` as a float [S2, unofficial].
   c. Store the imaginary part of $z$ in `out[2*i+1]` as a float [S2, unofficial].
   d. Compute the magnitude $mag = |z|$ using precision $T$ [S2, unofficial].
   e. Update `maxMag`: if $mag > \text{maxMag}$, set $\text{maxMag} = mag$ [S2, unofficial].
   f. Update `minPos`: if $mag > 0$ and (`anyPositive` is false or $mag < \text{minPos}$), set $\text{minPos} = mag$ and `anyPositive` to `true` [S2, unofficial].
4. Return `MagnitudeRange` with `minPositive` cast to float (or $0$ if `anyPositive` is false) and `max` cast to float [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
from typing import NamedTuple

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

def derive_field(in_complex, dims, out_float):
    n = dims.count()
    if len(in_complex) != n:
        raise ValueError("deriveField: input size != count")
    if len(out_float) != 2 * n:
        raise ValueError("deriveField: output size != 2*count")

    max_mag = 0.0
    min_pos = 0.0
    any_positive = False

    for i in range(n):
        z = in_complex[i]
        out_float[2 * i] = float(z.real())
        out_float[2 * i + 1] = float(z.imag())
        mag = abs(z)
        if mag > max_mag:
            max_mag = mag
        if mag > 0 and (not any_positive or mag < min_pos):
            min_pos = mag
            any_positive = True

    min_pos_out = float(min_pos) if any_positive else 0.0
    max_mag_out = float(max_mag)
    return MagnitudeRange(minPositive=min_pos_out, max=max_mag_out)
```

**Parameters:**
- $T$: Template parameter for input precision (e.g., `double`). The magnitude range is computed in precision $T$ before narrowing to float to preserve input-precision accuracy [S2, unofficial].
- `arrSize1D`: Unified dimension size of the cubic volume, used for bounds checking in GPU kernels [S1, unofficial].

**Edge Cases and Pitfalls:**
- Input size must equal `dims.count()` and output size must equal $2 \times$ `dims.count()`. This is enforced via runtime assertions [S2, unofficial].
- If the field is all-zero, `minPositive` is $0$ [S2, unofficial].
- Precision loss can occur if $T$ is significantly larger than float, but the algorithm computes statistics in $T$ before casting to mitigate this [S2, unofficial].
- Some documentation comments may incorrectly state that real values are at odd indices and imaginary at even indices, but the implementation places real at even indices $(2 \times \text{index})$ and imaginary at odd indices $(2 \times \text{index}) + 1$ for OpenGL compatibility [S1, unofficial].

## Operating characteristics
- Time Complexity: $O(N)$, where $N$ is the number of voxels. Each voxel is processed once to compute magnitude and pack data. [G]
- Memory Complexity: $O(N)$ for the output interleaved array. The input array is read-only. [G]
- Measured Performance: Not given in the sources. [G]
- Scaling: Linear scaling with the number of voxels. [G]
- Strengths: Preserves input precision for statistics; separates host-side data preparation from GPU-side derivation; simple and deterministic. [G]
- Limitations: Requires host-side memory for the full interleaved array; magnitude and phase are not pre-computed, requiring GPU computation at render time. [G]
- When to use it: When rendering complex-valued volume data and the rendering pipeline supports in-shader derivation of magnitude and phase. [G]
- When not to use it: When memory bandwidth is extremely constrained and pre-computing magnitude on the host is preferred, or when the data is not complex-valued. [G]

## Background
This method originates from the `imaginaryVolumes` project, specifically associated with ADR-0008/0010 ingestion contracts [S2, unofficial]. It is part of the host-side data preparation pipeline for complex volume rendering, ensuring that complex fields are correctly formatted and statistically characterized before being uploaded to the GPU. [G]

## Sources
[S1] marwan-abdellah/cuFVR, https://github.com/marwan-abdellah/cuFVR, fetched 2026-10-26 (unofficial)
[S2] steubengineer/imaginaryVolumes, https://github.com/steubengineer/imaginaryVolumes, fetched 2026-10-26 (unofficial)
