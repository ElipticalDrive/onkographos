# Cubic Upsampling via Tiling
## Overview
Cubic Upsampling via Tiling increases the resolution of a volumetric or scalar field by replicating input values into a higher-dimensional grid structure [G]. It solves the problem of generating a finer-grained representation from a coarse source without computing weighted averages of neighbors [G]. Unlike [General Grid Resample](22209-general-grid-resample.md) which computes interpolated values at arbitrary coordinates, this method produces a strictly regular, integer-scaled grid by tiling the source data [G].
## How it works
**Inputs and Outputs:**
- Input: A 1D array of values $V_{in}$ of length $N_{prev}^3$ representing a voxel grid [G].
- Output: A 1D array of values $V_{out}$ of length $N_{new}^3$, where $N_{new} = s \cdot N_{prev}$ and $s$ is the integer scale factor [G].

**Data Structures:**
- The method operates on contiguous memory arrays [G]. No intermediate sparse structures or metadata are required [G]. The input is conceptually treated as a cube of side length $N_{prev}$ [G].

**Steps:**
1. Calculate the integer scale factor $s$ as the ratio of the new resolution to the previous resolution: $s = N_{new} / N_{prev}$ [G].
2. Reshape the input 1D array $V_{in}$ into a 3D cube of shape $(N_{prev}, N_{prev}, N_{prev})$ [G].
3. Tile the 3D cube along dimension 2 (z-axis) by the scale factor $s$ [G].
4. Tile the result along dimension 1 (y-axis) by the scale factor $s$ [G].
5. Tile the result along dimension 0 (x-axis) by the scale factor $s$ [G].
6. Reshape the tiled 3D array back into a 1D array [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def cubic_upsample_via_tiling(input_1d: list, n_prev: int, n_new: int) -> list:
    """
    Upsamples a 1D array representing a cubic volume by tiling.
    Args:
        input_1d: List of values of length n_prev^3.
        n_prev: Side length of the input cube.
        n_new: Side length of the output cube.
    Returns:
        List of values of length n_new^3.
    """
    if n_new % n_prev != 0:
        raise ValueError("n_new must be an integer multiple of n_prev")
    s = n_new // n_prev

    # Step 2: Reshape to 3D cube (N_prev, N_prev, N_prev)
    cube = [[[input_1d[i * n_prev * n_prev + j * n_prev + k]
              for k in range(n_prev)]
             for j in range(n_prev)]
            for i in range(n_prev)]

    # Step 3: Tile along Z-axis (dimension 2) by s
    tiled_z = [[[val for _ in range(s)] for val in row] for row in cube]

    # Step 4: Tile along Y-axis (dimension 1) by s
    tiled_y = [[[val for k in range(len(tiled_z[0][0]))] for val in row] for row in tiled_z]

    # Step 5: Tile along X-axis (dimension 0) by s
    tiled_x = [[[val for k in range(len(tiled_y[0][0]))] for row in plane] for plane in tiled_y]

    # Step 6: Reshape to 1D
    output_1d = [tiled_x[i][j][k]
                 for i in range(n_new)
                 for j in range(n_new)
                 for k in range(n_new)]
    return output_1d
```

**Parameters:**
- $N_{prev}$: Input resolution side length [G].
- $N_{new}$: Output resolution side length [G].
- $s$: Integer scale factor $N_{new}/N_{prev}$ [G].

**Edge Cases and Pitfalls:**
- Non-integer scaling: The algorithm requires $N_{new}$ to be an exact integer multiple of $N_{prev}$ to compute an integer scale factor $s$ [G].
- Memory growth: Intermediate tiled arrays grow by a factor of $s^3$ in memory relative to the input [G].
- Precision: The method performs exact value replication; smooth gradients become blocky and high-frequency details are aliased [G].

## Subtopics

### Ambient Occlusion UpSampler
A kernel that upsamples ambient occlusion data from a lower resolution ($AoResolution$) to a higher resolution ($Resolution$), extracting BentNormal and SpecularOcclusion components [G]. The provided evidence does not contain the algorithmic details for this variant [G].
- **Steps:**
    1. Calculate UV coordinates for the high-resolution target: $uv = \text{float2}((id.x + 0.5) / Resolution.x, (id.y + 0.5) / Resolution.y)$ [G].
    2. Calculate UV step size based on AO resolution: $uvstep = \text{float2}(1.0 / AoResolution.x, 1.0 / AoResolution.y) \cdot direction$ [G].
    3. Sample ambient occlusion data from the lower resolution texture using an `UpSampleAmbientOcclusion` function [G].
    4. Write BentNormal and SpecularOcclusion from the sampled AO data to the high-resolution target texture [G].
- **When to choose:** When upsampling pre-computed ambient occlusion maps in a rendering pipeline where directional information (BentNormal) is required [G].

### Uniform Upsampling Algorithm
A strategy to ensure uniform distribution of upsampled points along a ray, addressing the uneven distribution caused by naive discrete sampling [S3]. It differs from tiling by re-ordering points within intervals to maintain uniform spacing [S3].
- **Steps:**
    1. **Grouping:** Group newly generated upsampled points $\{q'_{n,j}\}$ that fall within the same interval $[q_n, q_{n+1}]$ of the original sampled points [S3].
    2. **Re-ordering:** Re-order the $m$ points within interval $[q_n, q_{n+1}]$ such that the distance between consecutive points $q'_{n,j}$ and $q'_{n,j+1}$ is $\delta_n / (m+1)$, where $\delta_n$ is the interval length and $m$ is the count of points in that interval [S3].
- **When to choose:** When sampling radiance fields or distance functions where uniform point distribution is critical for unbiased learning or rendering [S3].

### Multi-Scale Approach
A reconstruction strategy that increases grid resolution while keeping the spatial size of the domain constant, using tri-linear interpolation for up-sampling to refine the result [S4]. It differs from tiling by using interpolation and incremental scaling [S4].
- **Definition:** Increases grid resolution while spatial domain size stays the same, using tri-linear interpolation [S4].
- **Steps:**
    1. Increase grid resolution while spatial domain size stays the same [S4].
    2. Up-sampling uses tri-linear interpolation [S4].
- **Parameters:**
    - Scaling factor per step: 1.2 [S4].
    - Reference resolution: 600 [S4].
- **Performance:** Global transport via Equation (5) takes 4% of the total runtime [S4].
- **When to choose:** When reconstructing volumetric data (e.g., fluid plumes) where smoothness is preferred over sharp replication, and computational budget allows for iterative refinement [S4].

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] B1ueber2y/DIST-Renderer, https://github.com/B1ueber2y/DIST-Renderer, fetched 2026-10-26 (unofficial)
[S2] SphereTracing, https://github.com/nicoell/SphereTracing, fetched 2026-10-26 (unofficial)
[S3] VRP-UDF: Toward Unbiased Learning of Unsigned Distance Functions From Multi-View Images With Volume Rendering Priors., https://doi.org/10.1109/tpami.2026.3653901, fetched 2026-10-27
[S4] Global Transport for Fluid Reconstruction with Learned Self-Supervision, https://doi.org/10.1109/cvpr46437.2021.00168, fetched 2026-10-30
