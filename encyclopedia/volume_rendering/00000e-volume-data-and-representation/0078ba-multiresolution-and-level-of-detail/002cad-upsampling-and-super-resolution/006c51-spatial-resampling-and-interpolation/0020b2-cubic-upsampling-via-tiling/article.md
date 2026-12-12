# Cubic Upsampling via Tiling
## Overview
Cubic Upsampling via Tiling is a spatial resampling method that increases the resolution of a signal or volume by replicating data points in a structured, block-wise manner [S1, unofficial]. It solves the problem of generating a higher-resolution representation from a lower-resolution source by treating the input as a cubic volume and replicating it along all three axes [S1, unofficial]. Unlike [General Grid Resample](22209-general-grid-resample.md) which computes weighted averages, this method preserves exact input values through direct replication [S1, unofficial].

## How it works
**Inputs:**
- `input_values`: A 1D array of values representing the low-resolution signal or volume data.
- `scale_factor`: An integer $s$ representing the upsampling ratio.

**Outputs:**
- `output_values`: A 1D array of values with length $N_{new}^3$, where $N_{new} = N_{prev} \times s$ [S1, unofficial].

**Data Structures:**
- The method internally uses 3D arrays (cubes) of shape $(N_{prev}, N_{prev}, N_{prev})$ and $(N_{new}, N_{new}, N_{new})$ [S1, unofficial].

**Steps:**
1. Calculate the integer scale factor $s = N_{new} / N_{prev}$ [S1, unofficial].
2. Reshape the 1D `input_values` array into a 3D cube of shape $(N_{prev}, N_{prev}, N_{prev})$ [S1, unofficial].
3. Tile the 3D cube along dimension 2 (z-axis) by the scale factor $s$ [S1, unofficial].
4. Tile the result along dimension 1 (y-axis) by the scale factor $s$ [S1, unofficial].
5. Tile the result along dimension 0 (x-axis) by the scale factor $s$ [S1, unofficial].
6. Reshape the final tiled 3D array back into a 1D array to produce `output_values` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def cubic_upsample_via_tiling(input_values: np.ndarray, scale_factor: int) -> np.ndarray:
    """
    Upsamples a 1D array by reshaping it into a cube, tiling it, and flattening it.
    
    Args:
        input_values: 1D numpy array of shape (N_prev^3,) representing a cubic volume.
        scale_factor: Integer scaling factor s.
        
    Returns:
        1D numpy array of shape (N_new^3,) where N_new = N_prev * scale_factor.
    """
    s = scale_factor
    
    # Step 2: Reshape input into a 3D cube
    n_prev = int(len(input_values) ** (1/3))
    cube = input_values.reshape((n_prev, n_prev, n_prev))
    
    # Step 3: Tile along Z-axis (dimension 2)
    tiled = np.tile(cube, (1, 1, s))
    
    # Step 4: Tile along Y-axis (dimension 1)
    tiled = np.tile(tiled, (1, s, 1))
    
    # Step 5: Tile along X-axis (dimension 0)
    tiled = np.tile(tiled, (s, 1, 1))
    
    # Step 6: Reshape back to 1D
    output_values = tiled.flatten()
    
    return output_values
```

**Parameters:**
- `scale_factor`: Integer [S1, unofficial]. Typical values are not given in the sources.

**Edge Cases and Pitfalls:**
- **Non-Cube Input:** The method requires the input 1D array length to be a perfect cube ($N_{prev}^3$) for the initial reshape to succeed [S1, unofficial].

## Subtopics

### Ambient Occlusion UpSampler
A kernel that upsamples ambient occlusion data from a lower resolution (AoResolution) to a higher resolution (Resolution), extracting BentNormal and SpecularOcclusion components [S2, unofficial]. It differs from standard tiling by using UV coordinate mapping and texture sampling rather than array replication [S2, unofficial]. It is chosen when AO data needs to be upscaled while preserving directional information [S2, unofficial]. Steps: calculate UV coordinates as `float2((id.x + 0.5) / Resolution.x, (id.y + 0.5) / Resolution.y)`, compute UV step size as `float2(1.0 / AoResolution.x, 1.0 / AoResolution.y) * direction`, sample the lower-resolution AO texture, and write BentNormal and SpecularOcclusion to the high-resolution target [S2, unofficial].

### Uniform Upsampling Algorithm
A method designed to ensure uniform distribution of upsampled points along a ray, addressing perception degeneration caused by uneven sampling [S3]. It differs from tiling by re-ordering points within intervals to maintain uniform spacing [S3]. It is chosen when uniform sampling density is critical for accurate radiance field perception [S3]. Steps: group newly generated upsampled points $\{q'_{n,j}\}$ that fall within the same interval $[q_n, q_{n+1}]$ of the original sampled points, then re-order the $m$ points within that interval such that the distance between consecutive points is $\delta_n / (m+1)$, where $\delta_n$ is the interval length and $m$ is the point count [S3].

### Multi-Scale Approach
A reconstruction strategy that increases grid resolution while keeping the spatial size of the domain constant, using tri-linear interpolation for up-sampling to refine the result [S4]. It differs from tiling by using interpolation and a multi-step scaling process rather than single-step replication [S4]. It is chosen for fluid reconstruction tasks where gradual refinement improves accuracy [S4]. Steps: increase grid resolution while spatial domain size stays the same, applying tri-linear interpolation [S4]. Parameters: scaling factor per step is 1.2, reference resolution is 600 [S4]. Runtime contribution: global transport via Equation (5) takes 4% of the total runtime [S4].

## Operating characteristics
Not given in the sources. [S1, unofficial]

## Background
The method originates from the DIST-Renderer project, an unofficial implementation of a differentiable renderer [S1, unofficial]. It is used in the context of synthesizing 3D data for training neural networks, where upsampling of low-resolution volumes is required [S1, unofficial].

## Sources
[S1] B1ueber2y/DIST-Renderer, https://github.com/B1ueber2y/DIST-Renderer, fetched 2026-10-26 (unofficial)
[S2] SphereTracing, https://github.com/nicoell/SphereTracing, fetched 2026-10-26 (unofficial)
[S3] VRP-UDF: Toward Unbiased Learning of Unsigned Distance Functions From Multi-View Images With Volume Rendering Priors., https://doi.org/10.1109/tpami.2026.3653901, fetched 2026-10-27
[S4] Global Transport for Fluid Reconstruction with Learned Self-Supervision, https://doi.org/10.1109/cvpr46437.2021.00168, fetched 2026-10-30
