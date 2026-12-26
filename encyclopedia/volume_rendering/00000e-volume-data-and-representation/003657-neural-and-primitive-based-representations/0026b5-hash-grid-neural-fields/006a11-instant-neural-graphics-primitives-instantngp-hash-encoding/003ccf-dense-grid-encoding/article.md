# Dense Grid Encoding

Also called: Dense Grid Parametric Encoding, Parametric Grid Encoding

## Overview
Dense Grid Encoding is a parametric input encoding method that maps input coordinates to feature vectors by storing trainable parameters in a regular, dense grid structure and interpolating them based on the input vector [S1, unofficial][S2]. It solves the problem of efficient gradient propagation in neural radiance fields by ensuring that each back-propagated sample updates only a small, constant number of parameters, thereby allowing for larger feature dimensions and faster convergence compared to fixed input encodings [S1, unofficial][S2]. This arrangement trades a larger memory footprint for a smaller computational cost during training, as only a few grid points are updated per sample compared to updating every weight in a fully connected MLP [S1, unofficial][S2].

## How it works
**Inputs and Outputs:**
- Input: A coordinate vector $x \in \mathbb{R}^d$ (typically $d=3$ for spatial coordinates) [S1, unofficial][S2].
- Output: A feature vector $f \in \mathbb{R}^k$ (where $k$ is the feature dimension) [S1, unofficial][S2].

**Data Structures:**
- **Grid:** A dense, regular $d$-dimensional array of shape $N_1 \times N_2 \times \dots \times N_d$ [S1, unofficial][S2].
- **Feature Vectors:** Each cell in the grid stores a trainable vector of size $k$ [S1, unofficial][S2].
- **Memory Layout:** The grid is typically stored as a contiguous 1D array or tensor [G]. For a 3D grid of resolution $N \times N \times N$ with feature dimension $k$, the total number of parameters is $N^3 \times k$ [S2].

**Steps:**
1. **Grid Initialization:** Initialize the grid with trainable parameters (e.g., random values or zeros) [G].
2. **Coordinate Normalization:** Normalize the input coordinate $x$ to the range $[0, 1]$ if the grid is defined on a unit cube [G].
3. **Grid Index Calculation:** Determine the integer grid indices for the input coordinate $x = (x, y, z)$:
   $$ i = \lfloor x \cdot (N-1) \rfloor, \quad j = \lfloor y \cdot (N-1) \rfloor, \quad l = \lfloor z \cdot (N-1) \rfloor $$
   where $N$ is the grid resolution in each dimension [G].
4. **Fractional Offset Calculation:** Compute the fractional offsets of the normalized coordinates:
   $$ \alpha_x = x \cdot (N-1) - i, \quad \alpha_y = y \cdot (N-1) - j, \quad \alpha_z = z \cdot (N-1) - l $$
   where $\alpha_x, \alpha_y, \alpha_z \in [0, 1]$ represent the relative position within the voxel [G].
5. **Feature Lookup:** Retrieve the 8 neighboring feature vectors from the grid at the 8 corners of the voxel containing $x$ [G].
6. **Trilinear Interpolation:** Interpolate the 8 feature vectors using the fractional offsets to produce the output feature vector $f$ [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def dense_grid_encode(x, grid, N, k):
    """
    Encode input coordinate x using a dense grid.
    
    Args:
        x: Input coordinate vector of shape (3,)
        grid: Trainable feature grid of shape (N, N, N, k)
        N: Grid resolution (assumed cubic)
        k: Feature dimension
        
    Returns:
        f: Encoded feature vector of shape (k,)
    """
    # Calculate integer indices
    ix = np.floor(x[0] * (N - 1)).astype(int)
    iy = np.floor(x[1] * (N - 1)).astype(int)
    iz = np.floor(x[2] * (N - 1)).astype(int)
    
    # Clamp indices to valid range [0, N-1] to handle boundary conditions [G]
    ix = np.clip(ix, 0, N - 1)
    iy = np.clip(iy, 0, N - 1)
    iz = np.clip(iz, 0, N - 1)
    
    # Calculate fractional offsets
    fx = x[0] * (N - 1) - ix
    fy = x[1] * (N - 1) - iy
    fz = x[2] * (N - 1) - iz
    
    # Get the 8 neighboring feature vectors
    corners = [
        (ix, iy, iz),
        (ix + 1, iy, iz),
        (ix, iy + 1, iz),
        (ix + 1, iy + 1, iz),
        (ix, iy, iz + 1),
        (ix + 1, iy, iz + 1),
        (ix, iy + 1, iz + 1),
        (ix + 1, iy + 1, iz + 1)
    ]
    
    # Retrieve features for all 8 corners
    features = np.array([grid[i, j, l] for i, j, l in corners])
    
    # Trilinear interpolation weights [G]
    w000 = (1 - fx) * (1 - fy) * (1 - fz)
    w100 = fx * (1 - fy) * (1 - fz)
    w010 = (1 - fx) * fy * (1 - fz)
    w110 = fx * fy * (1 - fz)
    w001 = (1 - fx) * (1 - fy) * fz
    w101 = fx * (1 - fy) * fz
    w011 = (1 - fx) * fy * fz
    w111 = fx * fy * fz
    
    weights = np.array([w000, w100, w010, w110, w001, w101, w011, w111])
    
    # Dot product of weights and features
    f = np.dot(weights, features)
    
    return f
```

**Parameters:**
- $N$: Grid resolution. Typical values range from $16^3$ to $173^3$ depending on the desired accuracy and memory constraints [S2].
- $k$: Feature dimension. Typical values are 2, 4, or 16 [S2].

**Edge Cases and Pitfalls:**
- **Empty Space:** Dense grids are wasteful in empty space because they allocate features to empty areas equally to surface areas [S1, unofficial][S2].
- **Precision:** Boundary conditions must be handled carefully to avoid out-of-bounds access when $x$ is close to 1 [G].
- **Degenerate Input:** If the input coordinate is outside the normalized range $[0, 1]$, it must be clamped or handled appropriately [G].

## Subtopics

### Grid-based MS Module
A grid-based variant of the Multi-Space (MS) module where positional encoding is replaced by features queried from a smaller grid [S3]. It replaces the positional encoding $\gamma(p)$ with features queried by $Q(V_{vis}, p)$, where $V_{vis}$ is a grid similar to the main branch but of smaller size [S3]. This approach is used in models like MS-TensoRFgrid to provide a guideline for MS modules in grid-based NeRF methods, achieving better performance with less cost [S3].

### Hybrid Grid-MLP Radiance Field Encoding
A volumetric feature storage and decoding architecture using a regular grid for feature storage and two MLPs to create density and viewpoint-dependent features, optimized for shader transpilation [S4, unofficial]. Unlike Instant-NGP which uses a hash function, this method uses a regular grid, and unlike Plenoxels which removes neural networks, this method uses two MLPs for density and viewpoint features [S4, unofficial].

### Ternary Feature Grid Network
A feature grid network whose grid entries are parameterized by a ternary set of values $\{-1, 0, +1\}$ to encode each block, enabling lossless reconstruction while maintaining compact model size [S5, unofficial]. It parameterizes grid entries with values from the ternary set $\{-1, 0, +1\}$ and uses the ternary feature grid network to encode each local block defined by the octree partitioning [S5, unofficial]. This ternary-set parameterization drastically reduces per-parameter storage cost compared to standard real-valued parameters [S5, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
- **Memory:** The memory footprint is $O(N^d \cdot k)$, where $N$ is the grid resolution, $d$ is the dimensionality, and $k$ is the feature dimension [S1, unofficial][S2].
- **Time:** The lookup and interpolation time is $O(1)$ per sample, as only 8 grid points are accessed and interpolated [S1, unofficial][S2].

**Measured Performance:**
- In a $128^3$ grid with 16-dim features, there are 33.6 million parameters, but only 53,807 (2.57%) of cells touch the visible surface [S1, unofficial][S2].
- For a trilinearly interpolated 3D grid, only 8 grid points are updated per back-propagated sample, allowing efficient training despite the large number of parameters [S1, unofficial][S2].
- Hardware specifications for the measured performance are Not given in the sources.

**Scaling:**
- The method scales poorly with scene size due to the dense nature of the grid, as the number of parameters grows as $O(N^d)$ while the visible surface area grows only as $O(N^{d-1})$ [S1, unofficial][S2].

**Strengths and Limitations:**
- **Strengths:** Efficient gradient propagation, fast training convergence, simple implementation [S1, unofficial][S2].
- **Limitations:** Wasteful in empty space, high memory usage for large scenes, single-scale resolution [S1, unofficial][S2].

**When to Use:**
- Use when the scene is bounded and dense, and fast training is prioritized over memory efficiency [S1, unofficial][S2].

**When Not to Use:**
- Avoid for large, sparse scenes where memory efficiency is critical [S1, unofficial][S2].

## Background
Dense Grid Encoding is a parametric encoding method that arranges trainable parameters in a dense grid structure [S1, unofficial][S2]. It was developed to address the slow training times of traditional neural radiance fields by leveraging the efficiency of grid-based feature lookups [S1, unofficial][S2]. The method builds on earlier work in parametric encodings that blur the line between classical data structures and neural approaches [S1, unofficial][S2].

## Sources
[S1] Nvidia – learning representations of positions in a 3D scene [pdf], https://nvlabs.github.io/instant-ngp/assets/mueller2022instant.pdf, fetched 2026-10-26 (unofficial)
[S2] Instant Neural Graphics Primitives with a Multiresolution ..., https://www.cs.jhu.edu/~misha/ReadingSeminar/Papers/Mueller22.pdf, fetched 2026-10-28
[S3] MS-NeRF: Multi-Space Neural Radiance Fields, https://doi.org/10.1109/tpami.2025.3540074, fetched 2026-10-26
[S4] Neural Assets: Volumetric Object Capture and Rendering for Interactive Environments, https://core.ac.uk/download/552466290.pdf, fetched 2026-10-30 (unofficial)
[S5] Lossless-INR: Lossless Volumetric Implicit Neural Representations, https://arxiv.org/abs/2607.18150v1, fetched 2026-10-26 (unofficial)
