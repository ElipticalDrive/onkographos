# DONeRF Depth Oracle Filtering

Also called: Classified Depth Oracle, DONeRF Discretization and Blurring, Depth smoothing filter, Neighborhood filter

## Overview
DONeRF Depth Oracle Filtering is a preprocessing step applied to the training targets of the depth oracle network to improve surface detection consistency and reduce false negatives [S2]. It operates by smoothing classification targets in image and depth space, unlike [Hexagonal Multisampling Pattern Derivation](3498-hexagonal-multisampling-pattern-derivation.md) which derives sampling patterns directly, and unlike [Hierarchical Sampling for Hemispherical Wavefronts](4691-hierarchical-sampling-for-hemispherical-wavefronts.md) which focuses on wavefronts [S2]. Trade-offs are detailed in Operating characteristics.

## How it works
The method filters the ground-truth classification targets generated for the depth oracle network [S2]. The oracle predicts a likelihood for each discretized segment along a ray, where a high value indicates the segment should receive samples and a low value indicates it should be skipped [S2].

### Inputs and Outputs
- **Input**: The unfiltered one-hot classification target $C_{x,y}(z)$ for each pixel $(x,y)$ and discretized depth segment $z$ [S2].
- **Output**: The filtered classification target $\hat{C}_{x,y}(z)$ used for training the depth oracle network [S2].
- **Note**: Filtering is applied only to training targets; no filtering is performed during inference [S2].

### Data Structures
The classification target is a 3D array indexed by pixel coordinates $(x,y)$ and depth segment index $z$ [S2].
- $C_{x,y}(z)$: Binary value (0 or 1) [S2].
- $d_s$: Depth of the first surface along the ray [S2].
- $d_z, d_{z+1}$: Discretization boundaries for segment $z$ [S2].

### Formulas and Definitions
The unfiltered target is a one-hot encoding [S2]:
$$
C_{x,y}(z) = \begin{cases} 1, & \text{if } d_z \leq d_s < d_{z+1} \\ 0, & \text{otherwise} \end{cases}
$$
where $d_s$ is the depth of the first surface, and $d_z, d_{z+1}$ are the boundaries of the discretized segment $z$ [S2].

The filtering consists of two stages: a 2D spatial neighborhood filter and a 1D depth-axis smoothing filter [S2].

1. **2D Neighborhood Filter (Radial)**:
   Applies a radial filter to include values from neighboring rays with a contribution weighted by their distance [S2]. For a filter size $K$, the intermediate target $\hat{C}_{x,y}(z)$ is computed as:
   $$
   \hat{C}_{x,y}(z) = \max_{i,j \in \pm \lfloor K/2 \rfloor} \left( C_{x+i,y+j}(z) - \frac{\sqrt{2+j^2}}{\sqrt{2 \cdot \lfloor K/2 \rfloor}} \right)
   $$
   Here, $i$ and $j$ are offsets in the x and y directions [S2]. The term $\frac{\sqrt{2+j^2}}{\sqrt{2 \cdot \lfloor K/2 \rfloor}}$ represents the distance weight used in the radial filter [S2]. For a $5 \times 5$ filter ($K=5$), rays at distances 3, 2, 1, 0 pixels contribute 0, ≈0.30, ≈0.65, 1 respectively [S2]. For multiple depth values with the same discretization result, the maximum result is taken to ensure the largest value is placed at the actual surface [S2].

2. **1D Depth Smoothing Filter**:
   Applies a 1D triangle filter along the depth axis with kernel size $Z$ [S2]:
   $$
   \hat{C}(z) = \min \left( \sum_{i=-\lfloor Z/2 \rfloor}^{\lfloor Z/2 \rfloor} \hat{C}(z+i) \frac{\lfloor Z/2 \rfloor + 1 - |i|}{\lfloor Z/2 \rfloor + 1}, 1 \right)
   $$
   This acts as label smoothing, blurring depth values to help the oracle predict consistent outputs at depth discontinuities [S2].

### Parameters
- **Filter Size $K$**: Size of the 2D spatial filter [S2]. Example: $K=5$ [S2].
- **Kernel Size $Z$**: Size of the 1D depth filter [S2]. Example: $Z=5$ [S2].
- **Loss Function**: Binary Cross-Entropy (BCE) [S2].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def filter_depth_oracle_targets(C, K, Z):
    """
    Filters the depth oracle classification targets.
    
    Args:
        C: 3D list of shape (H, W, D) containing binary classification targets.
           C[x][y][z] is 1 if the surface is in segment z, else 0.
        K: Integer, size of the 2D spatial filter (must be odd).
        Z: Integer, size of the 1D depth filter (must be odd).
        
    Returns:
        filtered_C: 3D list of shape (H, W, D) with filtered targets.
    """
    H, W, D = len(C), len(C[0]), len(C[0][0])
    
    # Step 1: 2D Neighborhood Filter
    step1 = [[[-float('inf')] * D for _ in range(W)] for _ in range(H)]
    half_K = K // 2
    denom_2d = math.sqrt(2 * half_K)
    
    for x in range(H):
        for y in range(W):
            for z in range(D):
                max_val = -float('inf')
                for i in range(-half_K, half_K + 1):
                    for j in range(-half_K, half_K + 1):
                        nx, ny = x + i, y + j
                        if 0 <= nx < H and 0 <= ny < W:
                            weight = math.sqrt(2 + j**2) / denom_2d
                            val = C[nx][ny][z] - weight
                            if val > max_val:
                                max_val = val
                step1[x][y][z] = max_val
                
    # Step 2: 1D Depth Smoothing Filter
    filtered_C = [[[0.0] * D for _ in range(W)] for _ in range(H)]
    half_Z = Z // 2
    
    for x in range(H):
        for y in range(W):
            for z in range(D):
                sum_val = 0.0
                for i in range(-half_Z, half_Z + 1):
                    nz = z + i
                    if 0 <= nz < D:
                        weight = (half_Z + 1 - abs(i)) / (half_Z + 1)
                        sum_val += step1[x][y][nz] * weight
                filtered_C[x][y][z] = min(sum_val, 1.0)
                
    return filtered_C
```

### Edge Cases and Pitfalls
- **Filter Size**: Using an even larger filter size than recommended (e.g., $K > 5$) may reduce overall quality because it places many samples in empty space rather than on the surface [S2].
- **False Positives vs Negatives**: Filtering increases false positives (sampling regions that do not need samples) but decreases false negatives (missing surfaces) [S2]. This is acceptable because the local raymarching network handles empty space (no image contribution), while missing surfaces clearly reduces image quality [S2].
- **Inference**: No filtering is done during inference; the filter is strictly for training target generation [S2].

## Operating characteristics
- **Performance Gain**: The neighborhood filter adds 1.3 dB–1.8 dB to PSNR, and the depth smoothing filter adds 0.1 dB, measured on test scenes with configuration $K=5, Z=5, I=128$ compared to the baseline [S2].
- **Cost**: The filtering adds no inference cost as it is applied only to training targets [S2].
- **Scaling**: The method scales with the filter sizes $K$ and $Z$ during target generation; larger filters increase computational cost and may degrade quality if too large [S2].
- **Complexity**: Not given in the sources.

## Background
DONeRF (Depth Oracle Networks) was introduced to enable real-time rendering of compact neural radiance fields [S2]. The depth oracle filtering technique was developed to address the difficulty of training the oracle to predict consistent outputs at depth discontinuities by providing a multi-class target that is filtered in image-space and along the depth axis [S2].

## Sources
[S2] DONeRF: Towards Real‐Time Rendering of Compact Neural Radiance Fields using Depth Oracle Networks, https://doi.org/10.1111/cgf.14340, fetched 2026-10-26
