# Axis-Aligned Neighbor Smoothing

Also called: Weighted Axis-Aligned Smoothing

## Overview
Axis-Aligned Neighbor Smoothing is a weighted smoothing filter that averages color values along a single screen-space axis using depth, normal, and color similarity to preserve edges and reduce noise [S1, unofficial]. It differs from its siblings by restricting the search space to a 1D axis rather than a 2D neighborhood or non-local patches, offering lower computational cost at the expense of directional smoothing bias [S1, unofficial].

## How it works
The method operates on a fragment shader stage, processing pixels sequentially along a chosen axis [G]. It uses a weighted average of neighboring pixels, where weights are determined by geometric consistency (depth and normal) and photometric similarity (color) [S1, unofficial].

### Inputs and Outputs
*   **Inputs**:
    *   `color_texture`: A 2D texture of floating-point colors at binding 0 [S1, unofficial].
    *   `normal_depth_texture`: A 2D texture storing packed normal vectors and depth values at binding 1 [S1, unofficial].
*   **Output**:
    *   A 2D texture of `vec4f` (RGBA) values at render target location 0 [S1, unofficial].

### Data Structures
The `normal_depth_texture` stores geometry information in a 2D texture at binding 1, while the color texture stores the current frame's color buffer at binding 0 [S1, unofficial].

### Parameters
*   `R`: Integer radius for the smoothing window. Default: `7` [S1, unofficial].
*   `WINDOW`: Window size, calculated as `R * 2 + 1` [S1, unofficial].
*   Constants:
    *   Depth weight scale: `0.1` [S1, unofficial].
    *   Depth fwidth epsilon: `0.01` [S1, unofficial].
    *   Distance weight scale: `0.005` [S1, unofficial].
    *   Color weight scale: `2.0` [S1, unofficial].

### Algorithm
For each pixel at screen coordinates $(u, v)$, the filter iterates over neighbors along the selected axis [S1, unofficial].

1.  Let $d$ be the depth at $(u, v)$, $\mathbf{n}$ be the normal, and $\mathbf{c}$ be the color at $(u, v)$ [S1, unofficial].
2.  Initialize `sum_w = 0.0` and `result = vec4(0.0)` [S1, unofficial].
3.  For each offset $i$ in range $[-R, R]$:
    a.  Compute neighbor coordinate $u' = u + i$ (assuming horizontal smoothing; $v' = v$) [S1, unofficial].
    b.  Load neighbor depth $d'$, normal $\mathbf{n}'$, and color $\mathbf{c}'$ from textures [S1, unofficial].
    c.  Compute individual weights:
        *   Depth weight: $w_z = \exp\left( -\frac{|d - d'| \cdot 0.1}{\text{fwidth}(d) + 0.01} \right)$ [S1, unofficial].
        *   Normal weight: $w_n = |\mathbf{n} \cdot \mathbf{n}'|$ [S1, unofficial].
        *   Distance weight: $w_d = \exp(-i^2 \cdot 0.005)$ [S1, unofficial].
        *   Color weight: $w_c = \exp(-\|\mathbf{c} - \mathbf{c}'\|^2 \cdot 2.0)$ [S1, unofficial].
    d.  Compute total weight: $w = w_n \cdot w_z \cdot w_d \cdot w_c$ [S1, unofficial].
    e.  Accumulate: `result += c' * w` and `sum_w += w` [S1, unofficial].
4.  If `sum_w > 0`, `result *= 1.0 / sum_w`. Otherwise, `result` remains zero [S1, unofficial].
5.  Write `result` to the output texture [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def axis_aligned_smooth(color_tex, normal_depth_tex, u, v, axis='horizontal', R=7, W=1024, H=1024):
    """
    Performs weighted axis-aligned smoothing for a single pixel.
    """
    # Load current pixel data
    c = color_tex[u, v]
    n, d = normal_depth_tex[u, v]
    
    # fwidth is a standard shader derivative operation; use a safe fallback [G]
    fwidth_d = 0.01
    
    sum_w = 0.0
    result = [0.0, 0.0, 0.0, 0.0]
    
    for i in range(-R, R + 1):
        # Calculate neighbor coordinates
        if axis == 'horizontal':
            u_neighbor = u + i
            v_neighbor = v
        else:
            u_neighbor = u
            v_neighbor = v + i
            
        # Boundary check
        if not (0 <= u_neighbor < W and 0 <= v_neighbor < H):
            continue
            
        # Load neighbor data from correct bindings
        c_neighbor = color_tex[u_neighbor, v_neighbor]
        n_neighbor, d_neighbor = normal_depth_tex[u_neighbor, v_neighbor]
        
        # Compute weights
        depth_diff = abs(d - d_neighbor)
        w_z = math.exp(-depth_diff * 0.1 / (fwidth_d + 0.01))
        
        w_n = abs(sum(a * b for a, b in zip(n, n_neighbor)))
        
        w_d = math.exp(-i * i * 0.005)
        
        color_diff_sq = sum((a - b) ** 2 for a, b in zip(c, c_neighbor))
        w_c = math.exp(-color_diff_sq * 2.0)
        
        # Total weight
        w = w_n * w_z * w_d * w_c
        
        # Accumulate
        result = [result[k] + c_neighbor[k] * w for k in range(4)]
        sum_w += w
        
    # Normalize
    if sum_w > 0.0:
        result = [x * (1.0 / sum_w) for x in result]
    else:
        result = [0.0, 0.0, 0.0, 0.0]
        
    return result
```

### Edge Cases and Pitfalls
*   **Division by Zero**: The depth weight denominator includes `fwidth(d) + 0.01` to prevent division by zero when depth derivatives are zero [S1, unofficial].
*   **Zero Sum Weights**: If `sum_w` is zero (e.g., all neighbors are invalid or weights are zero), the result is set to zero [S1, unofficial].

## Subtopics

### K-Nearest Neighbor Feature Smoothing with Dropout
A variant that smooths Gaussian semantic features rather than screen-space colors [S2, unofficial]. It computes K-nearest neighbors in 3D space using `pytorch3d.ops.knn_points` on Gaussian centers `xyz` [S2, unofficial]. Features are normalized using L2 normalization [S2, unofficial]. If a dropout rate is specified, a random subset of neighbors is selected and averaged; otherwise, all K neighbors are averaged [S2, unofficial]. Default K is 16 [S2, unofficial].

## Operating characteristics
*   **Time Complexity**: Not given in the sources.
*   **Memory Complexity**: Not given in the sources.
*   **Strengths**: Low computational cost due to 1D axis restriction; effective at reducing high-frequency noise while preserving sharp edges defined by depth and normal discontinuities [S1, unofficial].
*   **Limitations**: Not given in the sources.
*   **When to use**: Not given in the sources.

## Background
This method is implemented in the `voxel_ray_demo` repository by newDINO [S1, unofficial]. It is used in differentiable rendering pipelines to stabilize training by providing smoother gradients for the optimizer [G].

## Sources
[S1] newDINO/voxel_ray_demo, https://github.com/newDINO/voxel_ray_demo, fetched 2026-10-24 (unofficial)
[S2] yzslab/gaussian-splatting-lightning, https://github.com/yzslab/gaussian-splatting-lightning, fetched 2026-10-27 (unofficial)
