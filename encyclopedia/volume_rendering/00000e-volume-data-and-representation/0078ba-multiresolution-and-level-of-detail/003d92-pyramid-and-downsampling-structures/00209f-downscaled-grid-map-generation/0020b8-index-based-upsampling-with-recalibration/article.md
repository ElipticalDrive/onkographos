# Index-Based Upsampling with Recalibration


## Overview
Index-Based Upsampling with Recalibration upsamples low-resolution tensors to high resolution by gathering values via an index map and scaling them with a recalibration map, specifically designed for depth values [S1, unofficial].

## How it works
**Inputs and Outputs:** The method takes a low-resolution tensor, an `index_map`, and a `recalib_map` as inputs [S1, unofficial], and produces a high-resolution tensor as output [S1, unofficial].

**Data Structures:** The `index_map` is a tensor of shape $(H \times W, 2)$ containing integer indices mapping high-resolution pixels to low-resolution pixels [S1, unofficial]. The `recalib_map` is a tensor of shape $(H \times W)$ containing scaling factors for recalibration [S1, unofficial]. $H$ and $W$ denote the height and width of the high-resolution output [G].

**Steps:**
1. **Gather:** For each high-resolution pixel, retrieve the corresponding low-resolution coordinates from `index_map` [S1, unofficial].
2. **Recalibrate:** Multiply the gathered low-resolution value by the scaling factor from `recalib_map` at the same pixel index to adjust for resolution changes [S1, unofficial].

**Formula:**
Exact closed-form equation not given in the sources. The operation is defined as $T_{\text{high}}[k] = T_{\text{low}}[I[k]] \cdot R[k]$ for $k \in [0, H \times W)$, where $I$ is the index map and $R$ is the recalibration map [S1, unofficial].

**Parameters:** Typical values for the resolution scaling ratio are 1.5, and rendering thresholds may be set to $5 \times 10^{-5}$ [S1, unofficial].

**Edge Cases and Pitfalls:** Boundary conditions for `index_map` must be handled to avoid out-of-bounds access [G]. Precision issues may arise if index mapping is not integer-accurate [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def index_based_upsampling_with_recalibration(T_low, index_map, recalib_map, H_high, W_high):
    """
    Upsamples low-resolution tensor T_low to high resolution using index_map and recalib_map.
    
    Args:
        T_low: Low-resolution tensor of shape (H_low, W_low, C).
        index_map: Tensor of shape (H_high * W_high, 2) with integer indices.
        recalib_map: Tensor of shape (H_high * W_high) with scaling factors.
        H_high, W_high: Height and width of the high-resolution output.
        
    Returns:
        T_high: High-resolution tensor of shape (H_high, W_high, C).
    """
    C = len(T_low[0][0]) if len(T_low[0]) > 1 and len(T_low[0][0]) > 1 else 1
    T_high = [[[0.0] * C for _ in range(W_high)] for _ in range(H_high)]
    N = len(index_map)
    for k in range(N):
        u, v = index_map[k]
        scale = recalib_map[k]
        y, x = divmod(k, W_high)
        for c in range(C):
            T_high[y][x][c] = T_low[u][v][c] * scale
    return T_high
```

## Subtopics

### [Depth-Aware Upsampling](2777-depth-aware-upsampling.md)
Depth-aware upsampling reduces blue noise and performance costs in volumetric rendering by rendering clouds to a low-resolution RGBA texture and a distance buffer, then upsampling to high resolution using the depth buffer. It differs from standard bilinear upsampling by weighting the interpolation of low-resolution samples based on the depth difference between the high-resolution fragment and the low-resolution depth values, ensuring that samples from similar depth planes contribute more to the final color.

## Operating characteristics
* **Time Complexity:** Not given in the sources.
* **Memory Complexity:** Not given in the sources.
* **Strengths:** Not given in the sources.
* **Limitations:** Not given in the sources.
* **When to use:** Not given in the sources.
* **When not to use:** Not given in the sources.

## Background
The implementation referenced in the sources is derived from the DeepSDF repository, which was directly copied into the DIST-Renderer project [S1, unofficial].

## Sources
[S1] B1ueber2y/DIST-Renderer, https://github.com/B1ueber2y/DIST-Renderer, fetched 2026-10-26 (unofficial)
