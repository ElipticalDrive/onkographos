# Morton Code Spatial Sorting

Also called: 3D Morton code sorting, Morton order calculation, Z-order curve sorting

## Overview
Morton Code Spatial Sorting is a data reorganization technique that sorts 3D points or volumetric primitives by their Morton (Z-order) codes to improve spatial locality in memory [S1, unofficial][S2, unofficial][S3, unofficial]. By mapping multi-dimensional coordinates to a one-dimensional array such that points close in 3D space remain close in the linear sequence, this method enhances cache coherency for subsequent rendering, compression, or processing steps [S1, unofficial][S2, unofficial][S3, unofficial].

## How it works
**Inputs:** A set of $N$ 3D points, typically represented as a tensor or array of shape $[N, 3]$ containing floating-point coordinates $(x, y, z)$ [S1, unofficial].
**Outputs:** A permutation index array of length $N$ that reorders the input points such that their Morton codes are sorted in ascending order [S2, unofficial].

### Data Structures
1. **Input Points:** Array of shape $[N, 3]$ [S1, unofficial].
2. **Morton Codes:** Array of shape $[N]$, stored as 32-bit or 64-bit unsigned integers [S2, unofficial].
3. **Sort Indices:** Array of shape $[N]$, containing the permutation required to sort the Morton codes [S2, unofficial].

### Algorithm Steps
1. **Normalization and Quantization:**
   * Compute the minimum and maximum values for each dimension:
     $$ m_d = \min_i P_{i,d}, \quad M_d = \max_i P_{i,d} $$
     where $d \in \{x, y, z\}$ [S2, unofficial].
   * Calculate the range for each dimension:
     $$ R_d = M_d - m_d $$
     [S2, unofficial].
   * Handle degenerate cases where the range is near-zero: if $R_d < 10^{-8}$, set $R_d = 1.0$ [S2, unofficial].
   * Normalize coordinates to $[0, 1]$:
     $$ P'_{i,d} = \frac{P_{i,d} - m_d}{R_d} $$
     [S2, unofficial].
   * Quantize to a 10-bit integer grid (range $[0, 1023]$):
     $$ Q_{i,d} = \text{clip}\left( \lfloor P'_{i,d} \times 1023 \rfloor, 0, 1023 \right) $$
     [S2, unofficial].

2. **Morton Code Calculation:**
   * Interleave the bits of the quantized coordinates $Q_{i,x}, Q_{i,y}, Q_{i,z}$ to form the Morton code $M_i$:
     $$ M_i = \text{interleave}(Q_{i,x}, Q_{i,y}, Q_{i,z}) $$
     [S2, unofficial].
   * The interleave function spreads the bits of each coordinate into distinct positions (e.g., $x_0, y_0, z_0, x_1, y_1, z_1, \dots$) [S2, unofficial].

3. **Sorting:**
   * Compute the sort indices based on the Morton codes:
     $$ \text{indices} = \text{argsort}(M) $$
     [S2, unofficial].

4. **Reordering:**
   * Apply the indices to reorder the original point data and any associated attributes (e.g., colors, opacities, normals):
     $$ P_{\text{sorted}}[k] = P[\text{indices}[k]] $$
     [S2, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def spread_bits(v: np.ndarray) -> np.ndarray:
    """Spread 10 bits of v into every-third-bit positions."""
    v = v.astype(np.uint64)
    v = (v | (v << 16)) & np.uint64(0x030000FF)
    v = (v | (v << 8)) & np.uint64(0x0300F00F)
    v = (v | (v << 4)) & np.uint64(0x030C30C3)
    v = (v | (v << 2)) & np.uint64(0x09249249)
    return v

def compute_morton(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Compute Morton codes for 3D points."""
    return spread_bits(x) | (spread_bits(y) << 1) | (spread_bits(z) << 2)

def morton_sort(points: np.ndarray) -> np.ndarray:
    """Sort 3D points by Morton code.
    Args:
        points: Array of shape [N, 3] with float coordinates.
    Returns:
        indices: Array of shape [N] containing the sort order.
    """
    mins = np.min(points, axis=0)
    maxs = np.max(points, axis=0)
    ranges = maxs - mins
    ranges = np.where(ranges < 1e-8, 1.0, ranges)
    normalized = (points - mins) / ranges
    quantized = (normalized * 1023).astype(np.uint32)
    quantized = np.clip(quantized, 0, 1023)
    morton_codes = compute_morton(quantized[:, 0], quantized[:, 1], quantized[:, 2])
    return np.argsort(morton_codes).astype(np.uint32)
```

### Parameters and Edge Cases
* **Quantization Grid:** The method uses a fixed 10-bit grid per dimension, mapping coordinates to integers in $[0, 1023]$ [S2, unofficial].
* **Zero Range:** If all points share the same coordinate in a dimension, the range is zero. The algorithm sets the range to $1.0$ to prevent division by zero [S2, unofficial].
* **Precision:** Floating-point normalization errors can cause points very close in space to map to different grid cells; using float64 for intermediate calculations is recommended [G].

## Subtopics

### [Shuffled Morton Order](10211-shuffled-morton-order.md)
A vertex reordering policy for point clouds that combines Morton code sorting with block shuffling to improve GPU cache coherency and reduce atomic contention during rendering. Pure Morton sorting provides excellent spatial locality but can cause excessive atomic contention when multiple GPU waves map to the same screen pixel, while pure shuffling causes cache thrashing. By sorting points by Morton code and then shuffling contiguous batches, it achieves high rendering performance with low sensitivity to viewpoint changes.

### Morton-ordered Block Layout
A spatial organization scheme that orders Gaussian blocks using Morton (Z-order) curves to preserve geometric coherence and improve CPU cache hit rates [S3, unofficial]. It maps 3D block coordinates to 1D Morton order indices to store blocks contiguously in memory [S3, unofficial]. It is chosen when out-of-core traversal requires high spatial locality to minimize PCIe traffic and cache evictions [S3, unofficial].

### Morton Z-Order Gaussian Storage
Storing Gaussians on CPU in Morton Z-order to exploit spatial coherency and improve training performance, resorting them at every densification iteration [S4, unofficial]. It stores all Gaussian properties in a single PyTorch tensor in RAM as an array of structures (AoS) [S4, unofficial]. It is chosen when training ultra-large-scale datasets requires efficient CPU-to-GPU transfers and cache-friendly densification steps [S4, unofficial].

### Entropy Encoding with Morton Order
A compression step where 3D Gaussians are linearized along a space-filling curve to exploit spatial coherence of scene parameters for entropy and run-length encoding [S5]. It sorts the Gaussians in Morton order and then applies entropy encoding and run-length encoding to the sorted data [S5]. It is chosen when reducing memory bandwidth requirements for real-time novel view synthesis on low-end devices [S5].

## Operating characteristics
* **Time Complexity:** $O(N \log N)$ due to the sorting step [S1, unofficial][S2, unofficial]. The Morton code calculation is $O(N)$ with a small constant factor depending on bit width [S1, unofficial][S2, unofficial].
* **Memory Complexity:** $O(N)$ to store the Morton codes and sort indices [S1, unofficial][S2, unofficial].
* **Performance:** Significantly improves CPU cache hit rates (up to 95.2% vs 42.1% for random order) and reduces PCIe traffic in out-of-core rendering scenarios [S3, unofficial]. It also improves compression ratios when quantizing and saving data as PNG [S2, unofficial].
* **Limitations:** The sorting step is a bottleneck for very large datasets if not optimized [S1, unofficial][S2, unofficial].

## Background
Morton code spatial sorting is used in 3D Gaussian Splatting pipelines to manage large-scale point clouds efficiently [S1, unofficial][S2, unofficial][S3, unofficial][S4, unofficial][S5]. It leverages the Z-order curve's locality preservation to optimize memory access patterns in both CPU and GPU pipelines [S1, unofficial][S2, unofficial][S3, unofficial]. The method was adopted in recent research on scalable 3DGS training and rendering, including EGGS [S1, unofficial], gsplat-mlx [S2, unofficial], TideGS [S3, unofficial], A LoD of Gaussians [S4, unofficial], and Compressed 3D Gaussian Splatting [S5].

## Sources
[S1] Ingyu-Jeong/EGGS, https://github.com/Ingyu-Jeong/EGGS, fetched 2026-10-26 (unofficial)
[S2] RobotFlow-Labs/gsplat-mlx, https://github.com/RobotFlow-Labs/gsplat-mlx, fetched 2026-10-27 (unofficial)
[S3] TideGS: Scalable Training of Over One Billion 3D Gaussian Splatting Primitives via Out-of-Core Optimization, https://doi.org/10.48550/arxiv.2605.20150, fetched 2026-10-26 (unofficial)
[S4] A LoD of Gaussians: Unified Training and Rendering for Ultra-Large Scale Reconstruction with External Memory, https://doi.org/10.48550/arXiv.2507.01110, fetched 2026-10-28 (unofficial)
[S5] Compressed 3D Gaussian Splatting for Accelerated Novel View Synthesis, https://doi.org/10.1109/cvpr52733.2024.00985, fetched 2026-10-26
