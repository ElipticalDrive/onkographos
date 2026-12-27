# High Order Interpolation (Cubic/B-Spline)
Also called: Cubic Convolution, Cubic Splines

## Overview
High-order interpolation methods, specifically cubic convolution and B-spline interpolation, reduce the bias and sharpness loss associated with trilinear interpolation [S1, unofficial]. While trilinear interpolation smooths transitions, these methods provide superior image quality at the cost of significantly higher computational cost and memory bandwidth [S2, unofficial]. This method encompasses a broader class of cubic kernels than its parent [Tricubic B-Spline Interpolation](8246-tricubic-b-spline-interpolation.md), which is restricted to uniform B-splines [G].

## How it works
**Inputs and Outputs:**
- Input: A 3D volume grid $V$ and a continuous sampling coordinate $P = (x, y, z)$ [G].
- Output: The interpolated scalar value $I(P)$ at coordinate $P$ [G].

**Data Structures:**
- The volume $V$ is stored as a dense 3D array [G].
- Computation requires a neighborhood of 64 voxels surrounding the target coordinate [S2, unofficial].

**Method:**
1. **Identify the Grid Cell:** Determine the integer base coordinates $(i, j, k)$ such that $i \le x < i+1$, $j \le y < j+1$, $k \le z < k+1$ [G].
2. **Compute Fractional Offsets:** Calculate the fractional parts of the coordinates:
   $$ f_x = x - i, \quad f_y = y - j, \quad f_z = z - k $$
3. **Select Kernel:** Choose a cubic kernel function $K(u)$ [G]. Common choices include:
   - **Cubic B-Spline:** $K(u) = \frac{1}{6} \begin{cases} 3u^3 - 6u^2 + 4 & 0 \le |u| < 1 \\ -3u^3 + 6|u|^2 - 12|u| + 8 & 1 \le |u| < 2 \\ 0 & \text{otherwise} \end{cases}$ [G]
   - **Cubic Convolution (Mitchell-Netravali):** Uses parameters $B$ and $C$ to balance sharpness and ringing [G].
4. **Gather Neighborhood:** Retrieve the 64 voxel values $V_{i+dx, j+dy, k+dz}$ for $dx, dy, dz \in \{-1, 0, 1, 2\}$ [S2, unofficial].
5. **Compute Weights:** Calculate the kernel weight for each dimension based on the distance from the sample point to the voxel center. For a voxel at offset $d$ in one dimension, the weight is $K(f + d)$ [G].
6. **Trilinear-like Combination:** Combine the 64 values using the product of the 1D kernel weights. The final value is the sum of the weighted voxels:
   $$ I(P) = \sum_{dx=-1}^{2} \sum_{dy=-1}^{2} \sum_{dz=-1}^{2} V_{i+dx, j+dy, k+dz} \cdot K(f_x + dx) \cdot K(f_y + dy) \cdot K(f_z + dz) $$

**Parameters:**
- Kernel coefficients (e.g., $B, C$ for Mitchell-Netravali) [G].
- Neighborhood size: Fixed at 64 voxels [S2, unofficial].

**Edge Cases and Pitfalls:**
- **Boundary Conditions:** The $4 \times 4 \times 4$ neighborhood extends beyond the volume boundaries for samples near the edges. Proper boundary handling (clamping, wrapping, or reflection) is required [G].
- **Computational Cost:** The method demands significantly more computational resources than trilinear interpolation [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def high_order_interpolation(volume, x, y, z, kernel_func):
    """
    Interpolate a value from a 3D volume using a high-order cubic kernel.
    
    Args:
        volume: 3D list of lists of lists.
        x, y, z: Continuous coordinates.
        kernel_func: A function K(u) returning the weight for distance u.
        
    Returns:
        Interpolated scalar value.
    """
    # 1. Identify base integer coordinates (floor for negative coordinates)
    ix = math.floor(x)
    iy = math.floor(y)
    iz = math.floor(z)
    
    # 2. Compute fractional offsets
    fx = x - ix
    fy = y - iy
    fz = z - iz
    
    # 3. Initialize sum
    total = 0.0
    
    # 4. Iterate over the 4x4x4 neighborhood
    # Offsets are -1, 0, 1, 2 relative to the base index
    for dx in [-1, 0, 1, 2]:
        for dy in [-1, 0, 1, 2]:
            for dz in [-1, 0, 1, 2]:
                vx, vy, vz = ix + dx, iy + dy, iz + dz
                # Boundary check [G]
                if 0 <= vx < len(volume) and 0 <= vy < len(volume[0]) and 0 <= vz < len(volume[0][0]):
                    voxel_val = volume[vx][vy][vz]
                else:
                    voxel_val = 0.0
                
                # Calculate kernel weights for each dimension
                wx = kernel_func(abs(fx + dx))
                wy = kernel_func(abs(fy + dy))
                wz = kernel_func(abs(fz + dz))
                
                # Accumulate weighted value
                total += voxel_val * wx * wy * wz
                    
    return total
```

## Subtopics

### [B-spline Volume Representation with Subdivision](14820-b-spline-volume-representation-with-subdivision.md)
This method represents medical image datasets using B-spline basis functions to enable smooth interpolation and multi-resolution rendering, avoiding the quality loss of linear interpolation while maintaining interactive rates. It sets itself apart from standard trilinear interpolation by providing superior image quality through subdivision algorithms that are faster than direct basis function evaluation, and it differs from simple hierarchical mipmaps by explicitly maintaining a high-resolution super-resolution representation for Regions of Interest (ROI) alongside a low-resolution approximation for global context.

## Operating characteristics
- **Time Complexity:** $O(1)$ per sample, but with a significantly higher constant factor than trilinear interpolation [G].
- **Memory Bandwidth:** High. The requirement for a $4 \times 4 \times 4$ neighborhood means more data is fetched from memory compared to the 8 voxels required by trilinear interpolation [S2, unofficial].
- **Quality:** Offers higher visual fidelity than trilinear interpolation, avoiding the diamond structures or crosses that appear at large magnification factors with trilinear kernels [S2, S3, unofficial].
- **Limitations:** Demands more computational resources than trilinear interpolation [S1, unofficial]. The trade-off between quality and computational cost/memory bandwidth must be considered [S2, unofficial].
- **When to Use:** When visual fidelity is prioritized over speed [G].
- **When Not to Use:** When performance or memory bandwidth is a bottleneck [G].

## Background
Cubic convolution and B-spline methods provide better image quality than trilinear interpolation, though they require a neighborhood of 64 voxels and a significantly larger amount of computations [S2, S3, unofficial]. Trilinear interpolation, while fast, introduces bias and reduces sharpness [S1, unofficial]. High-order interpolation methods have been developed to address these limitations in volume visualization [S2, unofficial].

## Sources
[S1] volume rendering, https://grokipedia.com/page/Volume_rendering, fetched 2026-10-26 (unofficial)
[S2] Volume Visualization and Volume Rendering Techniques, https://www.cs.unh.edu/~cs880/visualization/Meissner-VolRenderingEGTutorial-rdb.pdf, fetched 2026-10-27 (unofficial)
[S3] Volume visualization and volume rendering techniques, https://vcg.seas.harvard.edu/publications/20000101-volume-visualization-and-volume-rendering-techniques/paper, fetched 2026-10-27 (unofficial)
