# Cubic Interpolation (Mitchell-Netravali)
Also called: B-C cubic convolution, Cubic Filters, Mitchell-Netravali, Mitchell-Netravali Cubic Filter, Mitchell-Netravali family, Two-Parameter Cubic Filter Family

## Overview
The Mitchell-Netravali filter is a family of cubic reconstruction filters parameterized by $B$ and $C$, designed to provide $C^0$ and $C^1$ continuity to prevent high-frequency leakage artifacts during volume rendering [S1, unofficial][S2]. It distinguishes itself from its siblings by offering a tunable trade-off between smoothing and postaliasing, allowing the user to minimize specific artifacts like blurring, ringing, or near-sample-frequency ripple [S1, unofficial][S2]. Unlike the fixed behavior of B-splines or Catmull-Rom splines, this family allows interpolation along specific lines in parameter space (e.g., $2C + B = 1$) to achieve negligible near-sample-frequency ripple [S2].

## How it works
**Inputs and Outputs**
- Input: A scalar volume data set $V$, a ray origin $O$, a ray direction $D$, and a step size $\Delta t$ (or equivalent sampling positions) [S1, unofficial].
- Output: A single accumulated color/opacity value for the ray, computed by sampling the volume at specific 3D coordinates using the Mitchell-Netravali kernel [S1, unofficial].

**Data Structures**
- Volume Data: A 3D array of scalar values (e.g., density or intensity) [S1, unofficial].
- Parameters: Two floating-point values $B$ and $C$ [S1, unofficial].

**The 1D Kernel**
The method uses a separable kernel. The 1D component $h_s(x)$ is defined piecewise based on the absolute distance $|x|$ from the sample point [S1, unofficial][S2]:

$$
h_s(B, C)(x) = 
\begin{cases} 
\frac{1}{6} \left[ (12 - 9B - 6C)|x|^3 + (-18 + 12B + 6C)|x|^2 + (6 - 2B) \right], & \text{if } |x| < 1 \\
\frac{1}{6} \left[ (-B - 6C)|x|^3 + (6B + 30C)|x|^2 + (-12B - 48C)|x| + (8B + 24C) \right], & \text{if } 1 \leq |x| < 2 \\
0, & \text{otherwise}
\end{cases}
$$

Source [S1, unofficial] includes a global factor of $1/6$ in the formula. Source [S2] presents the polynomial coefficients without the $1/6$ factor explicitly in the displayed equation block but refers to the same family. The standard definition includes the $1/6$ normalization to ensure proper energy conservation [S1, unofficial]. The filter satisfies the constraint $\sum_{n=-\infty}^{\infty} h(x-n) = 1$ to prevent sample frequency ripple [S1, unofficial].

**Parameters**
- $B, C$: Tuning parameters that trade off aliasing effects (blurring, ringing, anisotropy) [S1, unofficial].
- Typical Values:
  - $B=1.0, C=0.0$: Cubic B-splines (heavy smoothing, low postaliasing) [S1, unofficial][S2].
  - $B=0.0, C=0.5$: Catmull-Rom splines (less smoothing, poor postaliasing/scalloped crests) [S2].
  - $2C + B = 1$: Filters along this line (including Catmull-Rom and B-splines) have negligible near-sample-frequency ripple [S2].
  - Range: The paper confines attention to $(B, C) \in [0, 1] \times [0, 1]$ [S2].

**Algorithm Steps**
1. For each sample point $P$ along the ray in the volume [S1, unofficial].
2. Determine the integer grid coordinates $(i, j, k)$ such that $i \leq P_x < i+1$, etc. [G].
3. Compute the fractional offsets:
   $$ u = P_x - i, \quad v = P_y - j, \quad w = P_z - k $$
4. For each dimension, identify the 4 nearest integer indices. For $x$, these are $i-1, i, i+1, i+2$ [S1, unofficial].
5. Compute the 1D kernel weights for each offset relative to the sample point [S1, unofficial].
   - For $x$:
     $$ w_{x, i-1} = h_s(B, C)(u + 1) $$
     $$ w_{x, i} = h_s(B, C)(u) $$
     $$ w_{x, i+1} = h_s(B, C)(u - 1) $$
     $$ w_{x, i+2} = h_s(B, C)(u - 2) $$
   - Repeat for $y$ and $z$ to get $w_{y, \cdot}$ and $w_{z, \cdot}$ [S1, unofficial].
6. Compute the 3D interpolated value $V(P)$ by convolving the 64 neighboring voxels with the separable weights [S1, unofficial]:
   $$ V(P) = \sum_{dx=-1}^{2} \sum_{dy=-1}^{2} \sum_{dz=-1}^{2} V(i+dx, j+dy, k+dz) \cdot w_{x, i+dx} \cdot w_{y, j+dy} \cdot w_{z, k+dz} $$
7. Clamp the resulting value if necessary, as general cubic interpolation can produce values outside the input range [S1, unofficial].

**Pseudocode**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def mitchell_netravali_1d(x, B, C):
    """Computes the 1D Mitchell-Netravali kernel value for distance x."""
    abs_x = abs(x)
    if abs_x < 1.0:
        term3 = (12.0 - 9.0 * B - 6.0 * C) * (abs_x ** 3)
        term2 = (-18.0 + 12.0 * B + 6.0 * C) * (abs_x ** 2)
        term1 = (6.0 - 2.0 * B)
        return (term3 + term2 + term1) / 6.0
    elif abs_x < 2.0:
        term3 = (-B - 6.0 * C) * (abs_x ** 3)
        term2 = (6.0 * B + 30.0 * C) * (abs_x ** 2)
        term1 = (-12.0 * B - 48.0 * C) * abs_x
        term0 = (8.0 * B + 24.0 * C)
        return (term3 + term2 + term1 + term0) / 6.0
    else:
        return 0.0

def sample_volume_mitchell_netravali(volume, voxel_size, origin, direction, step, B, C):
    """Samples a 3D volume using Mitchell-Netravali interpolation."""
    # Precompute 1D weights for x, y, z dimensions
    def get_weights(frac):
        return [
            mitchell_netravali_1d(frac + 1.0, B, C),
            mitchell_netravali_1d(frac, B, C),
            mitchell_netravali_1d(frac - 1.0, B, C),
            mitchell_netravali_1d(frac - 2.0, B, C)
        ]

    # Ray marching loop
    t = 0.0
    accumulated_value = 0.0
    while t < 1.0:  # Placeholder for ray length; implementation depends on traversal
        P = origin + direction * t * step
        # Convert to voxel coordinates
        vx = P[0] / voxel_size
        vy = P[1] / voxel_size
        vz = P[2] / voxel_size
        
        ix, iy, iz = int(vx), int(vy), int(vz)
        ux, uy, uz = vx - ix, vy - iy, vz - iz
        
        wx = get_weights(ux)
        wy = get_weights(uy)
        wz = get_weights(uz)
        
        # 3D convolution over 4x4x4 neighborhood
        value = 0.0
        for dx in range(4):
            for dy in range(4):
                for dz in range(4):
                    value += volume[ix + dx - 1, iy + dy - 1, iz + dz - 1] * wx[dx] * wy[dy] * wz[dz]
        
        # Clamp to valid data range
        value = max(0.0, min(1.0, value))
        accumulated_value += value
        t += 1.0
        
    return accumulated_value
```

**Edge Cases and Pitfalls**
- **Clamping**: General cubic interpolation can produce values outside the input range (overshoot/ringing). These must be clamped to the valid data range [S1, unofficial].
- **Ripple Artifacts**: Filters along the 'fold' line in the B-C space (e.g., $B=0.5, C=0.85$) produce near-sample-frequency ripple. This creates a dimpled texture with high-frequency gradient variations in shading, despite faithful overall geometry [S2].
- **Parameter Mapping**: The mapping from $(B, C)$ space to smoothing-postaliasing space is not one-to-one; the $(1,1)$ corner is 'folded' over [S2].
- **Degenerate Input**: Linear interpolation suffers from $C^1$ discontinuities that cause high-frequency leakage, whereas the $C^1$ continuity of this family minimizes such leakage [S1, unofficial].

## Subtopics

### [Cubic Interpolation](2438-cubic-interpolation.md)
A higher-order polynomial reconstruction method that samples 64 neighboring voxels to approximate a scalar value at any location within a volume, producing smoother results than linear interpolation. It distinguishes itself from its siblings by utilizing a full cubic kernel in three dimensions to minimize high-frequency leakage artifacts, at the cost of significantly increased computational complexity. Builds on [Cubic Interpolation (Mitchell-Netravali)](2073-cubic-interpolation-mitchell-netravali.md).

## Operating characteristics
- **Time Complexity**: In 3D, the method requires 64 nearest neighbor samples per voxel evaluation [S1, unofficial]. The spatial extent is $4^N$ samples, where $N$ is the dimension (4 for 1D, 16 for 2D, 64 for 3D) [S1, unofficial].
- **Memory Complexity**: Requires access to a $4 \times 4 \times 4$ neighborhood of voxels around the sample point [S1, unofficial].
- **Performance**: Significantly more expensive than linear interpolation (8 samples) or nearest-neighbor (1 sample) [S1, unofficial].
- **Strengths**:
  - Provides $C^0$ and $C^1$ continuity, reducing high-frequency leakage artifacts compared to linear interpolation [S1, unofficial].
  - Tunable parameters allow balancing between smoothing and postaliasing [S2].
  - Filters along the line $2C + B = 1$ offer negligible near-sample-frequency ripple [S2].
- **Limitations**:
  - Can produce values outside the input range, requiring clamping [S1, unofficial].
  - Specific parameter choices (along the 'fold' line) can introduce high-frequency dimpled textures due to near-sample-frequency ripple [S2].
  - Computationally intensive due to 64 texture fetches per sample in 3D [S1, unofficial].
- **When to Use**: Recommended for applications where higher quality reconstruction is required, especially in the presence of rapidly varying signals, and where near-sample-frequency ripple is a concern (use $2C + B = 1$) [S2].
- **When Not to Use**: Time-critical applications where trilinear interpolation is sufficient [S2].

## Background
The Mitchell-Netravali filter was introduced by Mitchell and Netravali in 1988 [S1, unofficial][S2]. It is a family of cubic filters studied extensively in the context of image and volume reconstruction [S2]. The filter is widely used in volume rendering to balance the trade-offs between blurring and aliasing artifacts [S1, unofficial][S2].

## Sources
[S1] A Parallel, Feed-Forward Volume Rendering Algorithm, https://www.cs.unc.edu/techreports/91-029.pdf, fetched 2026-10-27 (unofficial)
[S2] An Evaluation of Reconstruction Filters for Volume Rendering, https://www.cs.cornell.edu/~srm/publications/Vis94-filters.pdf, fetched 2026-10-30
