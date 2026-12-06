# Catmull-Rom Interpolation

Also called: Catmull-Rom spline, Cardinal Spline, Cardinal spline interpolation, Cardinal Spline / Catmull-Rom Filter

## Overview
Catmull-Rom interpolation is a $C^1$-continuous cubic interpolation scheme that replaces piecewise-trilinear interpolation to eliminate normal discontinuities and visual artifacts like "ring patterns" in animations [S1]. It is the unique interpolating cubic-spline function capable of reconstructing a straight line accurately, defined by parameters $B=0$ and $C=1/2$ in the cardinal spline family [S2, unofficial]. It is chosen when smooth gradients and continuous surface normals are required, accepting the trade-off of wider spatial extent and higher computational cost compared to linear filters [S3, unofficial][S4, book].

## How it works
**Inputs:**
- Scalar volume data $f_{i,j,k}$ defined on a rectilinear grid [G].
- A query point $\mathbf{p} = (x, y, z)$ within the volume [G].

**Outputs:**
- Interpolated scalar value $f(\mathbf{p})$ [G].

**Data Structures:**
- The method requires access to a $3 \times 3 \times 3$ array of neighboring cells (64 vertices) to compute the tricubic approximant for a single voxel [S1].
- In the separable implementation, it requires the 1D kernel values for the current sample offset [G].

**1D Kernel Definition:**
The 1D filter function $h(u)$ is defined piecewise based on the distance $u$ from the grid point [S3, unofficial]. The standard Catmull-Rom form uses parameter $a = -0.5$ [S3, unofficial][S4, book].

$$
h(u) = \begin{cases} 
(a+2)|u|^3 - (a+3)|u|^2 + 1 & \text{for } 0 \leq |u| < 1 \\
a|u|^3 - 5a|u|^2 + 8a|u| - 4a & \text{for } 1 \leq |u| \leq 2 \\
0 & \text{for } |u| > 2 
\end{cases}
$$

Substituting $a = -0.5$:

$$
h(u) = \begin{cases} 
1.5|u|^3 - 2.5|u|^2 + 1 & \text{for } 0 \leq |u| < 1 \\
-0.5|u|^3 + 2.5|u|^2 - 4|u| + 2 & \text{for } 1 \leq |u| \leq 2 \\
0 & \text{for } |u| > 2 
\end{cases}
$$

Note: Some sources define the kernel for $x \ge 0$ and use symmetry $h(-x) = h(x)$ [S2, unofficial]. The formula above uses $|u|$ to handle negative offsets directly [G].

**Matrix Form (Alternative):**
The univariate spline $f(x)$ can also be computed using the matrix $M_C$ and local control points $f_{k-1}, f_k, f_{k+1}, f_{k+2}$, where $k = \lfloor x \rfloor$ and $t = x - k$ [S1]:

$$
f(x) = \begin{bmatrix} 1 & t & t^2 & t^3 \end{bmatrix} M_C \begin{bmatrix} f_{k-1} \\ f_k \\ f_{k+1} \\ f_{k+2} \end{bmatrix}
$$

$$
M_C = \frac{1}{2} \begin{bmatrix} 
0 & 2 & 0 & 0 \\ 
-1 & 0 & 1 & 0 \\ 
2 & -5 & 4 & -1 \\ 
-1 & 3 & -3 & 1 
\end{bmatrix}
$$

**3D Interpolation Algorithm:**
The 3D filter is separable: $h(u, v, w) = h(u)h(v)h(w)$ [S3, unofficial][S4, book]. The interpolation is performed via a 3-stage nested loop corresponding to the three separable dimensions [S3, unofficial][S4, book].

1. Determine the integer grid coordinates $(i, j, k)$ such that $i \le x < i+1$, $j \le y < j+1$, $k \le z < k+1$ [G].
2. Identify the 4x4x4 neighborhood of grid points required for the separable convolution [G].
3. Compute the fractional offsets: $u = x - i$, $v = y - j$, $w = z - k$ [G].
4. Compute the 1D kernel weights for each dimension. For the x-dimension, compute weights $w_x[m]$ for $m \in \{-1, 0, 1, 2\}$ corresponding to grid indices $i-1, i, i+1, i+2$. The weight for index $i+m$ is $h(m - u)$ [G].
5. Perform the separable convolution:
   - First, apply the x-kernel to the 4x4x4 block of data to produce a 1x4x4 intermediate array [S3, unofficial][S4, book].
   - Second, apply the y-kernel to the intermediate array to produce a 1x1x4 intermediate array [S3, unofficial][S4, book].
   - Third, apply the z-kernel to the final intermediate array to produce the scalar result [S3, unofficial][S4, book].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def catmull_rom_1d(u, a=-0.5):
    """Computes the 1D Catmull-Rom kernel value for distance u."""
    abs_u = abs(u)
    if abs_u < 1.0:
        return (a + 2) * abs_u**3 - (a + 3) * abs_u**2 + 1
    elif abs_u <= 2.0:
        return a * abs_u**3 - 5 * a * abs_u**2 + 8 * a * abs_u - 4 * a
    return 0.0

def catmull_rom_3d(volume, x, y, z):
    """Interpolates volume data at (x, y, z) using Catmull-Rom splines."""
    ix, iy, iz = int(x), int(y), int(z)
    fx, fy, fz = x - ix, y - iy, z - iz

    # Weights for offsets m in {-1, 0, 1, 2}
    wx = [catmull_rom_1d(m - fx) for m in range(-1, 3)]
    wy = [catmull_rom_1d(m - fy) for m in range(-1, 3)]
    wz = [catmull_rom_1d(m - fz) for m in range(-1, 3)]

    # Stage 1: X convolution -> 4x4 intermediate array over (y, z)
    temp_yz = [[0.0] * 4 for _ in range(4)]
    for dy in range(-1, 3):
        for dz in range(-1, 3):
            acc = 0.0
            for dx in range(-1, 3):
                gx, gy, gz = ix + dx, iy + dy, iz + dz
                if 0 <= gx < volume.shape[0] and 0 <= gy < volume.shape[1] and 0 <= gz < volume.shape[2]:
                    acc += volume[gx, gy, gz] * wx[dx + 1]
            temp_yz[dy + 1][dz + 1] = acc

    # Stage 2: Y convolution -> 4-element array over (z)
    temp_z = [0.0] * 4
    for dz in range(-1, 3):
        acc = 0.0
        for dy in range(-1, 3):
            if 0 <= iy + dy < volume.shape[1] and 0 <= iz + dz < volume.shape[2]:
                acc += temp_yz[dy + 1][dz + 1] * wy[dy + 1]
        temp_z[dz + 1] = acc

    # Stage 3: Z convolution -> scalar result
    result = 0.0
    for dz in range(-1, 3):
        if 0 <= iz + dz < volume.shape[2]:
            result += temp_z[dz + 1] * wz[dz + 1]
    return result
```

**Edge Cases and Pitfalls:**
- **Boundary Conditions:** The kernel extends 2 units in both directions. Accessing data near the volume boundaries requires padding or clamping [G].
- **Derivative Continuity:** While the first derivative is continuous, the second derivative is not [S2, unofficial].
- **Ray Intersection:** Directly solving for ray-isosurface intersection with a general tricubic polynomial results in a ninth-degree polynomial, which is difficult to solve [S1]. To simplify, one can rotate and resample the data so that one family of grid planes is parallel to the image plane, reducing the intersection to a third-degree polynomial [S1].

## Subtopics

### [General Cubic Spline Interpolation](15870-general-cubic-spline-interpolation.md)
A broader family of cubic splines with tunable parameters. Choose when you need to balance between interpolation (Catmull-Rom) and approximation (B-spline) or control ringing vs. blurring.

### [Cubic Interpolation](2438-cubic-interpolation.md)
The parent category. Catmull-Rom is a specific instance of cubic interpolation.

## Operating characteristics
- **Time Complexity:** $O(1)$ per sample, but with a significantly larger constant factor than linear interpolation due to the 64-point neighborhood and cubic calculations [S3, unofficial][S4, book].
- **Memory Complexity:** $O(1)$ auxiliary memory per sample [G].
- **Performance:** Higher filter quality comes at the price of wider spatial extent and larger computational effort compared to linear filters [S3, unofficial][S4, book].
- **Strengths:** $C^1$ continuity eliminates normal discontinuities and "ring patterns" in animations [S1]. It is the only interpolating cubic spline that reconstructs straight lines perfectly [S2, unofficial].
- **Limitations:** Discontinuous second derivative [S2, unofficial]. Wider support (4 points per dimension) increases cache pressure and arithmetic operations compared to linear (2 points) or nearest-neighbor (1 point) [G].
- **When to use:** High-quality visualization, animation, and isosurface rendering where smoothness is critical [S1].
- **When not to use:** Real-time applications with strict performance constraints, or when computational efficiency is prioritized over smoothness [S3, unofficial][S4, book].

## Background
The Catmull-Rom spline is a specific case of the cardinal spline family with parameter $a=-0.5$ [S3, unofficial][S4, book]. It is widely used in volume visualization to provide smooth isosurfaces and reduce artifacts associated with trilinear interpolation [S1].

## Sources
[S1] High-quality rendering of smooth isosurfaces, https://doi.org/10.1002/(sici)1099-1778(199904/06)10:2<79::aid-vis197>3.0.co;2-g, fetched 2026-10-26
[S2] Iso-Surface Volume Rendering : speed and accuracy for medical applications, https://doi.org/10.3990/1.9789036513982, fetched 2026-10-26 (unofficial)
[S3] Overview of Volume Rendering - Stony Brook Computer Science, https://www3.cs.stonybrook.edu/~mueller/papers/volvisOverview.pdf, fetched 2026-10-27 (unofficial)
[S4] PDF Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
