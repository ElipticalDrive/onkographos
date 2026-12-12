# Cubic Interpolation

Also called: 3D Cubic Interpolation

## Overview
Cubic interpolation is a higher-order polynomial resampling technique used in volume rendering to approximate scalar field values at arbitrary positions, providing smoother results than linear interpolation by utilizing more neighboring samples [S1, unofficial][S2, unofficial][S3, unofficial]. It sets itself apart from its parent [Cubic Interpolation (Mitchell-Netravali)](2073-cubic-interpolation-mitchell-netravali.md) by representing the specific implementation of tri-cubic filtering (using 64 voxels) often employed in direct volume ray casting and isosurface extraction, distinct from the parameterized cardinal spline family [S2, unofficial][S6, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A 3D scalar volume texture $V$ with dimensions $R_x \times R_y \times R_z$, and a query position $\mathbf{p} = (x, y, z)$ in voxel space [G].
- Output: A single interpolated scalar value $V(\mathbf{p})$ [G].

**Data Structures:**
- The volume is stored as a 3D array of floating-point values [G].
- For hardware-accelerated variants (On-the-fly), the volume is stored in a texture object supporting tri-linear filtering [G].

**Number of Samples:**
- In 3D, cubic interpolation requires sampling $2^4 = 64$ voxels [S1, unofficial][S2, unofficial]. This corresponds to a $4 \times 4 \times 4$ grid of neighbors centered on the query point [G].

**Method: On-the-fly Tri-cubic Filtering** [S6, unofficial]
This method leverages embedded bi-linear texture filtering to calculate tri-cubic values efficiently [S6, unofficial].

1. **Bi-cubic Calculation via Bi-linear Filtering:** To calculate a bi-cubic interpolated value, only four bi-linear samplings are required [S6, unofficial]. This exploits the hardware's ability to perform tri-linear filtering to approximate the cubic kernel's effect [S6, unofficial].
2. **Tri-cubic Sampling:** A single tri-cubic sampling is performed by making 8 basic tri-linear samplings from the same dataset [S6, unofficial]. These 8 samplings effectively calculate the data value determined by the 64 nearest voxels [S2, unofficial][S6, unofficial].

**Pseudocode (Conceptual Implementation of 64-Point Tri-Cubic):**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def cubic_interpolation(volume, pos, dims):
    """
    volume: 3D array of floats
    pos: (x, y, z) float coordinates in voxel space
    dims: (Rx, Ry, Rz) integer dimensions
    """
    x, y, z = pos
    ix, iy, iz = int(x), int(y), int(z)
    frac_x = x - ix
    frac_y = y - iy
    frac_z = z - iz

    # 1. Determine the 4x4x4 grid of indices surrounding the query point
    samples = []
    for dx in range(-1, 3):
        for dy in range(-1, 3):
            for dz in range(-1, 3):
                sx = ix + dx
                sy = iy + dy
                sz = iz + dz
                # Clamp coordinates to volume boundaries [G]
                sx = max(0, min(sx, dims[0] - 1))
                sy = max(0, min(sy, dims[1] - 1))
                sz = max(0, min(sz, dims[2] - 1))
                samples.append(volume[sx, sy, sz])

    # 2. Apply the tri-cubic kernel weights
    result = 0.0
    idx = 0
    for dx in range(-1, 3):
        for dy in range(-1, 3):
            for dz in range(-1, 3):
                wx = cubic_weight(dx, frac_x)
                wy = cubic_weight(dy, frac_y)
                wz = cubic_weight(dz, frac_z)
                result += samples[idx] * wx * wy * wz
                idx += 1
    return result

def cubic_weight(offset, frac):
    """
    Standard Catmull-Rom cubic weight function [G].
    Computes the interpolation weight for a given integer offset and fractional distance.
    """
    t = frac
    if offset == -1:
        return -0.5 * t**3 + t**2 - 0.5 * t
    elif offset == 0:
        return 1.5 * t**3 - 2.5 * t**2 + 1.0
    elif offset == 1:
        return -1.5 * t**3 + 2.0 * t**2 + 0.5 * t
    elif offset == 2:
        return 0.5 * t**3 - 0.5 * t**2
    return 0.0
```

**Pseudocode: Quasi-Cubic Sampling (Hardware Approximation)** [S5, unofficial]
This technique applies a quasi-cubic filter kernel to 3D volume textures to reduce aliasing [S5, unofficial].

1. Scale the normalized texture coordinate $u$ by the volume dimension $R$ and add 0.5 to center the texels:
   $$U_{scaled} = u \times R + 0.5$$
2. Extract the fractional part $F = \text{fract}(U_{scaled})$ and the integer part [S5, unofficial]. Apply the quasi-cubic kernel to the fractional part:
   $$U_{filtered} = \lfloor U_{scaled} \rfloor + F \times F \times (3.0 - 2.0 \times F)$$
3. Sample the volume texture using the filtered coordinate normalized back to $[0, 1]$:
   $$sample = \text{texture}(volume, (U_{filtered} - 0.5) / R)$$

**Edge Cases and Pitfalls:**
- **Boundary Conditions:** Sampling 64 voxels requires handling boundaries where neighbors fall outside the volume. Common strategies include clamping, wrapping, or extrapolation [G].
- **Computational Cost:** The method is considerably high in computational cost compared to linear interpolation [S3, unofficial].

## Subtopics

### [Catmull-Rom Interpolation](13562-catmull-rom-interpolation.md)
Catmull-Rom interpolation is a $C^1$-continuous cubic interpolation scheme that replaces piecewise-trilinear interpolation to eliminate normal discontinuities and visual artifacts like "ring patterns" in animations. It is the unique interpolating cubic-spline function capable of reconstructing a straight line accurately, defined by parameters $B=0$ and $C=1/2$ in the cardinal spline family[unofficial]. It is chosen when smooth gradients and continuous surface normals are required, accepting the trade-off of wider spatial extent and higher computational cost compared to linear filters[book].

### [General Cubic Spline Interpolation](15870-general-cubic-spline-interpolation.md)
The general cubic spline interpolation family defines a class of symmetric, piecewise third-order polynomial reconstruction filters parameterized by $B$ and $C$. It reconstructs constant values correctly for all parameter values, but does not guarantee interpolation or linear reconstruction without specific constraints.

### Quasi-Cubic Sampling
A texture sampling technique that applies a quasi-cubic filter kernel to 3D volume textures to reduce aliasing and improve interpolation quality compared to standard linear/trilinear filtering [S5, unofficial]. It approximates cubic filtering by scaling texture coordinates and applying a polynomial correction to the fractional part before sampling [S5, unofficial].

### On-the-fly Tri-cubic Filtering
An interpolation method using tri-cubic filtering to improve visualization quality over tri-linear filtering, calculated on-the-fly during ray casting [S6, unofficial]. It calculates bi-cubic interpolated values using only four samplings by leveraging embedded bi-linear texture filtering, and performs a single tri-cubic sampling by making 8 basic tri-linear samplings, effectively calculating the data value determined by 64 nearest voxels [S6, unofficial]. High computational cost limits interactive performance (>20-30 fps) to small datasets ($\le 256^3$ voxels) or simple techniques (DVR, opaque iso-surface) [S6, unofficial].

### WENO Interpolation
A high-order polynomial reconstruction method for solving hyperbolic and convection-diffusion equations, achieving high-order accuracy in smooth regions and better representation of sharp gradients [S7]. For an edge $E_i$ where isovalue $k$ lies between $f_i$ and $f_{i+1}$, it constructs a high-order polynomial $p_i(x)$ to approximate the function [S7]. The final interpolant is a convex combination of third-order polynomials:
$$p_i(x) = w_1 p^{(1)}(x) + w_2 p^{(2)}(x) + w_3 p^{(3)}(x)$$
where $w_1, w_2, w_3$ are nonlinear weights summing to 1 [S7]. Smoothness indicators $\beta_j$ are calculated as:
$$\beta_1 = \frac{13}{12}(f_{i-2} - 2f_{i-1} + f_i)^2 + \frac{1}{4}(f_{i-2} - 4f_{i-1} + 3f_i)^2$$
$$\beta_2 = \frac{13}{12}(f_{i-1} - 2f_i + f_{i+1})^2 + \frac{1}{4}(f_{i-1} - f_{i+1})^2$$
$$\beta_3 = \frac{13}{12}(f_i - 2f_{i+1} + f_{i+2})^2 + \frac{1}{4}(3f_i - 4f_{i+1} + f_{i+2})^2$$
Nonlinear weights are $w_j = \alpha_j / (\alpha_1 + \alpha_2 + \alpha_3)$, where $\alpha_j = \gamma_j / (\epsilon + \beta_j)^2$, with constants $\gamma_1=1/10, \gamma_2=3/5, \gamma_3=3/10$ [S7]. The parameter $\epsilon$ is typically $10^{-6}$ [S7]. Solving $p_i(x) = k$ is a root-finding problem for a cubic polynomial, solved using the cubic formula, selecting the median solution if multiple valid roots exist [S7].

## Operating characteristics
- **Time Complexity:** Considerably high computational costs [S3, unofficial]. In 3D, it requires two more multiplications per dimension compared to linear interpolation, leading to a considerable amount of instructions [S3, unofficial].
- **Memory/Access:** Requires sampling 64 voxels ($2^4$) in 3D, compared to 8 for trilinear [S1, unofficial][S2, unofficial].
- **Performance Impact:** Increases total surface extraction time by about 3% compared to linear methods in some implementations [S4]. On-the-fly tri-cubic filtering is costly; interactive performance (>20-30 fps) is only guaranteed for small datasets ($\le 256^3$ voxels) or simple rendering techniques [S6, unofficial].
- **Quality:** Produces smoother results than linear interpolation, reducing high-frequency leakage artifacts and "wood-like" artifacts [S1, unofficial][S2, unofficial][S6, unofficial].
- **When to Use:** When smooth gradients and continuous surface normals are required, and computational resources allow for the higher cost [S3, unofficial].
- **When Not to Use:** For large datasets or real-time applications requiring high frame rates where linear interpolation provides sufficient quality [S3, unofficial].

## Background
Cubic interpolation in volume rendering originated as a higher-order alternative to linear methods to improve image quality [S1, unofficial]. It is closely related to the Catmull-Rom interpolant, which corresponds to the standard cubic interpolant when using finite differences for gradients [S4]. The method has been applied in various visualization contexts, including direct volume rendering (DVR) and isosurface extraction, to mitigate artifacts associated with lower-order interpolation [S6, unofficial][S7].

## Sources
[S1] Volume Rendering Based On 3D Voxel Grids, https://scratchapixel.com/lessons/3d-basic-rendering/volume-rendering-for-developers/volume-rendering-voxel-grids.html, fetched 2026-10-24 (unofficial)
[S2] GPU-based Compressive Volume Rendering, https://doi.org/10.11575/prism/5366, fetched 2026-10-26 (unofficial)
[S3] Real-Time Mono- and Multi-Volume Rendering of Large Medical Datasets on Standard PC Hardware, https://doi.org/10.2312/diss.20058170, fetched 2026-10-26 (unofficial)
[S4] Accurate Isosurface Interpolation with Hermite Data, https://ieeexplore.ieee.org/document/7335492/, fetched 2026-11-05
[S5] terier/vpt, https://github.com/terier/vpt, fetched 2026-10-26 (unofficial)
[S6] GENERAL IMPLEMENTATION ASPECTS OF THE GPU- ..., http://sv-journal.org/2011-1/02/, fetched 2026-10-30 (unofficial)
[S7] Estimation and Visualization of Isosurface Uncertainty from Linear and High-Order Interpolation Methods, https://arxiv.org/abs/2409.00043v1, fetched 2026-10-26
