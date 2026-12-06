# Fast tri-cubic interpolation

Also called: Cubic B-spline filtering, Fast Tricubic B-Spline Filtering, Sigg and Hadwiger method

## Overview
Fast tri-cubic interpolation is a GPU-accelerated reconstruction technique that evaluates a 3D cubic B-spline filter using only eight tri-linear texture fetches, significantly reducing the computational cost compared to the standard 64-tap convolution [S2]. It sets itself apart from naive cubic resampling by exploiting the separability of tensor-product B-splines and hardwired linear interpolation hardware to minimize memory bandwidth and instruction count [S1, S2].

## How it works
**Inputs and Outputs:**
- Input: A 3D volume texture $V$ containing discrete voxel samples, and a query position $\mathbf{p} = (x, y, z)$ in texture coordinates [S2].
- Output: The interpolated scalar value $V(\mathbf{p})$ [S2].

**Data Structures:**
1.  **Volume Texture:** A 3D texture storing the input data [S2].
2.  **Kernel Lookup Texture:** A 1D floating-point RGBA texture storing discretized kernel tiles for width-four kernels, where each channel (R, G, B, A) stores one kernel tile [S3, S4, unofficial]. For the fast evaluation method, the weight functions $g_i$ and offset functions $h_i$ are pre-computed and stored in a lookup texture [S2].
    -   Format: 1D texture, floating-point precision (e.g., `GL_RGBA32F`) [S3, S4, unofficial].
    -   Layout: Each channel stores one component of the weight/offset functions or kernel tile [S2][S3, S4, unofficial].
    -   Size: Not given in the sources.

**Parameters:**
-   Kernel width: 4 samples [S4, unofficial].

**Method Steps:**

1.  **Coordinate Decomposition:**
    For each axis $k \in \{x, y, z\}$, decompose the query coordinate $p_k$ into its integer part $i_k = \lfloor p_k \rfloor$ and fractional part $\alpha_k = p_k - i_k$, where $\alpha_k \in [0, 1)$ [S1, S2].

2.  **Weight Computation:**
    Compute the four cubic B-spline basis weights $w_0(\alpha_k), w_1(\alpha_k), w_2(\alpha_k), w_3(\alpha_k)$ [S1, S2]:
    $$
    \begin{aligned}
    w_0(\alpha) &= \frac{1}{6} (-\alpha^3 + 3\alpha^2 - 3\alpha + 1) \\
    w_1(\alpha) &= \frac{1}{6} (3\alpha^3 - 6\alpha^2 + 4) \\
    w_2(\alpha) &= \frac{1}{6} (-3\alpha^3 + 3\alpha^2 + 3\alpha + 1) \\
    w_3(\alpha) &= \frac{1}{6} \alpha^3
    \end{aligned}
    $$

3.  **Pre-computed Function Evaluation:**
    Compute the combined weight and offset functions $g_0(\alpha_k), h_0(\alpha_k), g_1(\alpha_k), h_1(\alpha_k)$ [S2]:
    $$
    \begin{aligned}
    g_0(\alpha) &= w_0(\alpha) + w_1(\alpha) \\
    h_0(\alpha) &= 1 - \frac{w_1(\alpha)}{w_0(\alpha) + w_1(\alpha)} \\
    g_1(\alpha) &= w_2(\alpha) + w_3(\alpha) \\
    h_1(\alpha) &= 1 + \frac{w_3(\alpha)}{w_2(\alpha) + w_3(\alpha)}
    \end{aligned}
    $$

4.  **1D Reconstruction via Linear Interpolation:**
    Evaluate the 1D filter using two hardware linear interpolations instead of four independent texel fetches [S1, S2]:
    $$
    f_{1D}(p_k) = g_0(\alpha_k) \cdot \text{LinearTex}(V, i_k - h_0(\alpha_k)) + g_1(\alpha_k) \cdot \text{LinearTex}(V, i_k + h_1(\alpha_k))
    $$
    Here, $\text{LinearTex}$ denotes a hardware-accelerated linear interpolation between the two nearest texels along the query axis [S2].

5.  **3D Extension:**
    Leverage the separability of tensor-product B-splines to evaluate the full tri-cubic filter with 64 summands using just eight tri-linear texture fetches [S2]. The 3D value is computed as a weighted sum of eight tri-linear texture fetches, where each fetch corresponds to a combination of the two 1D interpolation points per axis [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def fast_tri_cubic_interpolation(volume, p_x, p_y, p_z):
    # 1. Coordinate decomposition
    i_x, alpha_x = floor(p_x), p_x - floor(p_x)
    i_y, alpha_y = floor(p_y), p_y - floor(p_y)
    i_z, alpha_z = floor(p_z), p_z - floor(p_z)

    # 2. Compute cubic B-spline weights for each axis
    def cubic_weights(alpha):
        a2, a3 = alpha * alpha, alpha * alpha * alpha
        w0 = (-a3 + 3 * a2 - 3 * alpha + 1) / 6.0
        w1 = (3 * a3 - 6 * a2 + 4) / 6.0
        w2 = (-3 * a3 + 3 * a2 + 3 * alpha + 1) / 6.0
        w3 = a3 / 6.0
        return w0, w1, w2, w3

    w0x, w1x, w2x, w3x = cubic_weights(alpha_x)
    w0y, w1y, w2y, w3y = cubic_weights(alpha_y)
    w0z, w1z, w2z, w3z = cubic_weights(alpha_z)

    # 3. Compute g and h functions
    def compute_gh(w0, w1, w2, w3):
        g0 = w0 + w1
        h0 = 1.0 - w1 / (w0 + w1)
        g1 = w2 + w3
        h1 = 1.0 + w3 / (w2 + w3)
        return g0, h0, g1, h1

    g0x, h0x, g1x, h1x = compute_gh(w0x, w1x, w2x, w3x)
    g0y, h0y, g1y, h1y = compute_gh(w0y, w1y, w2y, w3y)
    g0z, h0z, g1z, h1z = compute_gh(w0z, w1z, w2z, w3z)

    # 4. Standard tri-linear interpolation helper
    def lerp(a, b, t):
        return a + t * (b - a)

    def tri_linear(tex, x, y, z):
        ix, fx = floor(x), x - floor(x)
        iy, fy = floor(y), y - floor(y)
        iz, fz = floor(z), z - floor(z)
        # Fetch 8 surrounding voxels (assuming valid bounds)
        v000 = tex[ix, iy, iz]
        v100 = tex[ix+1, iy, iz]
        v010 = tex[ix, iy+1, iz]
        v110 = tex[ix+1, iy+1, iz]
        v001 = tex[ix, iy, iz+1]
        v101 = tex[ix+1, iy, iz+1]
        v011 = tex[ix, iy+1, iz+1]
        v111 = tex[ix+1, iy+1, iz+1]
        c00 = lerp(v000, v100, fx)
        c10 = lerp(v010, v110, fx)
        c01 = lerp(v001, v101, fx)
        c11 = lerp(v011, v111, fx)
        c0 = lerp(c00, c10, fy)
        c1 = lerp(c01, c11, fy)
        return lerp(c0, c1, fz)

    # 5. Compute the 8 fetch coordinates and weights
    offsets_x = [-h0x, h1x]
    weights_x = [g0x, g1x]
    offsets_y = [-h0y, h1y]
    weights_y = [g0y, g1y]
    offsets_z = [-h0z, h1z]
    weights_z = [g0z, g1z]

    result = 0.0
    for ox, wx in zip(offsets_x, weights_x):
        for oy, wy in zip(offsets_y, weights_y):
            for oz, wz in zip(offsets_z, weights_z):
                coord_x = i_x + ox
                coord_y = i_y + oy
                coord_z = i_z + oz
                val = tri_linear(volume, coord_x, coord_y, coord_z)
                result += wx * wy * wz * val

    return result
```

**Edge Cases and Pitfalls:**
-   **Hardware Precision:** Current hardware does not support blending with floating-point precision in intermediate passes. If a multi-pass approach is used, intermediate sums must be stored and summed in a separate pass [S3, S4, unofficial].
-   **Fragment Program Length:** ATI GPUs have fragment program length limits, requiring a multi-pass approach (4 passes for the kernel tiles). NVIDIA supports longer fragment programs, allowing the multi-pass approach to be folded into a single pass [S4, unofficial].
-   **Boundary Conditions:** The method assumes periodic weights or appropriate boundary handling for the volume texture. The weights are periodic in the sample positions [S2].

## Subtopics

### [Adaptive Filter Size for Rendering Time Reduction](861-adaptive-filter-size-for-rendering-time-reduction.md)
Adaptive Filter Size for Rendering Time Reduction is a technique to reduce rendering time by adaptively selecting smaller interpolation filters for low-energy frequency components, maintaining image quality within a user-defined tolerance. It sets itself apart from standard interpolation schemes by dynamically switching between a high-quality large filter and a low-cost small filter based on the spectral energy of the input data, rather than using a fixed kernel for all samples. This method is specifically designed for frequency-domain volume rendering, building on [Fast tri-cubic interpolation](848-fast-tri-cubic-interpolation.md) by optimizing the convolution cost during slice extraction.

### [Cubic Interpolation (Mitchell-Netravali)](2073-cubic-interpolation-mitchell-netravali.md)
The Mitchell-Netravali filter is a family of cubic reconstruction filters parameterized by $B$ and $C$, designed to provide $C^0$ and $C^1$ continuity to prevent high-frequency leakage artifacts during volume rendering. It distinguishes itself from its siblings by offering a tunable trade-off between smoothing and postaliasing, allowing the user to minimize specific artifacts like blurring, ringing, or near-sample-frequency ripple. Unlike the fixed behavior of B-splines or Catmull-Rom splines, this family allows interpolation along specific lines in parameter space (e.g., $2C + B = 1$) to achieve negligible near-sample-frequency ripple.

### [Prefiltered Reconstruction](11114-prefiltered-reconstruction.md)
Prefiltered Reconstruction is a volume rendering technique that improves the approximation order of non-interpolating filters, such as the cubic B-spline, by convolving input samples with a discrete prefilter before applying the continuous reconstruction kernel. It solves the problem of severe oversmoothing inherent in standard approximating filters, which can disconnect fine anatomical structures like blood vessels in CT scans. Unlike standard cubic B-spline interpolation, which acts as a low-pass filter that blurs high-frequency details, this method allows the cubic B-spline to act as an interpolator with $C^2$ continuity and 4th-order approximation accuracy (4-EF).

### [Unprefiltered Cubic B-Spline Reconstruction](11120-unprefiltered-cubic-b-spline-reconstruction.md)
Unprefiltered Cubic B-Spline Reconstruction is an approximating reconstruction filter used in volume rendering to reconstruct a continuous signal from discrete voxel samples without prior prefiltering. It is classified as a 2-EF (Error Function of order 2) reconstruction, meaning it is quasi-interpolating of order 2. Unlike interpolating methods such as [Cubic Interpolation (Mitchell-Netravali)](2073-cubic-interpolation-mitchell-netravali.md), it does not pass through the original sample values; instead, it smooths the data, making it particularly suitable for reconstructing signals corrupted by noise rather than for high-fidelity detail reconstruction.

## Operating characteristics
-   **Time Complexity:** $O(1)$ per sample, requiring exactly 8 tri-linear texture fetches and 8 multiplications/additions, compared to 64 fetches for naive tri-cubic interpolation [S2].
-   **Memory Complexity:** Requires a 1D lookup texture for kernel tiles (width 4, RGBA format) or pre-computed $g_i, h_i$ functions, which is small and fits in cache [S2][S3, S4, unofficial].
-   **Measured Performance:** Significantly faster than naive cubic interpolation on GPUs due to reduced texture fetch instructions and exploitation of hardwired linear interpolation hardware [S1, S2].
-   **Strengths:** High-quality reconstruction ($C^2$ continuity), efficient GPU implementation, reduced aliasing compared to trilinear interpolation [S1, S2].
-   **Limitations:** Requires pre-computation of weights. Hardware limitations (fragment program length, floating-point blending) may necessitate multi-pass approaches on some GPUs [S3, S4, unofficial].
-   **When to use:** When high-quality volume rendering is required and GPU performance is a bottleneck for cubic interpolation [S1, S2].
-   **When not to use:** When memory bandwidth is extremely limited and the overhead of the lookup texture is prohibitive, or when lower-quality but faster trilinear interpolation is sufficient [S1, S2].

## Background
The method was published by Sigg and Hadwiger in 2005 [S2]. It is based on the separability of tensor-product B-splines and the ability of GPU texture units to perform linear interpolation in hardware [S1, S2]. The technique was further adapted for frequency-domain volume rendering by Hadwiger et al. [2002] and Viola et al. [S3, S4, unofficial].

## Sources
[S1] One Step Further Beyond Trilinear Interpolation and Central Differences: Triquadratic Reconstruction and its Analytic Derivatives at the Cost of One Additional Texture Fetch, https://doi.org/10.1111/cgf.14753, fetched 2026-11-05
[S2] PDF Real-Time Ray-Casting and Advanced Shading of Discrete Isosurfaces, https://cgl.ethz.ch/people/archive/siggc/publications/eg05.pdf, fetched 2026-10-26
[S3] PDF GPU-based Frequency Domain Volume Rendering - TU Wien, https://www.cg.tuwien.ac.at/research/publications/2004/Viola-2004-GPU/Viola-2004-GPU-Paper.pdf, fetched 2026-10-27 (unofficial)
[S4] PDF Hardware-Accelerated Frequency Domain Volume Rendering, https://www.cg.tuwien.ac.at/research/publications/2004/viola-2004-har2/viola-2004-har2-Paper.pdf, fetched 2026-10-27 (unofficial)
[S5] SRaimondi/VolumeRender, https://github.com/SRaimondi/VolumeRender, fetched 2026-10-27 (unofficial)
