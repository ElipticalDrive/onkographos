# Fast tri-cubic interpolation

Also called: Cubic B-spline filtering, Fast Tricubic B-Spline Filtering, Sigg and Hadwiger method

## Overview
Fast tri-cubic interpolation is a GPU-accelerated reconstruction technique that evaluates a 3D cubic B-spline filter using only eight tri-linear texture fetches, reducing the computational cost of the 64-term convolution sum [S2]. It sets itself apart from naive cubic implementations by exploiting separability and hardwired linear interpolation units to minimize texture fetches [S1, S2].

## How it works
The method reconstructs a continuous signal from discrete voxel samples by evaluating a separable cubic B-spline kernel [S1, S2]. The core optimization reduces the number of required texture lookups by combining the four 1D weights into two linear interpolation operations per axis [S2].

### Inputs and Outputs
*   **Input:** A 3D volume texture containing discrete voxel samples $V_{i,j,k}$ [G].
*   **Input:** A query point $\mathbf{p} = (x, y, z)$ in continuous texture coordinates [G].
*   **Output:** The interpolated scalar value $V(\mathbf{p})$ [G].

### Data Structures
*   **Volume Texture:** 3D texture storing the volume data [G].
*   **Lookup Texture (Optional but recommended):** A 1D floating-point RGBA texture storing pre-computed weight functions $g_k$ and offset functions $h_k$ for the B-spline weights [S2]. If not used, these are computed on the fly [G].

### 1D Cubic B-Spline Weights
For a 1D coordinate $x$, let $i = \lfloor x \rfloor$ and $\alpha = x - i$ where $\alpha \in [0, 1)$ [S1, S2]. The value is a weighted sum of four neighboring samples $f_{i-1}, f_i, f_{i+1}, f_{i+2}$:

$$
f_{\text{cub}}(x) = f_{i-1}w_0(\alpha) + f_iw_1(\alpha) + f_{i+1}w_2(\alpha) + f_{i+2}w_3(\alpha)
$$

The weights are defined as [S1, S2]:

$$
\begin{aligned}
w_0(\alpha) &= \frac{1}{6} (-\alpha^3 + 3\alpha^2 - 3\alpha + 1) \\
w_1(\alpha) &= \frac{1}{6} (3\alpha^3 - 6\alpha^2 + 4) \\
w_2(\alpha) &= \frac{1}{6} (-3\alpha^3 + 3\alpha^2 + 3\alpha + 1) \\
w_3(\alpha) &= \frac{1}{6} \alpha^3
\end{aligned}
$$

### Optimization: Linear Combination of Trilinear Samples
To exploit hardware linear interpolation, the 1D sum is rewritten as a linear combination of two terms, each computed via a single linear interpolation [S1, S2]:

$$
f_{\text{cub}}(x) = g_0(\alpha) \cdot f_{\text{lin},0} + g_1(\alpha) \cdot f_{\text{lin},1}
$$

Where:
*   $f_{\text{lin},0}$ is the linear interpolation between $f_{i-1}$ and $f_i$ [S2].
*   $f_{\text{lin},1}$ is the linear interpolation between $f_{i+1}$ and $f_{i+2}$ [S2].
*   $g_0(\alpha) = w_0(\alpha) + w_1(\alpha)$ [S2].
*   $g_1(\alpha) = w_2(\alpha) + w_3(\alpha)$ [S2].

The linear interpolations are performed at specific offsets derived from the weights [S2]:

$$
\begin{aligned}
f_{\text{lin},0} &= \text{lerp}(f_{i-1}, f_i, \frac{w_1(\alpha)}{w_0(\alpha) + w_1(\alpha)}) \\
f_{\text{lin},1} &= \text{lerp}(f_{i+1}, f_{i+2}, \frac{w_3(\alpha)}{w_2(\alpha) + w_3(\alpha)})
\end{aligned}
$$

Alternatively, using pre-computed offset functions $h_k(\alpha)$ [S2]:

$$
\begin{aligned}
h_0(\alpha) &= 1 - \frac{w_1(\alpha)}{w_0(\alpha) + w_1(\alpha)} \\
h_1(\alpha) &= 1 + \frac{w_3(\alpha)}{w_2(\alpha) + w_3(\alpha)}
\end{aligned}
$$

Thus:
$$
\begin{aligned}
f_{\text{lin},0} &= f_{i - h_0(\alpha)} \quad (\text{conceptually, using hardware linear filtering}) \\
f_{\text{lin},1} &= f_{i+1 + h_1(\alpha)}
\end{aligned}
$$

*Note: In practice, hardware linear filtering computes $\text{lerp}(f_a, f_b, t)$ where $t$ is the fractional part of the coordinate relative to the integer grid [G]. The offset functions $h_k$ effectively shift the sampling coordinate to achieve the correct weighted average [S2].*

### 3D Extension (Tri-Cubic)
A naive tri-cubic filter requires 64 texture fetches ($4 \times 4 \times 4$) [S2]. The fast method requires only 8 tri-linear texture fetches [S2].
The 3D value $V(x,y,z)$ is computed as:

$$
V(x,y,z) = \sum_{k \in \{0,1\}} \sum_{j \in \{0,1\}} \sum_{i \in \{0,1\}} G_i(x) G_j(y) G_k(z) \cdot \text{TriLerp}(P_{ijk})
$$

Where $G_0 = g_0, G_1 = g_1$ for each axis, and $P_{ijk}$ are the 8 corner points of the voxel containing the query point, shifted by the respective $h$ offsets [S2].

### Pseudocode
The following pseudocode implements the 1D fast cubic B-spline interpolation [S1, S2]. The 3D case is a separable application of this logic [S2].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def cubic_b_spline_weights(alpha):
    alpha2 = alpha * alpha
    alpha3 = alpha2 * alpha
    w0 = (-alpha3 + 3 * alpha2 - 3 * alpha + 1) / 6.0
    w1 = (3 * alpha3 - 6 * alpha2 + 4) / 6.0
    w2 = (-3 * alpha3 + 3 * alpha2 + 3 * alpha + 1) / 6.0
    w3 = alpha3 / 6.0
    return w0, w1, w2, w3

def fast_cubic_1d(f_i_minus_1, f_i, f_i_plus_1, f_i_plus_2, alpha):
    w0, w1, w2, w3 = cubic_b_spline_weights(alpha)
    g0 = w0 + w1
    g1 = w2 + w3
    t0 = w1 / g0 if g0 != 0 else 0.0
    t1 = w3 / g1 if g1 != 0 else 0.0
    lin_0 = f_i_minus_1 * (1.0 - t0) + f_i * t0
    lin_1 = f_i_plus_1 * (1.0 - t1) + f_i_plus_2 * t1
    return g0 * lin_0 + g1 * lin_1

def fast_tricubic_3d(volume, x, y, z):
    ix = int(x)
    iy = int(y)
    iz = int(z)
    alpha_x = x - ix
    alpha_y = y - iy
    alpha_z = z - iz
    w0x, w1x, w2x, w3x = cubic_b_spline_weights(alpha_x)
    w0y, w1y, w2y, w3y = cubic_b_spline_weights(alpha_y)
    w0z, w1z, w2z, w3z = cubic_b_spline_weights(alpha_z)
    g0x = w0x + w1x; g1x = w2x + w3x
    g0y = w0y + w1y; g1y = w2y + w3y
    g0z = w0z + w1z; g1z = w2z + w3z
    t0x = w1x / g0x if g0x != 0 else 0.0
    t1x = w3x / g1x if g1x != 0 else 0.0
    t0y = w1y / g0y if g0y != 0 else 0.0
    t1y = w3y / g1y if g1y != 0 else 0.0
    t0z = w1z / g0z if g0z != 0 else 0.0
    t1z = w3z / g1z if g1z != 0 else 0.0
    cx0 = ix - 1.0 + t0x
    cx1 = ix + 1.0 + t1x
    cy0 = iy - 1.0 + t0y
    cy1 = iy + 1.0 + t1y
    cz0 = iz - 1.0 + t0z
    cz1 = iz + 1.0 + t1z
    v000 = volume.sample(cx0, cy0, cz0)
    v001 = volume.sample(cx0, cy0, cz1)
    v010 = volume.sample(cx0, cy1, cz0)
    v011 = volume.sample(cx0, cy1, cz1)
    v100 = volume.sample(cx1, cy0, cz0)
    v101 = volume.sample(cx1, cy0, cz1)
    v110 = volume.sample(cx1, cy1, cz0)
    v111 = volume.sample(cx1, cy1, cz1)
    return (g0x*g0y*g0z*v000 + g0x*g0y*g1z*v001 + g0x*g1y*g0z*v010 + g0x*g1y*g1z*v011 +
            g1x*g0y*g0z*v100 + g1x*g0y*g1z*v101 + g1x*g1y*g0z*v110 + g1x*g1y*g1z*v111)
```

### Parameters
*   **Kernel Width:** 4 samples [S4, unofficial].
*   **Texture Format:** 1D floating-point RGBA texture for storing kernel tiles if using the pre-filtered or FVR approach [S3, S4, unofficial].

### Edge Cases and Pitfalls
*   **Hardware Precision:** Current hardware (at the time of the sources) does not support blending with floating-point precision in a single pass for intermediate sums [S3, S4, unofficial]. This necessitates a separate blending pass when using the multi-pass kernel tile approach [S3, S4, unofficial].
*   **Fragment Program Length:** ATI GPUs have fragment program length limits, requiring the filtering to be divided into four passes [S3, S4, unofficial]. NVIDIA GPUs support longer programs, allowing the multi-pass approach to be folded into a single pass [S3, S4, unofficial].
*   **Boundary Conditions:** The kernel support extends 2 voxels beyond the query point. Boundary checks are required to handle queries near the volume edges [G].
*   **Division by Zero:** The calculation of $t_0$ and $t_1$ involves division by $g_0$ and $g_1$. While B-spline weights are non-negative and sum to 1, $g_0$ or $g_1$ could theoretically be zero if the weights are zero, though this is rare within the support [G]. Guard against this.

## Subtopics

### [Adaptive Filter Size for Rendering Time Reduction](861-adaptive-filter-size-for-rendering-time-reduction.md)
Reduces rendering time by adaptively selecting smaller filters for low-energy frequencies. Builds on Fast tri-cubic interpolation by optimizing convolution cost during slice extraction.

### [Cubic Interpolation (Mitchell-Netravali)](2073-cubic-interpolation-mitchell-netravali.md)
A tunable cubic filter family offering a trade-off between smoothing and postaliasing. Unlike the fixed B-spline, it allows parameter adjustment.

### [Prefiltered Reconstruction](11114-prefiltered-reconstruction.md)
Applies a discrete deconvolution prefilter before the cubic B-spline postfilter to correct oversmoothing and improve pass-band behavior.

### [Unprefiltered Cubic B-Spline Reconstruction](11120-unprefiltered-cubic-b-spline-reconstruction.md)
The standard approximating cubic B-spline without prefiltering. It smooths the data and is suitable for noisy signals.

## Operating characteristics
*   **Time Complexity:** $O(1)$ per sample, with a constant factor significantly lower than naive cubic interpolation (8 fetches vs 64) [S2].
*   **Memory Complexity:** $O(1)$ additional memory for weights [G].
*   **Performance:** The method leverages hardwired linear interpolation hardware, making it very fast on GPUs [S1, S2].
*   **Strengths:** High continuity ($C^2$), good frequency response, minimal texture fetches.
*   **Limitations:** Requires floating-point texture support for high precision [S4, unofficial]. Hardware-dependent implementation details (multi-pass vs single-pass) [S3, S4, unofficial].
*   **When to use:** When high-quality reconstruction is needed and GPU performance is critical [G].
*   **When not to use:** When nearest-neighbor speed is required, or when the hardware does not support the necessary floating-point operations [G].

## Background
The method was published by Sigg and Hadwiger in 2005 [S2]. It is based on the principle of exploiting the separability of tensor-product B-splines and the hardwired linear interpolation units of GPUs [S1, S2].

## Sources
[S1] One Step Further Beyond Trilinear Interpolation and Central Differences: Triquadratic Reconstruction and its Analytic Derivatives at the Cost of One Additional Texture Fetch, https://doi.org/10.1111/cgf.14753, fetched 2026-11-05
[S2] PDF Real-Time Ray-Casting and Advanced Shading of Discrete Isosurfaces, https://cgl.ethz.ch/people/archive/siggc/publications/eg05.pdf, fetched 2026-10-26
[S3] PDF GPU-based Frequency Domain Volume Rendering - TU Wien, https://www.cg.tuwien.ac.at/research/publications/2004/Viola-2004-GPU/Viola-2004-GPU-Paper.pdf, fetched 2026-10-27 (unofficial)
[S4] PDF Hardware-Accelerated Frequency Domain Volume Rendering, https://www.cg.tuwien.ac.at/research/publications/2004/viola-2004-har2/viola-2004-har2-Paper.pdf, fetched 2026-10-27 (unofficial)
[S5] SRaimondi/VolumeRender, https://github.com/SRaimondi/VolumeRender, fetched 2026-10-27 (unofficial)
