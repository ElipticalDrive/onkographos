# Pre-filtered Cubic B-spline Interpolation
Also called: Pre-filtered B-spline Interpolation

## Overview
Pre-filtered Cubic B-spline Interpolation is a volume rendering technique that improves reconstruction accuracy over standard trilinear interpolation by applying a pre-filtering step to the voxel data, followed by on-the-fly cubic B-spline evaluation during ray casting [S1, unofficial]. It avoids the large memory footprint of storing pre-computed higher-order reconstruction coefficients [S1, unofficial]. Unlike [Standard Ray Casting](12643-standard-ray-casting.md) which relies on trilinear interpolation, this method provides more accurate interpolations at the cost of increased computational complexity per sample [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A scalar volume grid $V$ of size $D_x \times D_y \times D_z$ containing voxel values [G].
*   **Output:** A rendered image where each pixel color is computed via ray casting using pre-filtered cubic B-spline interpolation for value retrieval [S1, unofficial].

**Data Structures:**
*   The input volume $V$ is stored as a 3D array of floating-point values [G].
*   No additional storage structures are required for interpolation coefficients; the pre-filtering is applied directly to the input data [S1, unofficial].

**Pre-processing:**
*   Before ray casting begins, the voxel data undergoes a pre-filtering step [S1, unofficial].
*   The pre-filtering inverts the smoothing effect of the cubic B-spline basis function [G].

**Ray Casting and Interpolation:**
1.  **Ray Definition:** Define ray $r(t) = \mathbf{o} + t\mathbf{d}$ and determine $t_{near}, t_{far}$ [G].
2.  **Sampling:** Discretize the ray into $N$ steps with step size $\Delta t$. For each step $i$, compute position $\mathbf{p}_i = r(t_{near} + i \Delta t)$ [G].
3.  **B-spline Evaluation:**
    *   Identify the $4 \times 4 \times 4 = 64$ surrounding voxels in the grid that enclose $\mathbf{p}_i$. Let the grid coordinates be $(i_x, i_y, i_z)$ such that $\mathbf{p}_i$ lies within the cell defined by these indices [G].
    *   Compute the fractional offsets $(\delta_x, \delta_y, \delta_z)$ within the cell, where $\delta \in [0, 1)$ [G].
    *   Retrieve the 64 pre-filtered voxel values $v_{ijk}$ for $i,j,k \in \{0, 1, 2, 3\}$ relative to the cell corner [G].
    *   Compute the interpolated value $V(\mathbf{p}_i)$ using the tensor product of cubic B-spline basis functions $B(\cdot)$:
        $$
        V(\mathbf{p}_i) = \sum_{k=0}^{3} \sum_{j=0}^{3} \sum_{l=0}^{3} v_{ijk} \cdot B(\delta_x - (i-1)) \cdot B(\delta_y - (j-1)) \cdot B(\delta_z - (k-1))
        $$
        where the cubic B-spline basis function $B(x)$ is defined as:
        $$
        B(x) = \begin{cases} 
        \frac{2}{3} - |x|^2 + \frac{1}{2}|x|^3 & 0 \le |x| < 1 \\
        \frac{4}{3} - 2|x| + |x|^2 - \frac{1}{6}|x|^3 & 1 \le |x| < 2 \\
        0 & \text{otherwise}
        \end{cases}
        $$
4.  **Classification:** Map $V(\mathbf{p}_i)$ to color $\mathbf{c}_i$ and opacity $\alpha_i$ using a transfer function [G].
5.  **Compositing:** Accumulate $\mathbf{c}_i$ and $\alpha_i$ using front-to-back compositing [G].

**Parameters:**
*   **B-spline Order:** Cubic (order 3).
*   **Pre-filter:** Pre-filtering step applied to voxel values [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** The pre-filtering step can amplify noise if the volume data is noisy, as deconvolution is an ill-posed problem. Regularization may be required [G].
*   **Boundaries:** B-spline interpolation requires data outside the grid boundaries for samples near the edges. Boundary conditions (e.g., clamping, mirroring, or zero-padding) must be defined [G].
*   **Performance:** The method is computationally more expensive than trilinear interpolation due to the pre-filtering step and the evaluation of cubic basis functions [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def prefilter_volume(V):
    """Applies a pre-filtering step to volume V via separable convolution [G]."""
    # The exact pre-filter kernel coefficients are not specified in the sources [S1, unofficial].
    # A standard separable 3D convolution inverts the cubic B-spline smoothing effect.
    V_filtered = V.copy()
    kernel = [0.25, 0.5, 0.25] # Placeholder for deconvolution kernel [G]
    for axis in range(3):
        for d in range(3):
            if axis == 0: V_filtered = convolve_1d(V_filtered, kernel, axis=0)
            elif axis == 1: V_filtered = convolve_1d(V_filtered, kernel, axis=1)
            else: V_filtered = convolve_1d(V_filtered, kernel, axis=2)
    return V_filtered

def convolve_1d(data, kernel, axis):
    """Helper: applies 1D convolution along a specified axis."""
    out = data.copy()
    k_len = len(kernel)
    k_half = k_len // 2
    for idx in range(data.shape[axis]):
        for k in range(k_len):
            src_idx = idx - k_half + k
            if 0 <= src_idx < data.shape[axis]:
                out[..., idx, ...] += data[..., src_idx, ...] * kernel[k]
    return out

def cubic_basis(x):
    """Evaluates the cubic B-spline basis function B(x)."""
    ax = abs(x)
    if ax < 1.0:
        return (2.0/3.0) - (ax**2) + (0.5 * (ax**3))
    elif ax < 2.0:
        return (4.0/3.0) - (2.0 * ax) + (ax**2) - (1.0/6.0 * (ax**3))
    return 0.0

def derivative_cubic_basis(x):
    """Evaluates the derivative of the cubic B-spline basis function B'(x)."""
    ax = abs(x)
    if ax < 1.0:
        return -2.0 * x + 1.5 * x * abs(x)
    elif ax < 2.0:
        sgn = 1.0 if x >= 0 else -1.0
        return -2.0 * sgn + 2.0 * x - 0.5 * x * abs(x)
    return 0.0

def transfer_function(scalar):
    """Simple piecewise transfer function mapping scalar to color and opacity [G]."""
    alpha = max(0.0, min(1.0, scalar))
    color = [alpha, alpha, alpha]
    return color, alpha

def interpolate_and_gradient(V_filtered, p, bounds):
    """Performs cubic B-spline interpolation and gradient computation at point p."""
    ix, iy, iz = int(p[0]), int(p[1]), int(p[2])
    dx, dy, dz = p[0] - ix, p[1] - iy, p[2] - iz
    
    # Clamp indices to valid grid range [G]
    ix = max(0, min(bounds[0]-1, ix))
    iy = max(0, min(bounds[1]-1, iy))
    iz = max(0, min(bounds[2]-1, iz))
    
    val = 0.0
    grad = [0.0, 0.0, 0.0]
    
    for i in range(4):
        for j in range(4):
            for k in range(4):
                # Access voxel with boundary clamping [G]
                vx = max(0, min(bounds[0]-1, ix + i - 1))
                vy = max(0, min(bounds[1]-1, iy + j - 1))
                vz = max(0, min(bounds[2]-1, iz + k - 1))
                v = V_filtered[vx, vy, vz]
                
                wx = cubic_basis(dx - (i-1))
                wy = cubic_basis(dy - (j-1))
                wz = cubic_basis(dz - (k-1))
                
                val += v * wx * wy * wz
                grad[0] += v * derivative_cubic_basis(dx - (i-1)) * wy * wz
                grad[1] += v * wx * derivative_cubic_basis(dy - (j-1)) * wz
                grad[2] += v * wx * wy * derivative_cubic_basis(dz - (k-1))
                
    return val, grad

def ray_cast(volume_origin, volume_direction, V, width, height, bounds):
    """Self-contained ray casting loop using pre-filtered cubic B-spline interpolation [G]."""
    V_filtered = prefilter_volume(V)
    image = []
    for y in range(height):
        for x in range(width):
            # Define ray parameters [G]
            ray_origin = volume_origin
            ray_direction = volume_direction
            t_near, t_far = 0.0, 1.0 # Simplified intersection [G]
            N = 100
            dt = (t_far - t_near) / N
            C_acc = [0.0, 0.0, 0.0]
            alpha_acc = 0.0
            
            for i in range(N):
                t = t_near + i * dt
                p = ray_origin + ray_direction * t
                
                val, grad = interpolate_and_gradient(V_filtered, p, bounds)
                
                color, alpha = transfer_function(val)
                
                alpha_term = alpha * (1.0 - alpha_acc)
                C_acc[0] += color[0] * alpha_term
                C_acc[1] += color[1] * alpha_term
                C_acc[2] += color[2] * alpha_term
                alpha_acc += alpha_term
                
                if alpha_acc > 0.99:
                    break
                    
            image.append(C_acc)
    return image
```

## Subtopics

### [Isogeometric Volume Rendering](14205-isogeometric-volume-rendering.md)
Isogeometric Volume Rendering is a method for the interactive visualization of isogeometric analysis (IGA) results, ensuring correct, pixel-accurate geometry of the volume including its bounding surfaces. It extends classic volume rendering to isogeometric volumes where both geometry and scalar field are given in terms of splines (NURBS, B-splines). Unlike voxelized methods which suffer from block-like structures and high memory demands, this method provides pixel-accurate outer surfaces and avoids the loss of geometrically exact representation. It builds on [Pre-filtered Cubic B-spline Interpolation](13450-pre-filtered-cubic-b-spline-interpolation.md).

### [B-Spline Filter](23868-b-spline-filter.md)
The B-spline filter is a member of the two-parameter cubic filter family defined by parameters $B=1$ and $C=0$. Among cubic filters, it provides the heaviest smoothing and exhibits low postaliasing, making waves shallower as frequency increases.

### Prefiltered Triquadratic B-spline Interpolation
A variant that uses prefiltered triquadratic B-spline reconstruction to reproduce high-frequency details, evaluated efficiently on the GPU using eight trilinear texture samples [S2]. Without the discrete deconvolution prefilter, triquadratic B-spline reconstruction suffers from severe oversmoothing that removes high-frequency details [S2]. Compared to the Mitchell-Netravali variant, this technique is recommended when the primary goal is reproducing high-frequency details, whereas the Mitchell-Netravali variant is recommended for suppressing staircase artifacts [S2]. Rendering performance was measured at 6.69 fps on a CT scan of a carp using semitransparent volume rendering [S2].

## Operating characteristics
*   **Time Complexity:** Higher than trilinear interpolation due to the pre-filtering step and the evaluation of cubic basis functions for each sample [G].
*   **Memory Complexity:** No additional memory footprint compared to the input volume, as the pre-filtering can be applied in-place or via a fast convolution that does not require storing large coefficient arrays [S1, unofficial].
*   **Performance:** Slower than trilinear interpolation. The source notes that it comes at a performance penalty [S1, unofficial]. Specific frame rates for cubic B-spline are not given in the sources.
*   **Strengths:** Provides more accurate interpolations without requiring larger data storage or memory footprint, but comes at a performance penalty [S1, unofficial].
*   **Limitations:** Computationally expensive. Requires careful handling of boundary conditions. May amplify noise if the input data is noisy due to the pre-filtering step [G].
*   **When to use:** When high-quality, smooth visualization is required and performance allows, especially for datasets where trilinear interpolation artifacts are visible [G].
*   **When not to use:** For real-time applications with strict performance constraints or very large datasets where the pre-filtering cost is prohibitive [G].

## Background
Pre-filtered cubic B-spline interpolation is an on-the-fly interpolation approach combined with a pre-filtering step to perform more accurate interpolations without larger data storage [S1, unofficial]. It is cited as an example of advanced interpolation techniques that replace tri-linear interpolation [S1, unofficial]. The method builds on the principles of B-spline reconstruction and discrete signal processing to invert the smoothing effect of the basis function [G].

## Sources
[S1] Common Artifacts in Volume Rendering, https://doi.org/10.48550/arxiv.2109.13704, fetched 2026-10-26 (unofficial)
[S2] One Step Further Beyond Trilinear Interpolation and Central Differences: Triquadratic Reconstruction and its Analytic Derivatives at the Cost of One Additional Texture Fetch, https://doi.org/10.1111/cgf.14753, fetched 2026-11-05
