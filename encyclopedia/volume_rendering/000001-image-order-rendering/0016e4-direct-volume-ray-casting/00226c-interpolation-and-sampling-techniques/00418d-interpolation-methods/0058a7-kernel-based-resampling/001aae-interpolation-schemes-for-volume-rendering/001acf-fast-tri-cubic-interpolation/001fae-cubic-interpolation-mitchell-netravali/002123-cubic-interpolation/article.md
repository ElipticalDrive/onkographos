# Cubic Interpolation
Also called: 3D Cubic Interpolation
## Overview
Cubic interpolation is a higher-order polynomial resampling technique used in volume rendering to reconstruct scalar field values between discrete voxel samples, producing smoother results than linear interpolation by utilizing more neighboring data points [S1, unofficial][S2, unofficial]. It is distinct from its parent [Cubic Interpolation (Mitchell-Netravali)](2073-cubic-interpolation-mitchell-netravali.md) in that it represents the general class of cubic reconstruction filters, whereas Mitchell-Netravali is a specific parameterized subset; it is chosen when visual smoothness and reduced high-frequency leakage are prioritized over the computational cost of sampling more voxels [S3, unofficial].
## How it works
### Inputs and outputs
- **Input**: A 3D scalar volume texture (voxel grid) and a continuous 3D coordinate $(u, v, w)$ within the volume space [G].
- **Output**: A single interpolated scalar value at the query coordinate [G].

### Data structures
The method operates on a regular 3D grid of voxels [G]. Each voxel stores a scalar value. The implementation requires accessing a $4 \times 4 \times 4$ neighborhood of voxels centered around the query point [S1, unofficial][S2, unofficial].

### Steps
1. **Coordinate Normalization and Indexing**:
   Let the query coordinate be $\mathbf{p} = (u, v, w)$ [G]. Determine the integer indices of the voxel containing the query point:
   $$ i = \lfloor u \rfloor, \quad j = \lfloor v \rfloor, \quad k = \lfloor w \rfloor $$
   The fractional parts (offsets) within the voxel are:
   $$ \delta_u = u - i, \quad \delta_v = v - j, \quad \delta_w = w - k $$
   where $\delta_u, \delta_v, \delta_w \in [0, 1)$ [G].

2. **Neighbor Selection**:
   Cubic interpolation along one dimension requires 4 sample points [S3, unofficial]. In 3D, this results in a $4 \times 4 \times 4$ grid of 64 voxels [S1, unofficial][S2, unofficial]. The specific index ranges for these points are not given in the sources.
   Let $V_{x,y,z}$ be the value of the voxel at grid coordinates $(x, y, z)$ [G].

3. **1D Cubic Interpolation Function**:
   Define a function $CubicInterp(x, p_0, p_1, p_2, p_3, \delta)$ that interpolates between four points $p_0, p_1, p_2, p_3$ at offset $\delta \in [0, 1]$ [G]. The standard cubic polynomial form is:
   $$ C(x) = a x^3 + b x^2 + c x + d $$
   Using the standard Catmull-Rom basis (which corresponds to finite differences for gradients as noted in [S4]), the coefficients are derived such that the curve passes through $p_1$ at $x=0$ and $p_2$ at $x=1$. The formula is:
   $$ C(\delta) = \frac{1}{2} \left[ (2p_1) + (-p_0 + p_2)\delta + (2p_0 - 5p_1 + 4p_2 - p_3)\delta^2 + (-p_0 + 3p_1 - 3p_2 + p_3)\delta^3 \right] $$
   *Note: Specific coefficients depend on the chosen cubic kernel (e.g., Catmull-Rom, B-Spline). The sources cite Catmull-Rom as the standard case when using finite differences [S4]. If a different kernel (like Mitchell-Netravali) is used, the coefficients change based on parameters B and C [S1, unofficial]. For the general "Cubic Interpolation" method described in [S3, unofficial], the key characteristic is the use of 4 points per dimension.*

4. **Tri-Cubic Evaluation**:
   Apply the 1D cubic interpolation sequentially along each axis [S3, unofficial].
   - First, interpolate along the X-axis for each of the 16 planes defined by Y and Z neighbors:
     $$ P_{y,z}(\delta_u) = CubicInterp(\delta_u, V_{i-1,y,z}, V_{i,y,z}, V_{i+1,y,z}, V_{i+2,y,z}, \delta_u) $$
     This yields 16 intermediate values.
   - Second, interpolate along the Y-axis for each of the 4 lines defined by Z neighbors:
     $$ Q_{z}(\delta_v) = CubicInterp(\delta_v, P_{y-1,z}, P_{y,z}, P_{y+1,z}, P_{y+2,z}, \delta_v) $$
     This yields 4 intermediate values.
   - Third, interpolate along the Z-axis:
     $$ Result = CubicInterp(\delta_w, Q_{k-1}, Q_{k}, Q_{k+1}, Q_{k+2}, \delta_w) $$

### Parameters
- **Kernel Type**: The specific cubic polynomial basis (e.g., Catmull-Rom, B-Spline, Mitchell-Netravali) [G]. The sources indicate that "Cubic Interpolation" often implies the Catmull-Rom interpolant when gradients are approximated via finite differences [S4].
- **Boundary Handling**: Not given in the sources. Standard practice involves clamping indices to the volume bounds or using periodic/edge replication [G].

### Edge cases and pitfalls
- **Boundary Conditions**: Accessing voxels at indices $i-1$ or $i+2$ may go out of bounds [G].
- **Precision**: Cubic interpolation involves more multiplications and additions than linear interpolation, specifically two more multiplications per dimension, leading to a considerable amount of instructions [S3, unofficial].
- **Ringing Artifacts**: Like all interpolating filters, cubic interpolation can introduce overshoot (ringing) near sharp discontinuities if the kernel has negative lobes (e.g., Catmull-Rom) [S4].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def cubic_interp_1d(p0, p1, p2, p3, delta):
    """
    Standard Catmull-Rom cubic interpolation for 4 points p0, p1, p2, p3
    at fractional offset delta in [0, 1].
    """
    t = delta
    t2 = t * t
    t3 = t2 * t
    
    term1 = 2.0 * p1
    term2 = (-p0 + p2) * t
    term3 = (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
    term4 = (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
    
    return 0.5 * (term1 + term2 + term3 + term4)

def tri_cubic_interpolation(volume, u, v, w, dims):
    """
    Performs 3D cubic interpolation on a volume.
    volume: 3D array of shape (D, H, W)
    u, v, w: continuous coordinates
    dims: tuple (D, H, W)
    """
    u = max(0.0, min(u, dims[2] - 1.0))
    v = max(0.0, min(v, dims[1] - 1.0))
    w = max(0.0, min(w, dims[0] - 1.0))
    
    i = int(u)
    j = int(v)
    k = int(w)
    
    du = u - i
    dv = v - j
    dw = w - k
    
    def get_voxel(x, y, z):
        x = max(0, min(x, dims[2] - 1))
        y = max(0, min(y, dims[1] - 1))
        z = max(0, min(z, dims[0] - 1))
        return volume[z][y][x]

    neighbors = {}
    for x in range(i - 1, i + 3):
        for y in range(j - 1, j + 3):
            for z in range(k - 1, k + 3):
                neighbors[(x, y, z)] = get_voxel(x, y, z)

    interp_x = {}
    for dy in range(4):
        for dz in range(4):
            y_idx = j - 1 + dy
            z_idx = k - 1 + dz
            p0 = neighbors[(i - 1, y_idx, z_idx)]
            p1 = neighbors[(i, y_idx, z_idx)]
            p2 = neighbors[(i + 1, y_idx, z_idx)]
            p3 = neighbors[(i + 2, y_idx, z_idx)]
            interp_x[(dy, dz)] = cubic_interp_1d(p0, p1, p2, p3, du)

    interp_y = {}
    for dz in range(4):
        p0 = interp_x[(0, dz)]
        p1 = interp_x[(1, dz)]
        p2 = interp_x[(2, dz)]
        p3 = interp_x[(3, dz)]
        interp_y[dz] = cubic_interp_1d(p0, p1, p2, p3, dv)

    p0 = interp_y[0]
    p1 = interp_y[1]
    p2 = interp_y[2]
    p3 = interp_y[3]
    
    return cubic_interp_1d(p0, p1, p2, p3, dw)
```
## Subtopics

### Quasi-Cubic Sampling
A texture sampling technique that applies a quasi-cubic filter kernel to 3D volume textures to reduce aliasing and improve interpolation quality compared to standard linear/trilinear filtering [S5, unofficial]. It approximates the cubic behavior by scaling the normalized texture coordinate $u$ by the volume dimension $R$ and adding 0.5 to center the texels: $U_{scaled} = u \times R + 0.5$ [S5, unofficial]. It extracts the fractional part $F = fract(U_{scaled})$ and applies a specific kernel function: $U_{filtered} = floor(U_{scaled}) + F \times F \times (3.0 - 2.0 \times F)$ [S5, unofficial]. The volume is then sampled using the filtered coordinate normalized back to $[0,1]$: $sample = texture(volume, (U_{filtered} - 0.5) / R)$ [S5, unofficial].

### On-the-fly Tri-cubic Filtering
An interpolation method using tri-cubic filtering to improve visualization quality over tri-linear filtering, calculated on-the-fly during ray casting [S6, unofficial]. It leverages embedded bi-linear texture filtering to calculate bi-cubic interpolated values using only four samplings [S6, unofficial]. A single tri-cubic sampling is performed by making 8 basic tri-linear samplings, effectively calculating the data value determined by 64 nearest voxels' values [S6, unofficial]. A major pitfall is the high computational cost; interactive performance (>20-30 fps) is only guaranteed for small datasets ($\le 256^3$ voxels) or simple rendering techniques like Direct Volume Rendering (DVR) or opaque iso-surface rendering [S6, unofficial].

### WENO Interpolation
A high-order polynomial reconstruction method for solving hyperbolic and convection-diffusion equations, achieving high-order accuracy in smooth regions and better representation of sharp gradients [S7]. For an edge $E_i$ where an isovalue $k$ lies between $f_i$ and $f_{i+1}$, it constructs a high-order polynomial $p_i(x)$ to approximate the function [S7]. The final interpolant is a convex combination of three third-order polynomials: $p_i(x) = w_1 p^{(1)}(x) + w_2 p^{(2)}(x) + w_3 p^{(3)}(x)$, where weights $w_j$ are nonlinear and sum to 1 [S7]. The smoothness indicators $\beta_j$ are calculated as:
$$ \beta_1 = \frac{13}{12}(f_{i-2} - 2f_{i-1} + f_i)^2 + \frac{1}{4}(f_{i-2} - 4f_{i-1} + 3f_i)^2 $$
$$ \beta_2 = \frac{13}{12}(f_{i-1} - 2f_i + f_{i+1})^2 + \frac{1}{4}(f_{i-1} - f_{i+1})^2 $$
$$ \beta_3 = \frac{13}{12}(f_i - 2f_{i+1} + f_{i+2})^2 + \frac{1}{4}(3f_i - 4f_{i+1} + f_{i+2})^2 $$
The nonlinear weights are $w_j = \alpha_j / (\alpha_1 + \alpha_2 + \alpha_3)$, with $\alpha_j = \gamma_j / (\epsilon + \beta_j)^2$, using constants $\gamma_1=1/10, \gamma_2=3/5, \gamma_3=3/10$ and a small constant $\epsilon$ (typically $10^{-6}$) to avoid division by zero [S7]. The root of $p_i(x) = k$ is found using the cubic formula, selecting the median solution if multiple valid roots exist [S7].

## Operating characteristics
- **Time Complexity**: Considerably high computational cost [S3, unofficial]. In 3D, it requires sampling 64 voxels ($2^4$ or $4^3$) compared to 8 for trilinear interpolation [S1, unofficial][S2, unofficial]. It requires two more multiplications per dimension compared to linear interpolation, leading to a considerable amount of instructions [S3, unofficial].
- **Memory Complexity**: No additional memory storage is required beyond the volume data itself, as it is typically calculated on-the-fly [S6, unofficial]. However, the cache locality may be poorer due to the larger neighborhood access pattern [G].
- **Measured Performance**: Increases total surface extraction time by about 3% compared to linear methods in some implementations [S4]. For on-the-fly tri-cubic filtering, interactive performance (>20-30 fps) is only guaranteed for small datasets ($\le 256^3$ voxels) [S6, unofficial].
- **Strengths**: Produces significantly smoother results than linear interpolation [S1, unofficial][S2, unofficial]. It allows for smoothing or sharpening via parameters if a parameterized kernel (like Mitchell-Netravali) is used [S3, unofficial].
- **Limitations**: High computational cost makes it unsuitable for large datasets or real-time rendering without hardware acceleration or simplifications [S3, unofficial][S6, unofficial].
- **When to use**: When visual smoothness is critical and the dataset size is manageable, or when using hardware-accelerated texture filtering that supports higher-order interpolation [S6, unofficial].
- **When not to use**: For very large datasets where interactive frame rates are required, or when computational resources are severely constrained [S3, unofficial].
## Background
Cubic interpolation in volume rendering evolved as a higher-order alternative to trilinear interpolation to address the blocky artifacts and discontinuities inherent in linear methods [G]. The method is rooted in polynomial reconstruction theory, with the Catmull-Rom spline being a prominent case that ensures $C^1$ continuity [S4]. The use of 64 voxels for 3D cubic interpolation is a direct consequence of extending the 1D 4-point stencil to three dimensions [S1, unofficial]. The technique has been widely adopted in medical visualization and scientific visualization to improve the aesthetic quality of rendered volumes, often implemented via on-the-fly filtering in GPU-based renderers [S6, unofficial].
## Sources
[S1] Volume Rendering Based On 3D Voxel Grids, https://scratchapixel.com/lessons/3d-basic-rendering/volume-rendering-for-developers/volume-rendering-voxel-grids.html, fetched 2026-10-24 (unofficial)
[S2] GPU-based Compressive Volume Rendering, https://doi.org/10.11575/prism/5366, fetched 2026-10-26 (unofficial)
[S3] Real-Time Mono- and Multi-Volume Rendering of Large Medical Datasets on Standard PC Hardware, https://doi.org/10.2312/diss.20058170, fetched 2026-10-26 (unofficial)
[S4] Accurate Isosurface Interpolation with Hermite Data, https://ieeexplore.ieee.org/document/7335492/, fetched 2026-11-05
[S5] terier/vpt, https://github.com/terier/vpt, fetched 2026-10-26 (unofficial)
[S6] GENERAL IMPLEMENTATION ASPECTS OF THE GPU- ..., http://sv-journal.org/2011-1/02/, fetched 2026-10-30 (unofficial)
[S7] Estimation and Visualization of Isosurface Uncertainty from Linear and High-Order Interpolation Methods, https://arxiv.org/abs/2409.00043v1, fetched 2026-10-26
