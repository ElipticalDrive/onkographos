# Mipmap Filtering

Also called: Bidirectional Mip-mapping, Heightmap Mip-mapping, Mipmap Interpolation, Texture Filtering, Trilinear Filtering, Trilinear/Quadrilinear Filtering, Unidirectional Mip-mapping

## Overview
Mipmap filtering is a pre-filtering technique that avoids aliasing artifacts when a projected texture's resolution exceeds the sample resolution, and mitigates block-like discontinuities when the projected resolution is lower than the target resolution [S1, unofficial]. It solves the problem of visual artifacts caused by mismatched sampling rates between the source data and the rendering resolution by selecting and interpolating from a hierarchy of pre-computed, downsampled data levels [S1, unofficial]. It sets itself apart from simple nearest-neighbor sampling by providing continuous interpolation across spatial dimensions and LOD levels, and from pure downsampling by actively managing the transition between levels to prevent visible seams [S1, S2, unofficial].

## How it works
**Inputs:** A base data grid (texture or voxel volume) $D^{[0]}$ and a sampling point $p$ in the projected domain [S1, unofficial].
**Outputs:** A filtered value $V$ at point $p$ [S1, unofficial].

**Data Structures:**
A mip-map hierarchy consisting of $K+1$ levels, indexed $k \in \{0, \dots, K\}$ [S1, unofficial].
- Level $k=0$ is the original resolution [S1, unofficial].
- Level $k$ has dimensions $\lfloor \frac{W}{2^k} \rfloor \times \lfloor \frac{H}{2^k} \rfloor$ (for 2D) or $\lfloor \frac{W}{2^k} \rfloor \times \lfloor \frac{H}{2^k} \rfloor \times \lfloor \frac{D}{2^k} \rfloor$ (for 3D) [S1, unofficial].
- Each level stores the result of downsampling the previous level [S1, unofficial].

**Steps:**
1. **Generate Mip-map Hierarchy:** Downsample the base grid to create levels $k=1 \dots K$ [S1, unofficial].
2. **Determine Mip Levels:** Calculate the projected size of a texel at point $p$ [G]. Select two adjacent mip levels, $k_{min}$ and $k_{max}$, such that the texel size at $k_{min}$ is slightly smaller than the projected pixel size and $k_{max}$ is slightly larger, or select a single level if the resolution matches exactly [S1, unofficial].
3. **Interpolate within Levels:**
   - **Minification (Oversampling):** If the projected resolution is higher than the texture resolution, use a linear filter (for 2D) or a linear filter for minification (for 3D) within the selected mip level to interpolate between texels [S1, unofficial].
   - **Magnification (Undersampling):** If the projected resolution is lower than the texture resolution, use a bi-linear filter (for 2D) or a tri-linear filter (for 3D) to interpolate between adjacent texels relative to the sampling point $p$ [S1, unofficial].
4. **Interpolate between Levels (Trilinear/Quadlinear):**
   - **2D (Trilinear):** Interpolate the results from step 3 for levels $k_{min}$ and $k_{max}$ using a first-degree polynomial (linear interpolation) based on the distance of the projected texel size to the ideal size for each level [S1, unofficial].
   - **3D (Quadlinear):** Apply a tri-linear filter for magnification (within the voxel) and a linear filter for minification (between mip levels) [S1, unofficial].

**Formulas:**
- Linear interpolation between levels: $V = w_{min} V_{min} + w_{max} V_{max}$, where $w_{min} = \frac{dist_{max}}{dist_{min} + dist_{max}}$ and $w_{max} = \frac{dist_{min}}{dist_{min} + dist_{max}}$ [S1, unofficial].
- $dist_{min}$ and $dist_{max}$ are the absolute differences between the projected texel size and the ideal texel sizes for levels $k_{min}$ and $k_{max}$ respectively [S1, unofficial].

**Parameters:**
- $K$: Maximum number of mip levels. Determined by the base resolution (e.g., $\log_2(\min(W, H))$) [S1, unofficial].
- $s0$: Constant for approximating the filter kernel size $s(\text{focal length, depth}) = s0 * (\text{focal length} / \text{depth})^2$. Typical value: 0.1 [S5].

**Edge Cases and Pitfalls:**
- **Discontinuities:** Visible seams occur if adjacent texels are sampled from different mip levels without interpolation between levels [S1, unofficial].
- **Precision:** Floating point errors in coordinate calculation can lead to incorrect mip level selection [G].
- **Boundary Conditions:** Texels at the edge of the grid must be handled (e.g., clamping, wrapping) to avoid artifacts [G].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def mipmap_filter(base_grid, p, K):
    """
    base_grid: List of 2D arrays, where base_grid[0] is the original resolution.
    p: Tuple (u, v) in texture space.
    K: Maximum mip level index.
    """
    # 1. Determine projected texel size (simplified [G])
    projected_texel_size = 1.0  # In practice, derived from the Jacobian of the projection matrix
    
    # 2. Find two closest mip levels
    # Level k has texel size roughly 2^k times the base size.
    k_min = max(0, min(K - 1, int(math.log2(projected_texel_size))))
    k_max = k_min + 1
    
    # 3. Interpolate within each level (Bi-linear for magnification/2D)
    val_min = bilinear_interpolate(base_grid[k_min], p)
    val_max = bilinear_interpolate(base_grid[k_max], p)
    
    # 4. Interpolate between levels (Linear for Trilinear)
    ideal_size_min = 2 ** k_min
    ideal_size_max = 2 ** k_max
    dist_min = abs(projected_texel_size - ideal_size_min)
    dist_max = abs(projected_texel_size - ideal_size_max)
    total_dist = dist_min + dist_max
    if total_dist == 0:
        weight_min, weight_max = 0.5, 0.5
    else:
        weight_min = dist_max / total_dist
        weight_max = dist_min / total_dist
        
    return weight_min * val_min + weight_max * val_max

def bilinear_interpolate(grid, p):
    u, v = p
    u0, v0 = math.floor(u), math.floor(v)
    u1, v1 = u0 + 1, v0 + 1
    fu, fv = u - u0, v - v0
    
    # Fetch texels with boundary clamping [G]
    t00 = grid[max(0, min(u0, W-1))][max(0, min(v0, H-1))]
    t10 = grid[max(0, min(u1, W-1))][max(0, min(v0, H-1))]
    t01 = grid[max(0, min(u0, W-1))][max(0, min(v1, H-1))]
    t11 = grid[max(0, min(u1, W-1))][max(0, min(v1, H-1))]
    
    top = t00 * (1 - fu) + t10 * fu
    bottom = t01 * (1 - fu) + t11 * fu
    return top * (1 - fv) + bottom * fv
```

## Subtopics

### Stochastic Mip Filtering
A feature that samples the two closest mip levels stochastically, similar to Virtual Textures optimizations, to effectively cut the number of texture samples in half and improve performance [S3]. Without this feature, a scene with five 'Aerial Explosion' instances streaming 2GB/s IO Bandwidth would need approximately 25GB/s without the bandwidth limiter and without scaling according to projected screen space size [S3].

### Depth Blurring with Double Fetching
A technique to eliminate discontinuities in the blurred image caused by depth differences between neighboring pixels by blurring the rescaled depths themselves [S4, unofficial].
- **Steps:**
  1. Build a MIP chain $D'^{[0...K]}$ for rescaled depths $D'$, where $D'^{[0]} = D'$ and for $k > 0$: $D'^{[k]} = D'^{[k-1]} * \mathcal{G}$ [S4, unofficial].
  2. Fetch the filtered image by first determining the level from the blurred depth, then fetching from the scattering MIP chain at that level. This is done twice: first to get level $\ell$ from original depth $D'$, then to get refined level $\ell'$ from blurred depth $D'^{[\ell(D')]}$ [S4, unofficial].
- **Formulas:**
  - The MIP level $\ell$ for a rescaled depth $d'$ is determined by: $\ell(d') = \text{clamp} \left( \log_2 \frac{W(d')}{c}, 0, K \right)$ [S4, unofficial].
  - The final filtered image is computed as: $\ell' = \ell \left( \mathbf{D}'^{[\ell(\mathbf{D}')]} \right)$ and $\mathbf{L}'_{\text{sc}} = \mathbf{L}'^{[\ell']}_{\text{sc}}$ [S4, unofficial].

### 2D View-Consistent Filtering
A filtering technique that combines a convolution approximating supersampling with a Gaussian blur approximating interpolation to maintain view-consistency of the condition number, preventing needle-like artifacts when zooming in [S5].
- **Steps:**
  1. Approximate the integral of projected 2D Gaussians within each pixel window area using a 2D Gaussian filter convolved with a 2D box filter B(u) [S5].
  2. Introduce a Gaussian blur to achieve view-consistency of the condition number, with kernel covariance $\Sigma_{blur}$ [S5].
- **Parameters:**
  - $s0$: Constant for approximating the filter kernel size $s(\text{focal length, depth}) = s0 * (\text{focal length} / \text{depth})^2$. Typical value: 0.1 [S5].
- **Pitfalls:**
  - The matrix $J_{train}$ is not a full-rank square matrix (it is 2x3); $J_{train}^{-1}$ represents a left/right pseudo-inverse [S5].

## Operating characteristics
- **Time Complexity:** Not given in the sources. Standard implementations run in $O(1)$ per sample assuming the mip chain is pre-computed [G].
- **Memory Complexity:** Not given in the sources. Standard storage requires $O(N)$ where $N$ is the number of texels in the base level [G].
- **Measured Performance:** Trilinear filtering produces the best results but was not implemented in some early voxel engines due to a tremendous speed hit compared to unidirectional mip-mapping [S2, unofficial]. Bilinear filtering slows down the rendering pipeline by over 50% compared to nearest-neighbor sampling [S2, unofficial].
- **Strengths:** Eliminates aliasing and block-like artifacts; smooths transitions between LOD levels; reduces wobbling in voxel landscapes [S1, S2, unofficial].
- **Limitations:** Increases memory usage; can introduce blurriness if not tuned correctly; computational cost of interpolation [S1, S2, unofficial].
- **When to use:** When rendering textures or volumes at resolutions different from their native resolution, especially when zooming or moving [S1, unofficial].
- **When not to use:** When performance is critical and visual quality is secondary, trilinear filtering may be avoided in favor of unidirectional or bidirectional mip-mapping [S2, unofficial].

## Background
Not given in the sources. In the context of voxel landscapes, it was used to reduce wobbling artifacts caused by stepping through the heightmap [S2, unofficial]. In modern rendering, it is extended to 3D volumes and view-consistent filtering for 3D Gaussian Splatting [S5].

## Sources
[S1] PDF On sparse voxel DAGs and memory efficient compression of surface ..., https://research.chalmers.se/publication/528795/file/528795_Fulltext.pdf, fetched 2026-10-27 (unofficial)
[S2] Realtime Voxel Landscape Engines - Part 5 - Quality Improvement, https://www.flipcode.com/archives/Realtime_Voxel_Landscape_Engines-Part_5_Quality_Improvement.shtml, fetched 2026-10-30 (unofficial)
[S3] Sparse Volume Textures in Unreal Engine | Unreal Engine 5.8 ... - Epic Dev, https://dev.epicgames.com/documentation/en-us/unreal-engine/sparse-volume-textures-in-unreal-engine, fetched 2026-10-28
[S4] PDF Real-Time Light Transport in Analytically Integrable Participating Media, https://cgg.mff.cuni.cz/~tomas/publications/pub-thesis-real-time-scattering/thesis.pdf, fetched 2026-10-29 (unofficial)
[S5] Spectral-GS: Taming 3D Gaussian Splatting with Spectral Entropy, https://doi.org/10.1145/3757377.3763907, fetched 2026-10-29
