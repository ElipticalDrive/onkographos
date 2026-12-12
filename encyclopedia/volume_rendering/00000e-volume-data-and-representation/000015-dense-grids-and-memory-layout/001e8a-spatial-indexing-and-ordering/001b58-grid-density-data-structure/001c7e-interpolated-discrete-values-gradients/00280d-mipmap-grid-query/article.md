# Mipmap Grid Query

Also called: Grid Value Query with Mip-Mapping, Mipmap Level Selection via Frexp, _query mip selection

## Overview
Mipmap Grid Query determines the appropriate mipmap level for querying grid values based on the normalized distance from the center of the base Axis-Aligned Bounding Box (AABB) [S1, S2, S3, unofficial]. It builds on [Interpolated Discrete Values & Gradients](1268-interpolated-discrete-values-gradients.md) by providing the mechanism to select the correct resolution level before interpolation [G].

## How it works
**Inputs:**
- `x`: Tensor of shape `[N, 3]` containing query points in world space [S2, S3, unofficial].
- `data`: Tensor of shape `[m, resx, resy, resz]` containing the mipmap pyramid of grid values, where `m` is the number of levels [S2, S3, unofficial].
- `base_aabb`: Tensor of shape `[6]` containing the minimum and maximum coordinates of the base level grid's AABB: `[aabb_min_x, aabb_min_y, aabb_min_z, aabb_max_x, aabb_max_y, aabb_max_z]` [S2, S3, unofficial].

**Outputs:**
- Queried values from the selected mipmap level at the specified coordinates, masked for valid levels [S2, S3, unofficial].

**Data Structures:**
- The mipmap pyramid `data` is stored as a 4D tensor [S2, S3, unofficial]. Level 0 is the highest resolution (`resx, resy, resz`) [S2, S3, unofficial]. Each subsequent level `k` typically has dimensions halved relative to level `k-1`, consistent with the `2^mip` scaling factor used in normalization [S2, S3, unofficial].

**Algorithm Steps:**

1.  **Parse AABB:** Split `base_aabb` into `aabb_min` (first 3 values) and `aabb_max` (last 3 values) [S3, unofficial].
2.  **Normalize Coordinates:** Normalize query points `x` to the range `[0, 1]` relative to the base AABB:
    $$ x_{norm} = \frac{x - aabb_{min}}{aabb_{max} - aabb_{min}} $$
    [S1, S2, S3, unofficial]
3.  **Compute Distance Metric:** Calculate `maxval` as the maximum absolute difference from `0.5` across all dimensions of `x_norm`:
    $$ maxval = \max_{d \in \{x,y,z\}} |x_{norm, d} - 0.5| $$
    [S1, S2, S3, unofficial]
4.  **Clamp for Stability:** Clamp `maxval` to a minimum value of `0.1` to avoid `frexp` returning an exponent of `0` when the query point is very close to the center [S1, S2, S3, unofficial].
    $$ maxval = \max(maxval, 0.1) $$
    [G] (Guard against numerical instability in `frexp`)
5.  **Determine Mipmap Level:** Compute the mipmap level using the floating-point decomposition (`frexp`) of `maxval` [S1, S2, S3, unofficial]. Let `exp` be the exponent such that $maxval = m \cdot 2^{exp}$ where $0.5 \le m < 1$ [S3, unofficial]. The exponent corresponds to the power of 2 [S3, unofficial]. The mip level is:
    $$ mip = \max(0, exp + 1) $$
    [S1, S2, S3, unofficial]
6.  **Re-normalize for Mip Level:** Re-normalize the points to `[0, 1]` using the scale factor $2^{mip}$:
    $$ x_{unit} = \frac{x_{norm} - 0.5}{2^{mip}} + 0.5 $$
    [S3, unofficial]
7.  **Map to Grid Indices:** Map the normalized points `x_unit` to integer grid indices `ix` using the resolution of the base level (`resx, resy, resz`):
    $$ ix = \lfloor x_{unit} \cdot [resx, resy, resz] \rfloor $$
    [S3, unofficial]
8.  **Clamp Indices:** Clamp `ix` to be within `[0, resolution - 1]` for each dimension and clamp `mip` to be within `[0, m - 1]` [S3, unofficial].
9.  **Query and Mask:** Create a selector mask where `mip < data.shape[0]` (valid mips) [S2, S3, unofficial]. Query the grid data at `data[mip, ix[:, 0], ix[:, 1], ix[:, 2]]` and multiply by the selector mask [S2, S3, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def mipmap_grid_query(x: torch.Tensor, data: torch.Tensor, base_aabb: torch.Tensor) -> torch.Tensor:
    """
    Query grid values using mipmap level selection based on distance from AABB center.
    
    Args:
        x: Tensor of shape [N, 3] query points.
        data: Tensor of shape [m, resx, resy, resz] mipmap pyramid.
        base_aabb: Tensor of shape [6] [min_x, min_y, min_z, max_x, max_y, max_z].
        
    Returns:
        Tensor of queried values.
    """
    # 1. Parse AABB
    aabb_min = base_aabb[:3]
    aabb_max = base_aabb[3:]
    
    # 2. Normalize to [0, 1]
    denom = aabb_max - aabb_min
    denom = torch.where(denom == 0, torch.ones_like(denom), denom) # [G] Guard against degenerate AABB
    x_norm = (x - aabb_min) / denom
    
    # 3. Compute maxval: max absolute distance from 0.5
    maxval = torch.max(torch.abs(x_norm - 0.5), dim=1).values
    
    # 4. Clamp maxval to avoid frexp exponent 0
    maxval = torch.clamp(maxval, min=0.1)
    
    # 5. Compute mip level using frexp
    _, exponent = torch.frexp(maxval)
    mip = torch.clamp(exponent + 1, min=0)
    
    # 6. Re-normalize for mip level
    scale = torch.pow(2.0, mip.float())
    x_unit = (x_norm - 0.5) / scale.unsqueeze(1) + 0.5
    
    # 7. Map to grid indices
    res = data.shape[1:]
    res_tensor = torch.tensor(res, device=x.device)
    ix = torch.clamp((x_unit * res_tensor).long(), min=0, max=res_tensor - 1)
    
    # 8. Clamp mip
    m = data.shape[0]
    mip_clamped = torch.clamp(mip, min=0, max=m - 1)
    
    # 9. Create selector mask
    selector = (mip < m).float()
    
    # 10. Query and mask
    queried = data[mip_clamped, ix[:, 0], ix[:, 1], ix[:, 2]]
    return queried * selector
```

## Subtopics

### [Feature Grid Mipmapping](17486-feature-grid-mipmapping.md)
Feature Grid Mipmapping is a level-of-detail (LOD) technique for neural radiance fields that improves rendering quality by eliminating aliasing artifacts in distant areas and revealing finer details in high-resolution regions. It addresses the performance and visual degradation issues inherent in querying high-resolution feature grids for objects at varying distances, particularly in virtual reality (VR) where dynamic camera movement exacerbates aliasing. Unlike non-mip-mapped features that may bake in dynamic shadows or fail to model color correctly, this method uses implicit lowpass filtering to ensure cleaner geometry and appearance.

### Ripmap Encoding with Tetra-Linear Interpolation
Ripmap Encoding with Tetra-Linear Interpolation is a 4D interpolation method to query feature values from Ripmaps (R) based on position $(p_x, p_y)$ and level $(l_x, l_y)$ [S4]. It uses tetra-linear interpolation over 16 neighboring vertices in the 4D space [S4]. Given a query point $(p_x, p_y, l_x, l_y)$, it identifies the 16 neighboring vertices $(p_{x_i}, p_{y_j}, l_{x_k}, l_{y_m})$ where $i,j,k,m \in \{0,1\}$ [S4]. The feature value is computed as:
$$ f = \sum_{i=0}^{1} \sum_{j=0}^{1} \sum_{k=0}^{1} \sum_{m=0}^{1} w_{ijklm} \cdot f_{ijklm} $$
where $f_{ijklm} = R_{l_x^k, l_y^m}(p_{x_i}, p_{y_j})$ is the feature value at the neighboring vertex, and the weight is:
$$ w_{ijklm} = \prod_{d \in \{x,y\}} \prod_{t \in \{p,l\}} (1 - |t_d - t_{d,i,j}|) $$
[S4]. The Ripmap R shape is typically $512 \times 512 \times 16$, corresponding to 10 unparalleled icosahedron faces [S4]. This allows for efficient querying considering the anisotropic nature of the Gaussian footprint [S4].

## Operating characteristics
Time and memory complexity: Not given in the sources [S1, S2, S3, unofficial][S4].
Performance characteristics: Not given in the sources [S1, S2, S3, unofficial][S4].
Strengths and limitations: Not given in the sources [S1, S2, S3, unofficial][S4].
When to use: Not given in the sources [S1, S2, S3, unofficial][S4].
When not to use: Not given in the sources [S1, S2, S3, unofficial][S4].

## Background
Mipmap Grid Query originates from techniques used in neural radiance fields and 3D Gaussian Splatting to handle aliasing at different viewing distances [S1, S2, S3, unofficial]. Ripmap Encoding extends this concept to 4D interpolation for position and level on platonic solids [S4].

## Sources
[S1] taylor2nerf/taylor-nerf, https://github.com/taylor2nerf/taylor-nerf, fetched 2026-10-26 (unofficial)
[S2] nerfstudio-project/nerfacc, https://github.com/nerfstudio-project/nerfacc, fetched 2026-10-26 (unofficial)
[S3] YihangChen-ee/CNC, https://github.com/YihangChen-ee/CNC, fetched 2026-10-27 (unofficial)
[S4] Rip-NeRF: Anti-aliasing Radiance Fields with Ripmap-Encoded Platonic Solids, https://arxiv.org/abs/2405.02386v1, fetched 2026-10-26
