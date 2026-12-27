# Unbounded TSDF Fusion
## Overview
Unbounded TSDF Fusion fuses Signed Distance Field (SDF) values from multiple camera viewpoints into a global Truncated Signed Distance Field (TSDF) volume [S1, unofficial]. It solves the problem of maintaining a consistent 3D representation in an unbounded scene by operating in a contracted space where the unit sphere represents the visible region, scaling the truncation threshold based on distance from the origin [S1, unofficial]. It differs from standard TSDF fusion by handling infinite extents via coordinate contraction and from [Point Colorization via Projective SDF](10792-point-colorization-via-projective-sdf.md) by explicitly managing the signed distance geometry rather than just color [G].
## How it works
**Inputs:**
- `samples`: Tensor of 3D points, shape $(N, 3)$ [S1, unofficial].
- `sdf_values`: Tensor of SDF values per point, shape $(N)$ [S1, unofficial].
- `rgb_values`: Tensor of RGB colors per point, shape $(N, 3)$ [S1, unofficial].
- `voxel_size`: Float, the resolution of the TSDF volume [S1, unofficial].
- `viewpoint_stack`: List of camera views processed by `compute_sdf_perframe` [S1, unofficial].
- `inv_contraction`: Optional function to map contracted coordinates back to Euclidean space [S1, unofficial]. If present, the method operates in contracted space [S1, unofficial].

**Outputs:**
- `tsdf`: Tensor of fused TSDF values, shape $(N)$ [S1, unofficial].
- `rgbs`: Tensor of fused RGB colors, shape $(N, 3)$ [S1, unofficial].

**Data Structures:**
- `tsdf`: Float tensor, initialized to $-1$ [S1, unofficial].
- `rgbs`: Float tensor, initialized to $0$ [S1, unofficial].
- `weights`: Float tensor, initialized to $1$ [S1, unofficial].
- `mask`: Boolean tensor, indicating valid fusion regions [S1, unofficial].

**Steps:**
1. **Initialize Accumulators:** Set `tsdf` to $-1$, `rgbs` to $0$, and `weights` to $1$ for all $N$ points [S1, unofficial].
2. **Iterate Views:** For each view in `viewpoint_stack`:
   a. Call `compute_sdf_perframe` to obtain SDF and RGB values for the current view's projected points [S1, unofficial].
   b. Flatten the SDF values into a single tensor [S1, unofficial].
   c. Determine the truncation threshold `sdf_trunc` [S1, unofficial].
      - If `inv_contraction` is provided:
        - Identify points outside the unit sphere: $||samples|| > 1$ [S1, unofficial].
        - For these points, scale the base truncation: $sdf\_trunc = \frac{5 \cdot voxel\_size}{2 - ||x||}$ [S1, unofficial].
        - For points inside or on the sphere, use $sdf\_trunc = 5 \cdot voxel\_size$ [S1, unofficial].
      - If `inv_contraction` is not provided:
        - Set $sdf\_trunc = 5 \cdot voxel\_size$ for all points [S1, unofficial].
   d. Update the mask: Include points where $SDF > -sdf\_trunc$ [S1, unofficial].
   e. Normalize SDF: $sdf_{norm} = \frac{SDF}{sdf\_trunc}$ [S1, unofficial].
   f. Clamp: $sdf_{norm} = \text{clamp}(sdf_{norm}, -1, 1)$ [S1, unofficial].
   g. Apply mask: Zero out values where mask is false [S1, unofficial].
   h. Update TSDF and RGB using weighted average:
      $$tsdf_{new} = \frac{tsdf_{old} \cdot w + sdf_{norm}}{w + 1}$$
      $$rgbs_{new} = \frac{rgbs_{old} \cdot w + rgb}{w + 1}$$
      $$w_{new} = w_{old} + 1$$
3. **Uncontract (Optional):** If `inv_contraction` was used, the caller logic handles uncontracting the samples before returning [S1, unofficial]. The fusion itself occurs in the contracted space [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def unbounded_tsdf_fusion(samples, sdf_values, rgb_values, voxel_size, viewpoint_stack, inv_contraction=None):
    N = len(samples)
    tsdf = [-1.0] * N
    rgbs = [[0.0, 0.0, 0.0] for _ in range(N)]
    weights = [1.0] * N

    for view in viewpoint_stack:
        current_sdf, current_rgb = compute_sdf_perframe(view, samples)

        norms = [math.sqrt(x**2 + y**2 + z**2) for x, y, z in samples]
        base_trunc = 5.0 * voxel_size

        if inv_contraction is not None:
            sdf_trunc = [base_trunc / (2.0 - n) if n > 1.0 else base_trunc for n in norms]
        else:
            sdf_trunc = [base_trunc] * N

        mask = [current_sdf[i] > -sdf_trunc[i] for i in range(N)]

        sdf_norm = [current_sdf[i] / sdf_trunc[i] for i in range(N)]
        sdf_norm = [max(-1.0, min(1.0, v)) for v in sdf_norm]
        sdf_norm = [v if mask[i] else 0.0 for i, v in enumerate(sdf_norm)]

        for i in range(N):
            w = weights[i]
            tsdf[i] = (tsdf[i] * w + sdf_norm[i]) / (w + 1.0)
            rgbs[i] = [(rgbs[i][c] * w + current_rgb[i][c]) / (w + 1.0) for c in range(3)]
            weights[i] = w + 1.0

    return tsdf, rgbs

def compute_sdf_perframe(view, samples):
    # Parent method: returns SDF and RGB for the current view's projected points.
    return view.sdf_values, view.rgb_values
```

**Edge Cases and Pitfalls:**
- **Precision:** Division by $(2 - ||x||)$ can become unstable as $||x||$ approaches $2$ [G]. The source notes do not specify a hard limit, but $||x|| > 1$ is the condition for scaling [S1, unofficial].
- **Boundary:** Points exactly on the truncation boundary ($SDF = -sdf\_trunc$) are excluded by the mask ($>$ not $\ge$) [S1, unofficial].
- **Uncontracted Space:** The fusion happens in contracted space [S1, unofficial]. Returning values in Euclidean space requires the caller to apply `inv_contraction` to the coordinates, not the TSDF values themselves [G].

## Subtopics

### [TSDF Dynamic Change Detection](25009-tsdf-dynamic-change-detection.md)
Maintains temporal consistency by selectively resetting voxel history only where camera observations have changed, preventing ghosting of static objects when dynamic objects move.

## Operating characteristics
- **Time Complexity:** Linear with respect to the number of points $N$ and the number of views $V$. Each view requires one pass through the points for SDF computation, masking, and weighted averaging [S1, unofficial].
- **Memory Complexity:** $O(N)$ for storing TSDF, RGB, and weights [S1, unofficial].
- **Strengths:** Handles unbounded scenes via contraction; adaptive truncation preserves detail near the origin while accommodating distant points [S1, unofficial].
- **Limitations:** Requires `inv_contraction` logic to be handled by the caller for final coordinate mapping; sensitive to the choice of `voxel_size` [G].

## Background
Originated in the context of 2D Gaussian Splatting for unbounded scene reconstruction [S1, unofficial]. The method is part of the training pipeline in [hbb1/2d-gaussian-splatting](https://github.com/hbb1/2d-gaussian-splatting), where it fuses SDF values from multiple viewpoints to create a consistent 3D representation [S1, unofficial].

## Sources
[S1] hbb1/2d-gaussian-splatting, https://github.com/hbb1/2d-gaussian-splatting, fetched 2026-10-27 (unofficial)
