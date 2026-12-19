# Scene SDF Evaluation

Also called: SDF Scene Composition, Signed Distance Function (SDF) Scene Composition

## Overview
Scene SDF Evaluation computes the signed distance from a query point to the nearest surface in a composite scene by taking the minimum of the distances returned by individual primitive SDFs [S1, S2, unofficial]. It combines multiple SDFs into a single queryable field for scenes with multiple objects [S2, unofficial].

## How it works
**Inputs:**
- A list of primitive SDF functions $P_i(\mathbf{x})$, each returning the distance to its respective shape [S1, S2, unofficial].
- A list of transformation matrices $T_i$ mapping the query point $\mathbf{x}$ from world space to the local space of each primitive [S2, unofficial].
- Optional bounding sphere radius $r$ for background occlusion [S3, unofficial].

**Outputs:**
- A scalar value $d_{scene}(\mathbf{x})$ representing the distance to the nearest object in the scene [S1, S2, unofficial].

**Data Structures:**
- `sdfs`: List of callable objects or functions, each implementing $P_i(\mathbf{x})$ [S1, S2, unofficial].
- `transforms`: List of transformation matrices or stacks of matrices, one per SDF, used to transform $\mathbf{x}$ into the local coordinate system of each primitive [S2, unofficial].
- `r`: Float, the radius of the scene bounding sphere (typically $r=3$) [S3, unofficial].

**Steps:**
1. Initialize `min_dist` to a large value, typically `MAX_SIGNED_DISTANCE` (e.g., 10000.0) [S1, unofficial].
2. For each primitive $i$ from $0$ to $N-1$:
   a. Transform the query point $\mathbf{x}$ to the local space of primitive $i$: $\mathbf{x}_i = T_i^{-1} \mathbf{x}$ [S2, unofficial].
   b. Evaluate the primitive's SDF: $d_i = P_i(\mathbf{x}_i)$ [S1, S2, unofficial].
   c. Update the minimum distance: `min_dist` = $\min(\text{min\_dist}, d_i)$ [S1, unofficial].
3. If a bounding sphere is defined, compute the distance to the bounding sphere boundary: $d_{bound} = r - \|\mathbf{x}\|_2$ [S3, unofficial].
4. Clamp the result to ensure rays that do not intersect any surface are occluded: $d_{scene}(\mathbf{x}) = \min(\text{min\_dist}, d_{bound})$ [S3, unofficial].
5. Return $d_{scene}(\mathbf{x})$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def evaluate_scene_sdf(x, sdfs, transforms, r=None):
    """
    Evaluate the signed distance to the nearest object in the scene.
    
    Args:
        x: Query point (Vec3).
        sdfs: List of SDF functions [P_0, P_1, ...].
        transforms: List of transformation matrices [T_0, T_1, ...].
        r: Radius of the bounding sphere for background occlusion.
    
    Returns:
        Signed distance to the nearest surface.
    """
    min_dist = 10000.0  # MAX_SIGNED_DISTANCE [S1, unofficial]
    
    for i in range(len(sdfs)):
        x_local = transforms[i].inverse() @ x
        d_i = sdfs[i](x_local)
        if d_i < min_dist:
            min_dist = d_i
            
    if r is not None:
        dist_to_boundary = r - x.length()
        if dist_to_boundary < min_dist:
            min_dist = dist_to_boundary
            
    return min_dist
```

**Parameters:**
- `MAX_SIGNED_DISTANCE`: Initial value for `min_dist`. Typical value: 10000.0 [S1, unofficial].
- `r`: Bounding sphere radius. Typical value: 3.0 [S3, unofficial].
- `M`: Maximal ray sample depth. Set to $2r$ [S3, unofficial].

**Edge Cases and Pitfalls:**
- **Overlapping Objects:** If objects overlap or share faces, artifacts may occur in determining interior-ness [S2, unofficial].
- **Non-intersecting Rays:** Rays that do not intersect any surface must be occluded ($O(\infty)=1$) [S3, unofficial].
- **Precision:** Standard floating-point arithmetic is used for distance comparisons and transformations [G].

## Subtopics

### Composed SDF
Combines multiple SDFs into a single queryable SDF, useful for scenes with multiple objects [S2, unofficial]. It allows for the construction of complex geometries by stacking transforms and SDFs [S2, unofficial]. Objects should not overlap or share faces, otherwise there will be artifacts in the SDF query in determining interior-ness [S2, unofficial].

### Bounded SDF
A variant that ensures $O(\infty)=1$ by clamping the SDF with the distance to a bounding sphere boundary [S3, unofficial]. The formula is $d_\Omega(\mathbf{x}) = \min\{d(\mathbf{x}), r - \|\mathbf{x}\|_2\}$, where $r$ is the scene bounding sphere radius (typically $r=3$) [S3, unofficial]. The maximal ray sample depth $M$ is set to $2r$ [S3, unofficial]. This handles rays that do not intersect any surface by treating them as occluded [S3, unofficial].

## Operating characteristics
- **Time Complexity:** $O(N)$, where $N$ is the number of primitives in the scene [S1, S2, unofficial].
- **Memory Complexity:** $O(N)$ to store the list of SDFs and transforms [S2, unofficial].
- **Strengths:** Simple to implement, efficient for scenes with a moderate number of primitives, supports sharp unions [S1, S2, unofficial].
- **Limitations:** Performance degrades linearly with the number of primitives [S1, unofficial]. Overlapping objects can cause artifacts [S2, unofficial].
- **When to Use:** Suitable for scenes with a small to moderate number of primitives where sharp edges are desired [S1, S2, unofficial].
- **When Not to Use:** Not suitable for scenes with a very large number of primitives due to linear time complexity [S1, unofficial].

## Background
Scene SDF Evaluation is a fundamental technique in procedural modeling and ray marching, allowing for the representation of complex scenes as a single distance field [S1, S2, unofficial]. The technique is implemented in real-time ray marchers [S1, unofficial] and robotics simulation frameworks [S2, unofficial]. The use of bounding spheres for background occlusion was introduced in [Volume Rendering of Neural Implicit Surfaces] [S3, unofficial].

## Sources
[S1] unfinishedprogram/ray-marcher, https://github.com/unfinishedprogram/ray-marcher, fetched 2026-10-26 (unofficial)
[S2] GitHub - UM-ARM-Lab/pytorch_volumetric: Volumetric structures such as ..., https://github.com/UM-ARM-Lab/pytorch_volumetric, fetched 2026-10-30 (unofficial)
[S3] Volume Rendering of Neural Implicit Surfaces, https://doi.org/10.48550/arxiv.2106.12052, fetched 2026-10-26 (unofficial)
