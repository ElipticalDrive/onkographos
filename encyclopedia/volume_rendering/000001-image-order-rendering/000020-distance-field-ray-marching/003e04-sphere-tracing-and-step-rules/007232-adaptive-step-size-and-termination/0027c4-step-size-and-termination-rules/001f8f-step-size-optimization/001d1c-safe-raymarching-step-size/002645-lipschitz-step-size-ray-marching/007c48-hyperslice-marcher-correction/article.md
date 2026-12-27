# Hyperslice Marcher Correction

Also called: hyperslice4d kernel fix, silhouette dimple elimination

## Overview
Hyperslice Marcher Correction is a set of algorithmic fixes for the 4D hyperslice ray marching kernel that eliminates silhouette dimples, incorrect floor classification, and horizon banding artifacts [S1, unofficial]. It differs from standard Lipschitz step sizing by introducing a strict under-step factor, decoupling normal estimation from the combined scene SDF, and replacing heuristic-based floor detection with explicit primitive-kind tracking [S1, unofficial].

## How it works
The method corrects four failure modes in the ray marching loop: step size overshooting, normal contamination, iteration starvation, and semantic misclassification.

### Inputs and Outputs
*   **Inputs**: Ray origin `ro`, ray direction `rd`, scene SDF tree, body indices (if applicable).
*   **Outputs**: Hit point `p_hit`, hit distance `t`, surface normal `n`, primitive kind `kind`, and boolean `hit`.

### Data Structures
*   `RyeSceneHit`: Struct containing:
    *   `dist`: `float` (SDF value at hit point).
    *   `kind`: `enum` (Primitive type, e.g., `RYE_PRIM_HALFSPACE4D`, `RYE_PRIM_OTHER`).
*   `RyeScene`: SDF tree structure supporting union, intersection, and difference operations.

### Parameters
*   `hit_eps`: `0.001` (Surface proximity threshold).
*   `min_step`: `0.0001` (1/10 of `hit_eps`).
*   `under_step_factor`: `0.85`.
*   `max_iterations`: `384`.
*   `far_clip_base`: `60.0`.

### Algorithm Steps

1.  **Scene Query Wrapper**: Implement `rye_scene_at(p3)` to walk the SDF tree. This function must return a `RyeSceneHit` struct containing both the distance `dist` and the primitive `kind` of the closest leaf. The `kind` tracking logic is:
    *   **Union**: Pick the leaf with the smaller distance.
    *   **Intersection**: Pick the leaf with the larger distance (the boundary leaf).
    *   **Difference**: Return `RYE_PRIM_OTHER`.
    *   `rye_scene_sdf(p3)` becomes a thin wrapper returning `rye_scene_at(p3).dist` [S1, unofficial].

2.  **Analytical Bound Calculation**: Implement `rye_scene_max_t(ro, rd)` to walk `HalfSpace4D` leaves and return the analytical ray-plane intersection bound. This is used to cap the march for shallow rays [S1, unofficial].

3.  **Body SDF Isolation**: Implement `rye_body_sdf_at(p3, body_idx)` to compute the SDF for a single specific body at position `p3`. This isolates the gradient for normal estimation [S1, unofficial].

4.  **Normal Estimation Dispatch**: In `estimate_normal(p, body_idx)`:
    *   If the hit is a **static scene** primitive, sample only `rye_scene_sdf` using central differences.
    *   If the hit is a **body**, sample only `rye_body_sdf_at(_, body_idx)` using central differences.
    *   *Rationale*: Sampling the combined SDF blends gradients between polytopes and the floor near silhouette edges, causing contaminated normals [S1, unofficial].

5.  **Floor Classification**: Classify the floor by checking if `rye_scene_at(p_hit).kind == RYE_PRIM_HALFSPACE4D`. Do not use the normal-based heuristic `n.y > 0.95`, which incorrectly identifies sphere tops as floor [S1, unofficial].

6.  **Ray Marching Loop**:
    *   Initialize `t = 0.0`.
    *   Loop while `t < far_clip` and `iterations < max_iterations`:
        *   Query `hit = rye_scene_at(ro + rd * t)`.
        *   If `hit.dist < hit_eps`: Break (Hit).
        *   Calculate step size: `step = max(hit.dist * under_step_factor, min_step)`.
        *   Update: `t += step`.
        *   Increment `iterations`.
    *   *Rationale*: The previous step size `max(d, 0.005)` caused overshooting because polytope SDFs are Lipschitz-1 lower bounds but not tight. The under-step factor `0.85` prevents near-tangent rays from skipping the surface [S1, unofficial]. The `min_step` reduction from `0.005` to `0.0001` prevents stepping past the surface clearance when `d` is in `(0.001, 0.005)` [S1, unofficial].

7.  **Far Clip Capping**: Set the marcher far-clip distance to `min(60.0, rye_scene_max_t(ro, rd) + 1.0)`. This caps shallow rays that would otherwise require excessive iterations to reach the floor, preventing horizon banding [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def hyperslice_march(ro, rd, scene, bodies):
    """
    Ray marcher with hyperslice corrections.
    """
    hit_eps = 0.001
    min_step = 0.0001
    under_step_factor = 0.85
    max_iterations = 384
    far_clip_base = 60.0
    
    # Calculate analytical bound for shallow rays
    max_t_analytical = rye_scene_max_t(ro, rd)
    far_clip = min(far_clip_base, max_t_analytical + 1.0)
    
    t = 0.0
    iterations = 0
    
    while t < far_clip and iterations < max_iterations:
        # Query scene for distance and kind
        hit = rye_scene_at(ro + rd * t)
        dist = hit.dist
        kind = hit.kind
        
        # Check for surface hit
        if dist < hit_eps:
            # Estimate normal based on kind to avoid gradient blending
            if kind == RYE_PRIM_HALFSPACE4D:
                # Static scene hit: sample combined SDF
                n = estimate_normal_scene(ro + rd * t)
            else:
                # Body hit: sample specific body SDF
                # Note: body_idx logic depends on scene structure; 
                # here we assume rye_scene_at provides context or we track it.
                # For simplicity, assuming we can identify the body index 
                # from the hit or scene traversal.
                body_idx = get_body_index_from_hit(hit)
                n = estimate_normal_body(ro + rd * t, body_idx)
            
            return {
                "hit": True,
                "t": t,
                "p": ro + rd * t,
                "n": n,
                "kind": kind
            }
        
        # Calculate step size with under-step factor and min_step guard
        step = max(dist * under_step_factor, min_step)
        
        t += step
        iterations += 1
        
    return {"hit": False}

def rye_scene_at(p3):
    """
    Walks the SDF tree, returning distance and primitive kind.
    """
    # Implementation details of tree walk omitted, 
    # but must track 'kind' according to boolean op rules:
    # Union: min dist leaf
    # Intersection: max dist leaf
    # Difference: RYE_PRIM_OTHER
    pass

def rye_scene_max_t(ro, rd):
    """
    Walks HalfSpace4D leaves to find analytical ray-plane intersection bound.
    """
    # Analytical calculation for 4D half-space intersection
    pass

def estimate_normal_scene(p):
    """
    Central difference on combined rye_scene_sdf.
    """
    eps = 0.001
    dx = rye_scene_sdf(p + vec4(eps, 0, 0, 0)) - rye_scene_sdf(p - vec4(eps, 0, 0, 0))
    dy = rye_scene_sdf(p + vec4(0, eps, 0, 0)) - rye_scene_sdf(p - vec4(0, eps, 0, 0))
    dz = rye_scene_sdf(p + vec4(0, 0, eps, 0)) - rye_scene_sdf(p - vec4(0, 0, eps, 0))
    dw = rye_scene_sdf(p + vec4(0, 0, 0, eps)) - rye_scene_sdf(p - vec4(0, 0, 0, eps))
    return normalize(vec4(dx, dy, dz, dw))

def estimate_normal_body(p, body_idx):
    """
    Central difference on single body SDF.
    """
    eps = 0.001
    dx = rye_body_sdf_at(p + vec4(eps, 0, 0, 0), body_idx) - rye_body_sdf_at(p - vec4(eps, 0, 0, 0), body_idx)
    dy = rye_body_sdf_at(p + vec4(0, eps, 0, 0), body_idx) - rye_body_sdf_at(p - vec4(0, eps, 0, 0), body_idx)
    dz = rye_body_sdf_at(p + vec4(0, 0, eps, 0), body_idx) - rye_body_sdf_at(p - vec4(0, 0, eps, 0), body_idx)
    dw = rye_body_sdf_at(p + vec4(0, 0, 0, eps), body_idx) - rye_body_sdf_at(p - vec4(0, 0, 0, eps), body_idx)
    return normalize(vec4(dx, dy, dz, dw))

def rye_body_sdf_at(p3, body_idx):
    """
    Computes SDF for a single body.
    """
    pass
```

### Edge Cases and Pitfalls
*   **Silhouette Dimples**: Occur when `d` is in `(0.001, 0.005)` and `min_step` is too large. Using `min_step = 0.0001` prevents stepping past the surface clearance [S1, unofficial].
*   **Overshooting**: Polytope SDFs (pentatope, cell16, cell24) are Lipschitz-1 lower bounds but not tight. Without the `0.85` under-step factor, near-tangent rays overshoot [S1, unofficial].
*   **Normal Contamination**: Sampling the combined SDF near silhouette edges blends gradients between polytopes and the floor. Isolating the body SDF for body hits prevents this [S1, unofficial].
*   **Iteration Starvation**: Tangent-grazing rays converge by ~15% per iteration. A cap of 192 is insufficient; 384 is required for typical scene depths [S1, unofficial].
*   **Horizon Banding**: Near-horizontal rays (`rd.y` small) take >900 iterations to reach the floor. Capping the far clip at `min(60.0, analytical_bound + 1.0)` prevents these rays from running out of iterations and returning sky [S1, unofficial].
*   **Floor Misclassification**: The heuristic `n.y > 0.95` fails for sphere tops. Using `kind == RYE_PRIM_HALFSPACE4D` is robust [S1, unofficial].

## Operating characteristics
*   **Time Complexity**: $O(I)$, where $I$ is the number of iterations. The cap is fixed at 384.
*   **Memory Complexity**: $O(1)$ additional memory per ray, excluding the scene SDF tree.
*   **Performance**: The correction eliminates visual artifacts (dimples, banding) without significant performance overhead, as the iteration cap is only moderately increased from 192 to 384. The analytical far-clip capping reduces iterations for shallow rays [S1, unofficial].
*   **Strengths**: Robust against silhouette artifacts, correct floor classification, no horizon banding.
*   **Limitations**: Requires explicit primitive-kind tracking in the SDF tree, which adds complexity to the scene representation.

## Background
The Hyperslice Marcher Correction was introduced by throgsoft in May 2026 as part of the `loam` project (PR #46) to fix issue #17 in the `hyperslice4d` kernel [S1, unofficial]. It addresses specific bugs in a 4D ray marching implementation where standard Lipschitz step sizing and heuristic-based classification failed for complex polytope scenes.

## Sources
[S1] fix(rye-render): hyperslice marcher correctness; eliminate silhouette dimples (issue #17), https://github.com/throgsoft/loam/pull/46, fetched 2026-11-08 (unofficial)
