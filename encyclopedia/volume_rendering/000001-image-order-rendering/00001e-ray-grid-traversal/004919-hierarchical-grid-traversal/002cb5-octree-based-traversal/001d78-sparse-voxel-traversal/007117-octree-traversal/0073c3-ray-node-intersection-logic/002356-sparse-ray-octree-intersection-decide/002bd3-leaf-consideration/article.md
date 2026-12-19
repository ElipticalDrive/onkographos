# Leaf Consideration
## Overview
Leaf Consideration processes an intersected leaf node during sparse ray-octree traversal to determine occlusion and record hit data [S1, unofficial]. It handles two structural cases: a pure leaf node with no further subdivision, and a leaf node containing 64 sub-nodes [S1, unofficial]. It serves as the termination condition for the ray traversal, providing the precise intersection data required for shading or pathfinding logic [S1, unofficial].
## How it works
**Inputs:** Ray (origin, direction), leaf node identifier, current best hit state, and traversal options (`return_payload_indices`) [S1, unofficial].
**Outputs:** Updated best hit state.

**Data Structures:**
*   `HitCandidate`: A struct containing:
    *   `hit` (`bool`): Indicates if a valid intersection was found [S1, unofficial].
    *   `leaf_id` (`std::int32_t`): The identifier of the leaf node [S1, unofficial].
    *   `t` (`float`): The distance along the ray to the intersection [S1, unofficial].
    *   `position` (`glm::vec3`): The 3D position of the intersection [S1, unofficial].
    *   `depth` (`std::int32_t`): The depth of the leaf node in the octree [S1, unofficial].

**Steps:**
1.  **Intersect Ray with Bounds:** Compute the intersection of the ray with the leaf node's AABB [S1, unofficial]. If there is no intersection, return immediately [S1, unofficial].
2.  **Create HitCandidate:** Construct a `HitCandidate` object [S1, unofficial]. Set `hit` to `true` [S1, unofficial]. Resolve `leaf_id` using `octree.leaf_payload_indices()[leaf_id]` if `options.return_payload_indices` is true, otherwise use the raw `leaf_id` [S1, unofficial]. Set `t` to `max(t_near, 0.0f)` [S1, unofficial]. Set `position` to `origin + direction * t` [S1, unofficial]. Set `depth` [S1, unofficial].
3.  **Compare and Update:** Call `is_better_hit(candidate, best)` [S1, unofficial]. If true, update `best` to `candidate` [S1, unofficial].

**Formulas:**
$$t = \max(t_{\text{near}}, 0.0)$$
$$\mathbf{p} = \mathbf{o} + \mathbf{d} \cdot t$$
where $\mathbf{o}$ is the ray origin, $\mathbf{d}$ is the ray direction, $t_{\text{near}}$ is the near intersection distance with the AABB, $t$ is the clamped distance, and $\mathbf{p}$ is the intersection position [S1, unofficial].

**Parameters:**
*   `kEpsilon`: Floating-point tolerance for equality comparison, typically $10^{-6}$ [G].

**Edge Cases:**
*   **Precision:** The comparison `abs(candidate.t - best.t) <= kEpsilon` handles floating-point precision issues when determining hit order [S1, unofficial].
*   **Ray Origin Inside Bounds:** When the ray starts inside the AABB, `t_near` becomes negative [G]. Clamping `t` to `max(t_near, 0.0)` ensures the intersection distance is non-negative [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
kEpsilon = 1e-6  # [G] Standard floating-point tolerance

def intersect_ray_aabb(origin, direction, aabb_min, aabb_max):
    tmin = float('-inf')
    tmax = float('inf')
    for i in range(3):
        if direction[i] == 0.0:
            if origin[i] < aabb_min[i] or origin[i] > aabb_max[i]:
                return None, None
        else:
            t1 = (aabb_min[i] - origin[i]) / direction[i]
            t2 = (aabb_max[i] - origin[i]) / direction[i]
            if t1 > t2:
                t1, t2 = t2, t1
            if t1 > tmin:
                tmin = t1
            if t2 < tmax:
                tmax = t2
            if tmin > tmax:
                return None, None
    return tmin, tmax

def leaf_consideration(ray_origin, ray_direction, aabb_min, aabb_max, leaf_id, current_best_hit, options, octree):
    t_near, t_far = intersect_ray_aabb(ray_origin, ray_direction, aabb_min, aabb_max)
    if t_near is None:
        return current_best_hit

    t = max(t_near, 0.0)
    position = [ray_origin[i] + ray_direction[i] * t for i in range(3)]

    if options.return_payload_indices:
        resolved_leaf_id = octree.leaf_payload_indices()[leaf_id]
    else:
        resolved_leaf_id = leaf_id

    candidate = {
        'hit': True,
        'leaf_id': resolved_leaf_id,
        't': t,
        'position': position,
        'depth': 0  # Not given in the sources.
    }

    if is_better_hit(candidate, current_best_hit):
        current_best_hit = candidate

    return current_best_hit

def is_better_hit(candidate, best):
    if candidate['t'] < best['t'] - kEpsilon:
        return True
    if abs(candidate['t'] - best['t']) <= kEpsilon:
        return candidate['leaf_id'] < best['leaf_id']
    return False
```
## Subtopics

### [Leaf Consideration (Occlusion and Hit Recording)](21483-leaf-consideration-occlusion-and-hit-recording.md)
Processes a leaf node intersected by a ray during sparse voxel octree traversal. It handles both pure leaf nodes and leaf nodes containing 64 sub-nodes. Choose this variant when precise occlusion status, closest hit point, normal, or occluded voxel counts within the node's extent are required for shading or pathfinding logic.

## Operating characteristics
Not given in the sources.
## Background
Not given in the sources.
## Sources
[S1] hectorpiteau/sparse-voxels, https://github.com/hectorpiteau/sparse-voxels, fetched 2026-10-24 (unofficial)
