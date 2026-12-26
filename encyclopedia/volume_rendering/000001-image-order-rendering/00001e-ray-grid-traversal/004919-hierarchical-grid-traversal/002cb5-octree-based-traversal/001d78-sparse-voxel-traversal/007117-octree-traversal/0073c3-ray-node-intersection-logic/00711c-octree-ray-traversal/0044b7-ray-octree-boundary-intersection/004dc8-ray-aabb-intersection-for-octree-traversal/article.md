# Ray-AABB Intersection for Octree Traversal

Also called: Ray-Parameter Function, Revelles, Urena and Lastra Octree Traversal

## Overview
This algorithm determines whether a ray intersects an axis-aligned bounding box (AABB) representing an octree node and prepares parameters for traversing its subtrees [S1, unofficial]. It distinguishes itself by normalizing the ray direction to be strictly positive through coordinate flipping, which simplifies the subsequent intersection logic and traversal order determination [S1, unofficial].

## How it works
**Inputs:** Ray origin $o$ and direction $d$ (3D vectors) [S1, unofficial]. Octree node bounds: minimum corner $\_min$, maximum corner $\_max$, and node size $\_size$ [S1, unofficial].

**Outputs:** Boolean indicating intersection [S1, unofficial]. If intersecting, calls `processSubtree` with entry/exit distances and a bitmask [S1, unofficial].

**Data Structures:** `a`: Unsigned integer bitmask (3 bits) indicating which axes were flipped [S1, unofficial]. `t0`: Vector of entry distances per axis [S1, unofficial]. `t1`: Vector of exit distances per axis [S1, unofficial]. `t`: Scalar tracking the maximum entry distance (closest entry point) [S1, unofficial].

**Steps:**
1. Initialize bitmask $a = 0$ [S1, unofficial].
2. Copy ray origin $o$ and direction $d$ [S1, unofficial].
3. For each axis $i \in \{0, 1, 2\}$: If $d[i] < 0$: Flip origin: $o[i] = \_max[i] - o[i]$ [G]. Negate direction: $d[i] = -d[i]$ [S1, unofficial]. Set bit $i$ in $a$: $a \ |= \ (1 \ll (2-i))$ [S1, unofficial]. Specifically: bit 2 (value 4) for axis 0, bit 1 (value 2) for axis 1, bit 0 (value 1) for axis 2 [S1, unofficial].
4. Compute entry distances: $t0 = (\_min - o) / d$ [S1, unofficial].
5. Compute exit distances: $t1 = (\_max - o) / d$ [S1, unofficial].
6. Initialize $t = \infty$ (maximum double value) [S1, unofficial].
7. Check intersection: If $\max(t0) < \min(t1)$ and $\min(t1) \ge 0$, the ray intersects the box [G]. Call `processSubtree(t0, t1, r, t, sd, a)` [S1, unofficial]. Otherwise, the algorithm returns false [S1, unofficial].

**Formulas:**
- Origin flip: $o[i] = \_max[i] - o[i]$ [G].
- Entry distance: $t0[i] = (\_min[i] - o[i]) / d[i]$ [S1, unofficial].
- Exit distance: $t1[i] = (\_max[i] - o[i]) / d[i]$ [S1, unofficial].
- Intersection condition: $\max(t0) < \min(t1)$ and $\min(t1) \ge 0$ [G].

**Parameters:** Not given in the sources.

**Edge cases and pitfalls:** Incorrect traversal logic or misinterpretation of $\_size$ can cause rendering artifacts, such as only the upper-right part of the image being rendered while the rest is rejected [S1, unofficial]. The source uses $\_size$ for the origin flip, but standard implementations use $\_max$; using $\_size = \_max - \_min$ or half-extents causes incorrect flips and rendering artifacts [S1, unofficial]. The formula $o[i] = \_max[i] - o[i]$ is standard for flipping coordinates relative to the box bounds when direction is negative [G]. Sources indicate ambiguity in $\_size$: it is either $\_size = \_max - \_min$ or $\_size = (\_max - \_min) / 2$ [S1, unofficial]. Zero direction components require special handling to avoid division by zero [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ray_aabb_intersect(oct_node, ray):
    a = 0
    o = [ray.origin[0], ray.origin[1], ray.origin[2]]
    d = [ray.direction[0], ray.direction[1], ray.direction[2]]
    
    if d[0] < 0:
        o[0] = oct_node._max[0] - o[0]
        d[0] = -d[0]
        a |= 4  # Bit 2
    
    if d[1] < 0:
        o[1] = oct_node._max[1] - o[1]
        d[1] = -d[1]
        a |= 2  # Bit 1
        
    if d[2] < 0:
        o[2] = oct_node._max[2] - o[2]
        d[2] = -d[2]
        a |= 1  # Bit 0
        
    t0 = [(oct_node._min[i] - o[i]) / d[i] for i in range(3)]
    t1 = [(oct_node._max[i] - o[i]) / d[i] for i in range(3)]
    
    t = float('inf')
    
    if max(t0) < min(t1) and min(t1) >= 0:
        return process_subtree(oct_node, ray, t, a)
    else:
        return False

def process_subtree(node, ray, t, a):
    # Standard octree traversal: visit children in order specified by bitmask a
    # a bit 2 (4) -> axis 0, bit 1 (2) -> axis 1, bit 0 (1) -> axis 2
    # Iterate over all 8 children, compute their AABBs, and recurse if intersecting
    for child_idx in range(8):
        child_min = [0.0, 0.0, 0.0]
        child_max = [0.0, 0.0, 0.0]
        for i in range(3):
            half = (node._max[i] - node._min[i]) / 2.0
            mid = node._min[i] + half
            if (child_idx >> i) & 1:
                child_min[i] = mid
                child_max[i] = node._max[i]
            else:
                child_min[i] = node._min[i]
                child_max[i] = mid
        
        # Check intersection with child AABB
        co = [ray.origin[0], ray.origin[1], ray.origin[2]]
        cd = [ray.direction[0], ray.direction[1], ray.direction[2]]
        ca = 0
        if cd[0] < 0:
            co[0] = child_max[0] - co[0]
            cd[0] = -cd[0]
            ca |= 4
        if cd[1] < 0:
            co[1] = child_max[1] - co[1]
            cd[1] = -cd[1]
            ca |= 2
        if cd[2] < 0:
            co[2] = child_max[2] - co[2]
            cd[2] = -cd[2]
            ca |= 1
            
        ct0 = [(child_min[i] - co[i]) / cd[i] for i in range(3)]
        ct1 = [(child_max[i] - co[i]) / cd[i] for i in range(3)]
        
        if max(ct0) < min(ct1) and min(ct1) < t:
            t = min(ct1)
            if not node.is_leaf():
                process_subtree(node.children[child_idx], ray, t, ca)
            else:
                # Process leaf intersection
                pass
    return t < float('inf')
```

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Strengths:** Simplifies traversal logic by ensuring positive ray directions, allowing consistent ordering of child node visits based on the bitmask [S1, unofficial].
- **Limitations:** Relies on correct interpretation of node size and bounds. Incorrect implementation can lead to significant rendering errors (e.g., missing image regions) [S1, unofficial].
- **When to use:** When traversing an octree where node bounds are axis-aligned and the traversal order needs to be determined by the ray's entry/exit points relative to the node's children [S1, unofficial].

## Background
This method implements the `ray_parameter` function from "An Efficient Parametric Algorithm for Octree Traversal" by Revelles, Ureña, and Lastra [S1, unofficial]. The cited implementation details and traversal pitfalls originate from a Stack Overflow discussion where a developer noted rendering artifacts and referenced a Google Groups thread regarding node size calculation [S1, unofficial].

## Sources
[S1] Only upper right part of image rendered when using octree, https://stackoverflow.com/questions/20808334/only-upper-right-part-of-image-rendered-when-using-octree, fetched 2026-10-24 (unofficial)
