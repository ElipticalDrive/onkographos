# Octree Partitioning for Sphere Tracing

Also called: Octree-based sphere tracing, Spatial partitioning with Lipschitz bounds

## Overview
Octree Partitioning for Sphere Tracing accelerates implicit surface rendering by recursively subdividing the domain into an octree [S1]. This partitioning allows the imposition of local bounds on Lipschitz constants, yielding tighter signed distance bounds and enabling the culling of nodes guaranteed not to intersect the surface [S1]. It builds on hierarchical spatial subdivision principles [G].

## How it works
**Inputs and Outputs:**
*   **Input:** A signed distance field (SDF) over a 3D domain, a ray origin $\mathbf{o}$, and a ray direction $\mathbf{d}$ [G].
*   **Output:** The intersection distance $t$ along the ray, or null if no intersection is found within the maximum distance [G].

**Data Structures:**
The domain is partitioned into an octree where each node represents a cubic cell [S1].
*   **Node Classification:** Nodes are classified as `Empty`, `Leaf`, or `Branch` [G].
*   **Lipschitz Bound:** Each node stores a local Lipschitz constant $L_{cell}$, representing the maximum gradient magnitude of the SDF within that cell's bounds [S1].
*   **Closest Object Index (Optional):** For unions of objects, nodes may store an index to the object closest to the cell [S1].

**Numbered Steps:**
1.  **Initialization:** Initialize the current traversal distance $t_{curr} = 0$ and set the current node to the octree root [G].
2.  **Ray-Node Intersection:** For the current node, compute the ray intersection with the node's Axis-Aligned Bounding Box (AABB) [G]. If the ray misses, skip the node and backtrack [G].
3.  **Lipschitz Culling:** Each chunk is treated individually, penalized only by the largest gradient within its bounds [S1]. If the calculated minimum distance exceeds the current ray step, the node is guaranteed not to intersect the surface and is culled [S1].
4.  **Traversal Logic:**
    *   **Empty Nodes:** Skip immediately. Calculate the exit time $t_{exit}$ to determine the next node to visit [G].
    *   **Branch Nodes:** Compare the ray intersection point to the node's midpoint to determine which of the 8 children to descend into [G].
    *   **Leaf Nodes:** Perform sphere tracing within the leaf cell. If the surface is found, return the intersection. If not, continue to the next cell [G].
5.  **Exit Calculation:** When a node is fully traversed or missed, calculate the exit time $t_{exit}$ for side $s$ in dimension $dim$ as:
    $$ t_{exit} = \frac{B - \mathbf{o}_{dim}}{\mathbf{d}_{dim}} $$
    where $B$ is the world-space bound value and $\mathbf{o}_{dim}$ is the ray origin component [G].
6.  **Backtracking:** If the ray exits a node, backtrack to the parent or sibling based on the exit side and ray direction [G].

**Formulas:**
*   **Closest Object Definition:** An object is closest to an octree cell if and only if it is the closest object to every point in the cell [S1].
*   **Triangle Inequality Check:** By the triangle inequality, an object is closest to a cell if the distance from the cell’s centroid to the object, plus the distance from the centroid to the cell corner, is still less than the distance from the centroid to any other object [S1]:
    $$ d(\text{centroid}, \text{object}) + d(\text{centroid}, \text{corner}) < d(\text{centroid}, \text{any\_other\_object}) $$

**Parameters:**
*   **Max Depth:** Not given in the sources.
*   **Lipschitz Constant:** Computed per cell as the maximum gradient magnitude within the cell bounds [S1].

**Edge Cases and Pitfalls:**
*   **No Closest Object:** Some cells may not have a closest object under the strict definition (closest to every point) [S1].
*   **Precision:** The method relies on accurate computation of Lipschitz constants; inaccurate bounds may lead to incorrect culling or missed intersections [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def octree_sphere_trace(ray_o, ray_d, max_t, root):
    if root is None: return None
    stack = [(root, 0.0, max_t)]
    t = 0.0
    while stack:
        node, t_enter, t_exit = stack.pop()
        if t_enter > t_exit: continue
        o_step = ray_o + ray_d * t
        t_min, t_max = ray_aabb_intersect(o_step, ray_d, node.aabb_min, node.aabb_max)
        if t_min > t_exit or t_max < t_enter: continue
        dist_to_centroid = distance(o_step, node.centroid)
        min_possible_hit = max(0.0, dist_to_centroid - node.radius)
        if min_possible_hit > t: continue
        if node.type == 'empty': continue
        elif node.type == 'branch':
            child_idx = get_child_index(o_step, node)
            child = node.children[child_idx]
            if child is not None: stack.append((child, t, t_exit))
        elif node.type == 'leaf':
            hit_t = sphere_trace_in_cell(o_step, ray_d, node)
            if hit_t is not None and hit_t < max_t: return hit_t
            t = max(t, t_enter)
    return None

def ray_aabb_intersect(o, d, bmin, bmax):
    t1 = (bmin[0] - o[0]) / d[0] if d[0] != 0 else float('-inf')
    t2 = (bmax[0] - o[0]) / d[0] if d[0] != 0 else float('inf')
    tmin = min(t1, t2); tmax = max(t1, t2)
    for i in range(1, 3):
        t1 = (bmin[i] - o[i]) / d[i] if d[i] != 0 else float('-inf')
        t2 = (bmax[i] - o[i]) / d[i] if d[i] != 0 else float('inf')
        tmin = max(tmin, min(t1, t2))
        tmax = min(tmax, max(t1, t2))
    return tmin, tmax

def get_child_index(o, node):
    idx = 0
    for i in range(3):
        if o[i] >= node.centroid[i]: idx |= (1 << i)
    return idx

def sphere_trace_in_cell(o, d, node):
    t = 0.0
    for _ in range(64):
        sdf = evaluate_sdf(o + d * t, node)
        if sdf < 1e-4: return t + o + d * t
        t += sdf
    return None
```

## Subtopics

### [Lipschitz Constant Based Ray Tracing](4065-lipschitz-constant-based-ray-tracing.md)
Lipschitz Constant Based Ray Tracing accelerates sphere tracing by partitioning the domain into an octree where each cell stores a local Lipschitz bound of the field function. This allows the ray tracer to cull empty or fully interior nodes without evaluating the implicit surface, solving the problem of slow convergence in regions with high gradient magnitudes. It differs from Segment Tracing by using static cell bounds rather than dynamic segment-specific bounds, making it susceptible to field function queries at every cell intersection.

## Operating characteristics
*   **Time Complexity:** Depends on the depth of the octree and the distribution of the surface [G]. In regions with high gradient magnitudes, it significantly reduces the number of function evaluations compared to uniform sphere tracing [S1].
*   **Memory Complexity:** Requires storing the octree structure and Lipschitz bounds for each node [G].
*   **Strengths:** Tighter signed distance bounds lead to faster convergence. Efficient culling of empty space and nodes that cannot intersect the surface [S1].
*   **Limitations:** Some cells may not have a closest object, complicating the handling of unions [S1].
*   **When to Use:** Ideal for rendering implicit surfaces with varying gradient magnitudes, where uniform sphere tracing would be inefficient [G].
*   **When Not to Use:** Not given in the sources.

## Background
Octree partitioning was originally used in the polygonization [Bloomenthal, 1989] and ray tracing [Kalra & Barr, 1989] of implicit surfaces [S1]. Kalra and Barr (1989) used the Lipschitz constant to cull octree nodes guaranteed not to intersect the implicit surface [S1]. Sphere tracing reaps the same benefits from spatial partitioning as did the root finding method in [Kalra & Barr, 1989] [S1]. The method allows the imposition of local bounds on Lipschitz constants, yielding tighter signed distance bounds and culling of nodes that cannot intersect the surface [S1].

## Sources
[S1] Sphere Tracing: A Geometric Method for the Antialiased Ray ..., https://www.researchgate.net/publication/2792108_Sphere_Tracing_A_Geometric_Method_for_the_Antialiased_Ray_Tracing_of_Implicit_Surfaces, fetched 2026-10-27
