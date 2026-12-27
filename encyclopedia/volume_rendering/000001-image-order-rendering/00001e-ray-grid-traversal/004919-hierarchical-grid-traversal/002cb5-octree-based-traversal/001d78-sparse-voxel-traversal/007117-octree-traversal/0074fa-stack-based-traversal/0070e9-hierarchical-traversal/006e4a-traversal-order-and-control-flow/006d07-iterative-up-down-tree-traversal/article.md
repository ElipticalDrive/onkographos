# Iterative Up-Down Tree Traversal

Also called: Iterative ascent-descent traversal, Up-Down method

## Overview
Iterative Up-Down Tree Traversal is a hierarchical grid traversal algorithm for octrees that avoids restarting the search from the root node when transitioning between cells [S1]. It leverages the current node's position awareness to determine if the next cell is a sibling or child, and if not, it ascends the tree until an internal transition is found, then descends to the leaf [S1]. Unlike the standard top-down method which starts the search from the root node for every transition, this method uses local tree structure knowledge to minimize traversal distance, avoiding the overhead of root-to-leaf searches for non-internal transitions [S1].

## How it works
**Inputs:** Ray $R(t) = \mathbf{o} + t\mathbf{d}$, hierarchical octree $\mathcal{H}$ with parent pointers, current node $N_{curr}$, and current ray interval $[t_{entry}, t_{exit}]$ [S1, G].
**Outputs:** Next intersected leaf node $N_{leaf}$ and updated ray interval $[t_{entry}, t_{exit}]$ [S1, G].
**Data Structures:** Each node stores axis-aligned bounding box (AABB) bounds, a leaf flag, child pointers (if internal), and a parent pointer [S1, G].
**Definitions:** An internal transition occurs when the ray crosses a cell wall that does not leave the parent cell's bounds [S1]. An external transition occurs when the ray exits the parent cell's bounds [S1].
**Algorithm Steps:**
1. Check if the transition through the current cell wall is an internal transition [S1].
2. If internal, identify the next cell as a sibling or a child of that sibling [S1].
3. If not internal, iteratively move up the tree from the current node until an internal transition is found [S1].
4. Once an internal transition is identified, iteratively descend the tree from that node until a leaf node is reached [S1].

**Pseudocode:**
```python
def iterative_up_down_traversal(ray_origin, ray_dir, current_node, t_entry, t_exit):
    def ray_aabb_intersect(origin, direction, min_b, max_b):
        t_min, t_max = -float('inf'), float('inf')
        for i in range(3):
            if abs(direction[i]) < 1e-9:
                if origin[i] < min_b[i] or origin[i] > max_b[i]:
                    return None
            else:
                t1 = (min_b[i] - origin[i]) / direction[i]
                t2 = (max_b[i] - origin[i]) / direction[i]
                if t1 > t2: t1, t2 = t2, t1
                t_min = max(t_min, t1)
                t_max = min(t_max, t2)
        if t_min > t_max: return None
        return t_min, t_max

    def point_in_aabb(point, min_b, max_b):
        return (min_b[0] <= point[0] <= max_b[0] and
                min_b[1] <= point[1] <= max_b[1] and
                min_b[2] <= point[2] <= max_b[2])

    node = current_node
    while True:
        t_in, t_out = ray_aabb_intersect(ray_origin, ray_dir, node.aabb_min, node.aabb_max)
        if t_in is None: return None, t_entry, t_exit

        exit_point = [ray_origin[i] + t_out * ray_dir[i] for i in range(3)]

        is_internal = False
        if node.parent is not None:
            if point_in_aabb(exit_point, node.parent.aabb_min, node.parent.aabb_max):
                is_internal = True

        if is_internal:
            exit_axis = 0
            max_dir = 0
            for i in range(3):
                if abs(ray_dir[i]) > max_dir:
                    max_dir = abs(ray_dir[i])
                    exit_axis = i
            sibling = node.siblings[exit_axis]
            if sibling.is_leaf:
                node = sibling
                break
            else:
                node = sibling
                while not node.is_leaf:
                    best_child = None
                    min_t = float('inf')
                    for child in node.children:
                        ct_in, _ = ray_aabb_intersect(ray_origin, ray_dir, child.aabb_min, child.aabb_max)
                        if ct_in is not None and ct_in > t_out - 1e-9 and ct_in < min_t:
                            min_t = ct_in
                            best_child = child
                    node = best_child
                break
        else:
            if node.parent is None:
                break
            node = node.parent
    return node, t_in, t_out
```

**Parameters:** Implementation complexity is high, described as the most complex of the three presented methods [S1]. Memory overhead is zero [S1]. Additional computations are zero [S1].
**Edge Cases and Pitfalls:** Root handling requires restarting from the root if ascent reaches it without an internal transition [G]. Floating-point precision errors in boundary checks may misclassify transitions, requiring epsilon tolerances [G]. Rays tangent to cell walls require robust intersection tests to avoid ambiguous classifications [G].

## Operating characteristics
Time complexity depends on tree depth and the number of ascents and descents [G]. In the best case with internal transitions, it is $O(1)$ per step due to direct sibling lookup [G]. In the worst case, it requires $O(D)$ ascents and $O(D)$ descents, where $D$ is the tree depth [G]. Memory complexity is $O(1)$ additional memory, relying solely on existing tree pointers [S1]. Strengths include zero memory overhead, zero additional computations, and applicability to both regular and barycentric octree grids [S1]. Limitations center on high implementation complexity [S1]. It is suitable for memory-constrained environments and regular or barycentric grids [S1]. It is not recommended when implementation simplicity is prioritized over traversal efficiency [G].

## Background
The method originates from Monte Carlo radiative transfer simulations using hierarchical octrees [S1]. It was developed as an alternative to the standard top-down method and the two-pass hierarchy traversal method [S1]. It is applied in 3D Monte Carlo radiative transfer simulations [S1].

## Sources
[S1] Using hierarchical octrees in Monte Carlo radiative transfer simulations, https://doi.org/10.1051/0004-6361/201220854, fetched 2026-10-24
