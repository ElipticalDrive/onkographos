# Nearest Neighbor SDF Tree Traversal

Also called: SDF Tree Query

## Overview
Nearest Neighbor SDF Tree Traversal is an algorithm for computing the signed distance from a query point to a scene represented by a hierarchical Signed Distance Function (SDF) tree [S1, unofficial]. It solves the problem of efficiently evaluating complex, potentially infinite or large-scale SDF scenes by traversing a dual-buffer structure (downtree and uptree) that supports boolean operations and geometric primitives [S1, unofficial]. Unlike standard octree traversal which samples voxel data, this method computes exact or approximate analytical distances using union pruning and continuous axis-aligned (CAA) cloning, making it suitable for ray marching in implicit surface rendering [S1, unofficial].

## How it works
The algorithm maintains a stack of frames, one per tree level, to track the state of the traversal [S1, unofficial]. It processes the downtree (structural hierarchy) and uptree (operation evaluation) in a single pass, using pruning to skip irrelevant subtrees [S1, unofficial].

### Inputs and Outputs
- **Input**: A query point $\mathbf{p}$ in world space; a hierarchical SDF tree structure containing `downtree_buffer` and `uptree_buffer` [S1, unofficial].
- **Output**: The signed distance $d$ from $\mathbf{p}$ to the scene surface [S1, unofficial].

### Data Structures
The core state is held in a `LevelStackEntry` array (`point_stack`), indexed by tree level [S1, unofficial].

**LevelStackEntry Layout**:
- `branch_points`: `[Vec4; 2]` (or `[Point; 2]`) [S1, unofficial]. Stores the current query point and a secondary point for branching logic [S1, unofficial].
- `branch_dists`: `[f32; 2]` (or `[f64; 2]`) [S1, unofficial]. Stores the computed distance for the left and right branches of the current node [S1, unofficial]. Initialized to $\infty$ [S1, unofficial].
- `fill_idx`: `usize` [S1, unofficial]. Index into `branch_dists` indicating how many valid distance values are stored for the current level [S1, unofficial].

**Tree Node Layout (Downtree Block)**:
- `level`: `u32` [S1, unofficial]. Depth in the tree [S1, unofficial].
- `len`: `usize` [S1, unofficial]. Number of subsequent uptree blocks associated with this node [S1, unofficial].
- `parent_is_union`: `bool` [S1, unofficial]. Flag indicating if the parent node is a union operation (enables pruning) [S1, unofficial].
- `is_primitive`: `bool` [S1, unofficial]. True if this node represents a geometric primitive (e.g., sphere) [S1, unofficial].
- `op_code`: `u32` [S1, unofficial]. Operation type (e.g., union, intersection, primitive type) [S1, unofficial].
- `op_specific`: Struct containing operation parameters (e.g., smooth radius, CAA clone vectors) [S1, unofficial].
- `bounding_box`: `SdfBoundingBox` [S1, unofficial]. Axis-aligned or oriented bounding box of the node [S1, unofficial].
- `other_box`: `SdfBoundingBox` [S1, unofficial]. The bounding box of the sibling node in a binary operation (used for pruning) [S1, unofficial].

**Tree Node Layout (Uptree Block)**:
- `level`: `u32` [S1, unofficial]. Depth in the tree [S1, unofficial].
- `op_code`: `u32` [S1, unofficial]. Operation type (e.g., union, intersection) [S1, unofficial].
- `op_specific`: Struct containing operation parameters (e.g., `smooth_radius` for smooth unions) [S1, unofficial].

### Numbered Steps

1.  **Initialization**:
    - Set `dt_index = 0`, `ut_index = 0`, `last_dt_level = 0` [S1, unofficial].
    - Initialize `point_stack[1]` (root level):
        - `branch_points = [point, Vec4::ZERO]` [S1, unofficial].
        - `branch_dists = [INFINITY, INFINITY]` [S1, unofficial].
        - `fill_idx = 0` [S1, unofficial].
    - Initialize `last_ut_level = u32::MAX` (or equivalent max value) [S1, unofficial].

2.  **Main Traversal Loop**:
    While `dt_index < sdf_tree.downtree_buffer_len`:
    a.  **Read Downtree Block**:
        Let `dt_block = sdf_tree.downtree_buffer[dt_index]` [S1, unofficial].
        Let `dt_point = point_stack[dt_block.level].branch_points[0]` [S1, unofficial].

    b.  **Union Pruning**:
        If `dt_block.parent_is_union` is true:
        - Compute `this_mindist = mindist(dt_block.bounding_box, dt_point)` [S1, unofficial].
        - Compute `maxdist_sibling = maxdist(dt_block.other_box, dt_point)` [S1, unofficial].
        - If `this_mindist > 0` AND (`this_mindist > dt_ut_prune_cmp` OR `this_mindist > maxdist_sibling`):
            - Skip this subtree:
                - `dt_index += 1 + dt_block.len` [S1, unofficial].
                - `ut_index += 1 + dt_block.len` [S1, unofficial].
                - Continue to next iteration [S1, unofficial].

    c.  **Uptree Propagation**:
        If `dt_block.level < last_dt_level`:
        - Enter loop to process pending uptree blocks:
            - Let `ut_block = sdf_tree.uptree_buffer[ut_index]` [S1, unofficial].
            - If `ut_block.level >= last_ut_level`, break loop [S1, unofficial].
            - Let `child_frame = point_stack[ut_block.level + 1]` [S1, unofficial].
            - Let `lbranch_dist = child_frame.branch_dists[0]` [S1, unofficial].
            - Let `rbranch_dist = child_frame.branch_dists[1]` [S1, unofficial].
            - Let `ut_frame = point_stack[ut_block.level]` [S1, unofficial].
            - Compute `result = uptree_dispatch(ut_block.op_code, ut_block.op_specific, lbranch_dist, rbranch_dist)` [S1, unofficial].
            - Store `ut_frame.branch_dists[ut_frame.fill_idx] = result` [S1, unofficial].
            - Increment `ut_frame.fill_idx` [S1, unofficial].
            - Update `last_ut_level = ut_block.level` [S1, unofficial].
            - Increment `ut_index` [S1, unofficial].

    d.  **Primitive Case**:
        If `dt_block.is_primitive`:
        - Let `this_frame = point_stack[dt_block.level]` [S1, unofficial].
        - Compute local point: $\mathbf{p}_{local} = M^{-1} \mathbf{p}$, where $M$ is `dt_block.bounding_box.trans_inverse` [S1, unofficial].
        - Compute distance: `dist = prim_dispatch(dt_block.op_code, dt_block.op_specific, p_local)` [S1, unofficial].
        - Store `this_frame.branch_dists[this_frame.fill_idx] = dist` [S1, unofficial].
        - Increment `this_frame.fill_idx` [S1, unofficial].
        - Increment `ut_index` [S1, unofficial].

    e.  **Non-Primitive Case**:
        If not primitive:
        - Let `child_frame = point_stack[dt_block.level + 1]` [S1, unofficial].
        - Compute child points: `child_points = downtree_dispatch(dt_block.op_code, dt_block.op_specific, dt_block.bounding_box.trans_inverse * dt_point)` [S1, unofficial].
        - Store `child_frame.branch_points = child_points` [S1, unofficial].
        - Reset `child_frame.fill_idx = 0` [S1, unofficial].
        - Reset `child_frame.branch_dists = [INFINITY, INFINITY]` [S1, unofficial].

    f.  **Increment**:
        - Update `last_dt_level = dt_block.level` [S1, unofficial].
        - Increment `dt_index` [S1, unofficial].

3.  **Finish Propagation**:
    While `ut_index < sdf_tree.uptree_buffer_len`:
    - Repeat steps 2c (Uptree Propagation) logic for remaining uptree blocks [S1, unofficial].

4.  **Return Result**:
    - Return `point_stack[1].branch_dists[0]` [S1, unofficial].

### Formulas

**Mindist for Bounding Box**:
Computes the distance from point $\mathbf{p}$ to bounding box defined by matrix $M$ and scale $s$ [S1, unofficial].
$$
\mathbf{q}_{local} = (|M^{-1}\mathbf{p}| - 1.0) \cdot s
$$
$$
d = \max(0, \|\mathbf{q}_{local}\|) + \max(0, \max(q_x, q_y, q_z)) \cdot \min(0, 1)
$$
Specific implementation from source:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
q_local = (trans.abs() - 1.0) * bbox.scale
d = q_local.max(0).length() + q_local.x.max(q_local.y.max(q_local.z)).min(0.0)
```

**Sphere Primitive Distance**:
$$
d = \|\mathbf{p}_{local}\| - r
$$
where $\mathbf{p}_{local}$ is the point in the primitive's local space and $r$ is the radius [S1, unofficial].

**CAA Clone Downtree Transform**:
Used for cloning geometry along a lattice [S1, unofficial].
$$
\mathbf{p}_{new} = \mathbf{p} - \mathbf{d} \cdot \text{round}\left(\frac{\mathbf{p}}{\mathbf{d}}\right) \cdot \text{clamp}\left(\frac{\mathbf{p}}{\mathbf{d}}, \mathbf{n}, \mathbf{p}\right)
$$
where $\mathbf{d}$ is displacement (lattice spacing), $\mathbf{n}$ is neg_limit, $\mathbf{p}$ is pos_limit [S1, unofficial].
Implementation:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
point - op_specific.vec4s[0] * (point / op_specific.vec4s[0]).round().clamp(op_specific.vec4s[1], op_specific.vec4s[2])
```

### Parameters
- **SdfUnion smooth_radius**: Stored in `op_specific.floats[0]` [S1, unofficial]. Controls the blending radius for smooth unions [S1, unofficial].
- **SdfCaaClone displacement**: `Vec3` [S1, unofficial]. Defines the lattice spacing for cloning [S1, unofficial].
- **SdfCaaClone neg_limit**: `Vec3` [S1, unofficial]. Defines the negative boundary of the clone region [S1, unofficial].
- **SdfCaaClone pos_limit**: `Vec3` [S1, unofficial]. Defines the positive boundary of the clone region [S1, unofficial].

### Edge Cases and Pitfalls
- **Precision**: Floating-point precision issues may arise in `mindist` calculations for points very close to bounding box boundaries [S1, unofficial].
- **Empty Subtrees**: Pruning relies on `parent_is_union` [S1, unofficial]. If this flag is incorrect, pruning may skip valid geometry [S1, unofficial].
- **Stack Depth**: The `point_stack` must be large enough to accommodate the maximum depth of the tree [S1, unofficial].
- **Infinity Handling**: `branch_dists` initialized to `INFINITY` [S1, unofficial]. If no valid path is found, the result may be `INFINITY` [S1, unofficial].

## Operating characteristics
- **Time Complexity**: $O(N)$ where $N$ is the number of nodes visited [S1, unofficial]. Pruning reduces the effective $N$ for sparse scenes [S1, unofficial].
- **Memory Complexity**: $O(D)$ where $D$ is the depth of the tree, for the `point_stack` [S1, unofficial].
- **Strengths**: Efficient for large-scale scenes with hierarchical structure; supports complex boolean operations and cloning; pruning accelerates traversal [S1, unofficial].
- **Limitations**: Requires pre-computed downtree and uptree buffers; less suitable for dynamic scenes without rebuilding the tree; precision depends on bounding box approximations [S1, unofficial].

## Background
The method is described in the `holger-kibur/sdf` repository [S1, unofficial]. It implements a stack-based traversal for SDF trees, supporting union pruning and CAA cloning [S1, unofficial]. The approach is designed for efficient evaluation of hierarchical SDF representations, likely used in real-time rendering or simulation contexts where implicit surfaces are queried frequently [S1, unofficial].

## Sources
[S1] holger-kibur/sdf, https://github.com/holger-kibur/sdf, fetched 2026-10-27 (unofficial)
