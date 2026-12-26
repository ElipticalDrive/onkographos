# Nearest Neighbor SDF Tree Traversal

Also called: SDF Tree Query

## Overview
Nearest Neighbor SDF Tree Traversal computes the signed distance from a query point to a scene represented by a hierarchical Signed Distance Function (SDF) tree [S1, unofficial]. It solves the problem of efficiently evaluating complex, potentially infinite or large-scale SDF scenes by traversing a dual-buffer structure (downtree and uptree) that supports boolean operations and geometric primitives [S1, unofficial]. Unlike standard octree traversal which samples voxel data, this method computes analytical distances using union pruning and continuous axis-aligned (CAA) cloning, making it suitable for ray marching in implicit surface rendering [S1, unofficial].

## How it works
The algorithm maintains a stack of frames, one per tree level, to track the state of the traversal [S1, unofficial]. It processes the downtree (structural hierarchy) and uptree (operation evaluation) in a single pass, using pruning to skip irrelevant subtrees [S1, unofficial].

### Inputs and Outputs
- **Input**: A query point $\mathbf{p}$ in world space; a hierarchical SDF tree structure containing `downtree_buffer` and `uptree_buffer` [S1, unofficial].
- **Output**: The signed distance $d$ from $\mathbf{p}$ to the scene surface [S1, unofficial].

### Data Structures
The core state is held in a `LevelStackEntry` array (`point_stack`), indexed by tree level [S1, unofficial].

**LevelStackEntry Layout**:
- `branch_points`: `[Vec4; 2]` [S1, unofficial]. Stores the current query point and a secondary point for branching logic [S1, unofficial].
- `branch_dists`: `[f32; 2]` [S1, unofficial]. Stores the computed distance for the left and right branches of the current node [S1, unofficial]. Initialized to $\infty$ [S1, unofficial].
- `fill_idx`: `usize` [S1, unofficial]. Index into `branch_dists` indicating how many valid distance values are stored for the current level [S1, unofficial].

**Tree Node Layout (Downtree Block)**:
- `level`: `u32` [S1, unofficial]. Depth in the tree [S1, unofficial].
- `len`: `usize` [S1, unofficial]. Skip count for both downtree and uptree buffers when pruning a subtree [S1, unofficial].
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

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def nearest_neighbor_sdf_traversal(query_point, downtree_buffer, uptree_buffer):
    # Initialization
    dt_index = 0
    ut_index = 0
    last_dt_level = 0
    last_ut_level = float('inf')
    
    # point_stack[1] is the root level
    point_stack = [None] * (max_level + 1)
    point_stack[1] = {
        'branch_points': [query_point, Vec4(0, 0, 0, 0)],
        'branch_dists': [float('inf'), float('inf')],
        'fill_idx': 0
    }
    
    while dt_index < len(downtree_buffer):
        dt_block = downtree_buffer[dt_index]
        dt_point = point_stack[dt_block.level]['branch_points'][0]
        
        # Union Pruning
        if dt_block.parent_is_union:
            this_mindist = mindist(dt_block.bounding_box, dt_point)
            maxdist_sibling = maxdist(dt_block.other_box, dt_point)
            if this_mindist > 0.0 and (this_mindist > dt_ut_prune_cmp or this_mindist > maxdist_sibling):
                dt_index += 1 + dt_block.len
                ut_index += 1 + dt_block.len
                continue
                
        # Uptree Propagation
        if dt_block.level < last_dt_level:
            while ut_index < len(uptree_buffer):
                ut_block = uptree_buffer[ut_index]
                if ut_block.level >= last_ut_level:
                    break
                child_frame = point_stack[ut_block.level + 1]
                lbranch_dist = child_frame['branch_dists'][0]
                rbranch_dist = child_frame['branch_dists'][1]
                ut_frame = point_stack[ut_block.level]
                result = uptree_dispatch(ut_block.op_code, ut_block.op_specific, lbranch_dist, rbranch_dist)
                ut_frame['branch_dists'][ut_frame['fill_idx']] = result
                ut_frame['fill_idx'] += 1
                last_ut_level = ut_block.level
                ut_index += 1
                
        # Primitive Case
        if dt_block.is_primitive:
            this_frame = point_stack[dt_block.level]
            p_local = dt_block.bounding_box.trans_inverse * dt_point
            dist = prim_dispatch(dt_block.op_code, dt_block.op_specific, p_local)
            this_frame['branch_dists'][this_frame['fill_idx']] = dist
            this_frame['fill_idx'] += 1
            ut_index += 1
            
        # Non-Primitive Case
        else:
            child_frame = point_stack[dt_block.level + 1]
            child_points = downtree_dispatch(dt_block.op_code, dt_block.op_specific, dt_block.bounding_box.trans_inverse * dt_point)
            child_frame['branch_points'] = child_points
            child_frame['fill_idx'] = 0
            child_frame['branch_dists'] = [float('inf'), float('inf')]
            
        last_dt_level = dt_block.level
        dt_index += 1
        
    # Finish Propagation
    while ut_index < len(uptree_buffer):
        ut_block = uptree_buffer[ut_index]
        child_frame = point_stack[ut_block.level + 1]
        lbranch_dist = child_frame['branch_dists'][0]
        rbranch_dist = child_frame['branch_dists'][1]
        ut_frame = point_stack[ut_block.level]
        result = uptree_dispatch(ut_block.op_code, ut_block.op_specific, lbranch_dist, rbranch_dist)
        ut_frame['branch_dists'][ut_frame['fill_idx']] = result
        ut_frame['fill_idx'] += 1
        ut_index += 1
        
    return point_stack[1]['branch_dists'][0]

def mindist(box, pt):
    trans = box.trans_inverse
    scale = box.scale
    q_local = (trans.abs() - 1.0) * scale
    return q_local.max(0.0).length() + q_local.x.max(q_local.y.max(q_local.z)).min(0.0)

def maxdist(box, pt):
    # Standard maximum distance from point to bounding box bounds [G]
    center = box.center
    half_ext = box.half_extent
    diff = abs(pt - center) - half_ext
    return diff.max(0.0).length() + diff.max(0.0).max(0.0)

def prim_dispatch(op_code, op_specific, p_local):
    if op_code == SPHERE:
        return p_local.length() - op_specific.radius
    # Other primitives handled similarly [S1, unofficial]

def downtree_dispatch(op_code, op_specific, pt):
    if op_code == CAA_CLONE:
        d = op_specific.vec4s[0]
        n = op_specific.vec4s[1]
        p = op_specific.vec4s[2]
        return pt - d * (pt / d).round().clamp(n, p)
    # Other downtree operations handled similarly [S1, unofficial]

def uptree_dispatch(op_code, op_specific, l_dist, r_dist):
    if op_code == UNION:
        return min(l_dist, r_dist)
    elif op_code == CAA_CLONE:
        return r_dist
    # Other uptree operations handled similarly [S1, unofficial]
```

### Formulas

**Mindist for Bounding Box**:
Computes the distance from point $\mathbf{p}$ to bounding box defined by matrix $M$ and scale $s$ [S1, unofficial].
$$
\mathbf{q}_{local} = (|M^{-1}\mathbf{p}| - 1.0) \cdot s
$$
$$
d = \|\max(0, \mathbf{q}_{local})\| + \max(0, \max(q_x, q_y, q_z)) \cdot \min(0, 1)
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
- **Traversal Behavior**: The algorithm skips subtrees via union pruning when `parent_is_union` is true and distance bounds exceed thresholds [S1, unofficial].
- **Memory Usage**: Requires pre-computed downtree and uptree buffers, plus a stack proportional to tree depth [S1, unofficial].
- **Capabilities**: Supports complex boolean operations and continuous axis-aligned (CAA) cloning [S1, unofficial].
- **Limitations**: Requires static or pre-baked tree structures; dynamic updates require buffer reconstruction [S1, unofficial].
- **Performance**: Not given in the sources.

## Background
The method is described in the `holger-kibur/sdf` repository [S1, unofficial]. It implements a stack-based traversal for SDF trees, supporting union pruning and CAA cloning [S1, unofficial]. The approach is designed for efficient evaluation of hierarchical SDF representations, likely used in real-time rendering or simulation contexts where implicit surfaces are queried frequently [S1, unofficial].

## Sources
[S1] holger-kibur/sdf, https://github.com/holger-kibur/sdf, fetched 2026-10-27 (unofficial)
