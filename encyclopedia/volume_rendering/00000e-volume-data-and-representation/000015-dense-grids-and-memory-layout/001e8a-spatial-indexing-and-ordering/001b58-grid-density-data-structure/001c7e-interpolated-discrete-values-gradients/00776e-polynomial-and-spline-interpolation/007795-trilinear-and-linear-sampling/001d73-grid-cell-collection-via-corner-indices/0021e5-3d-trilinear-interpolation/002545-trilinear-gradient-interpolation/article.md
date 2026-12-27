# Trilinear Gradient Interpolation

Also called: Trilinear Interpolation Backward Pass

## Overview
Trilinear Gradient Interpolation computes the gradient of the trilinear interpolation function with respect to its input data values, enabling the backpropagation of loss gradients through a differentiable volume rendering or sampling pipeline [S1, unofficial]. It solves the problem of efficiently distributing gradients from output samples back to the source voxel payloads in sparse voxel octrees (SVOs) without recomputing the forward interpolation logic [S1, unofficial]. It differs from [Gradient Volume Interpolation (General)](16060-gradient-volume-interpolation-general.md) by treating the interpolation kernel as a parameter [G].

## How it works
**Inputs:**
- `grad_outputs`: A tensor of shape `(num_points, channels)` containing the gradients of the loss with respect to the output samples [S1, unofficial].
- `points`: An array of 3D coordinates `(x, y, z)` for each point being sampled [S1, unofficial].
- `min_bound`, `max_bound`: The bounding box of the volume [S1, unofficial].
- `max_depth`: The maximum depth of the SVO [S1, unofficial].
- `nodes`: The SVO node structure (array of `NodeDescriptor` or `WideNodeDescriptor`) [S1, unofficial].
- `leaf_payload_indices`: Mapping from leaf IDs to payload indices [S1, unofficial].
- `payload_rows`: Number of leaves/payload rows in the SVO [S1, unofficial].
- `channels`: Number of channels per point/leaf, used to size `grad_outputs` and stride `grad_payload` [S1, unofficial].

**Outputs:**
- `grad_payload`: A tensor of shape `(payload_rows, channels)` initialized to zeros, accumulating the gradients for each leaf payload [S1, unofficial].

**Data Structures:**
- `NodeDescriptor`: Contains `child_mask`, `leaf_mask`, `payload_base`, `child_base`, and `internal_child_mask` [S1, unofficial].
- `payload_index`: Integer index into `grad_payload` [S1, unofficial].

**Steps:**
1. Initialize `grad_payload` as a zero-filled array of size `payload_rows * channels` [S1, unofficial].
2. Loop over each point. If outside root bounds, skip [S1, unofficial].
3. Compute `scale = 2^max_depth`, `extent = max_bound - min_bound`. Compute grid coordinates, base voxel, and fractional offsets `frac` exactly as in the forward pass [S1, unofficial].
4. Loop `dz, dy, dx` from 0 to 1. Compute weights `wx, wy, wz` and total weight [S1, unofficial].
5. If weight is 0, continue [S1, unofficial].
6. Determine neighbor voxel coordinates for the current corner and lookup its `payload_index` in the SVO. If `payload_index < 0`, continue [S1, unofficial].
7. Get pointer to gradient row: `grad_row = grad_payload.data() + payload_index * channels` [S1, unofficial].
8. Loop over each channel. Update gradient: `grad_row[channel] += weight * grad_outputs[point_index * channels + channel]` [S1, unofficial].

**Formulas:**
- `scale = 2^max_depth`
- `extent = max_bound - min_bound`
- `voxel_x = floor(((p.x - min_bound.x) / extent.x) * scale)`
- `frac_x = ((p.x - min_bound.x) / extent.x) * scale - voxel_x`
- `weight = (1 - frac_x)^(1-dx) * frac_x^dx * (1 - frac_y)^(1-dy) * frac_y^dy * (1 - frac_z)^(1-dz) * frac_z^dz` [S1, unofficial]

**Parameters:**
- `grad_outputs` size is `points.size() * channels` [S1, unofficial].

**Edge Cases and Pitfalls:**
- Points outside the volume bounds are skipped [S1, unofficial].
- If a corner voxel does not have a leaf (empty space), its gradient contribution is ignored [S1, unofficial].
- Precision issues may arise if `frac_x`, `frac_y`, or `frac_z` are very close to 0 or 1, leading to numerical instability in weight calculations [G].
- The SVO traversal must be consistent with the forward pass to ensure correct gradient flow [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def trilinear_gradient_interpolation(grad_outputs, points, min_bound, max_bound, max_depth, nodes, leaf_payload_indices, payload_rows, channels):
    num_points = len(points)
    grad_payload = [0.0] * (payload_rows * channels)
    
    scale = 1 << max_depth
    extent_x = max_bound.x - min_bound.x
    extent_y = max_bound.y - min_bound.y
    extent_z = max_bound.z - min_bound.z
    
    for point_index in range(num_points):
        p = points[point_index]
        
        if not (min_bound.x <= p.x <= max_bound.x and min_bound.y <= p.y <= max_bound.y and min_bound.z <= p.z <= max_bound.z):
            continue
            
        voxel_x = int(((p.x - min_bound.x) / extent_x) * scale)
        voxel_y = int(((p.y - min_bound.y) / extent_y) * scale)
        voxel_z = int(((p.z - min_bound.z) / extent_z) * scale)
        
        frac_x = ((p.x - min_bound.x) / extent_x) * scale - voxel_x
        frac_y = ((p.y - min_bound.y) / extent_y) * scale - voxel_y
        frac_z = ((p.z - min_bound.z) / extent_z) * scale - voxel_z
        
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    weight = (1.0 - frac_x if dx == 0 else frac_x) * \
                             (1.0 - frac_y if dy == 0 else frac_y) * \
                             (1.0 - frac_z if dz == 0 else frac_z)
                    
                    if weight == 0.0:
                        continue
                        
                    corner_voxel_x = voxel_x + dx
                    corner_voxel_y = voxel_y + dy
                    corner_voxel_z = voxel_z + dz
                    
                    payload_index = query_leaf_payload_index(
                        corner_voxel_x, corner_voxel_y, corner_voxel_z,
                        max_depth, nodes, leaf_payload_indices
                    )
                    
                    if payload_index < 0:
                        continue
                        
                    base_idx = payload_index * channels
                    out_base = point_index * channels
                    for c in range(channels):
                        grad_payload[base_idx + c] += weight * grad_outputs[out_base + c]
                        
    return grad_payload

def query_leaf_payload_index(voxel_x, voxel_y, voxel_z, max_depth, nodes, leaf_payload_indices):
    node_index = 0
    depth_remaining = max_depth
    
    while depth_remaining > 0:
        if node_index >= len(nodes):
            return -1
            
        descriptor = nodes[node_index]
        shift = depth_remaining - 1
        child_index = ((voxel_x >> shift) & 1) | \
                      ((voxel_y >> shift) & 1) << 1 | \
                      ((voxel_z >> shift) & 1) << 2
        child_bit = 1 << child_index
        
        if (descriptor.child_mask & child_bit) == 0:
            return -1
            
        if (descriptor.leaf_mask & child_bit) != 0:
            leaf_id = descriptor.payload_base + prefix_rank(descriptor.leaf_mask, child_index)
            if leaf_id >= len(leaf_payload_indices):
                return -1
            return leaf_payload_indices[leaf_id]
            
        internal_mask = descriptor.internal_child_mask
        node_index = descriptor.child_base + prefix_rank(internal_mask, child_index)
        depth_remaining -= 1
        
    return -1

def prefix_rank(mask, bit):
    count = 0
    for i in range(bit):
        if (mask >> i) & 1:
            count += 1
    return count
```

## Subtopics

### [Trilinear Normal Interpolation](4892-trilinear-normal-interpolation.md)
Trilinear Normal Interpolation estimates the surface normal at a specific 3D point by interpolating pre-computed or derived normal vectors from the eight corners of the enclosing voxel using trilinear weights. It solves the problem of providing smooth, continuous shading for voxelized or implicit surfaces defined by discrete grids, avoiding artifacts associated with flat shading or discontinuous gradients. It differs from [Normal Approximation with Finite Differences](9736-normal-approximation-with-finite-differences.md) by explicitly handling the interpolation of the resulting vector field rather than just computing local derivatives, and from [Gradient Volume Interpolation (General)](16060-gradient-volume-interpolation-general.md) by restricting the interpolation kernel to the standard trilinear basis.

### [Normal Approximation with Finite Differences](9736-normal-approximation-with-finite-differences.md)
Normal Approximation with Finite Differences computes the surface normal at a ray-scalar field intersection point by approximating the gradient via finite differences of the scalar field values. It sets itself apart from sibling methods like [Trilinear Normal Interpolation](4892-trilinear-normal-interpolation.md) and [Gradient Volume Interpolation (General)](16060-gradient-volume-interpolation-general.md) by evaluating the scalar field on-the-fly at displaced points rather than relying on pre-computed or stored gradient volumes.

### [Gradient Volume Interpolation (General)](16060-gradient-volume-interpolation-general.md)
Gradient volume interpolation retrieves pre-computed spatial gradients from a dedicated 3D texture or volume buffer for shading in volume rendering. It differs from [Normal Approximation with Finite Differences](9736-normal-approximation-with-finite-differences.md) by using stored data rather than on-the-fly differentiation, and from [Trilinear Gradient Interpolation](3470-trilinear-gradient-interpolation.md) by treating the interpolation kernel as a parameter [G].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Measured Performance:** Not given in the sources.
- **Scaling:** Not given in the sources.
- **Strengths:** Not given in the sources.
- **Limitations:** Requires SVO traversal for each corner, which can be costly if the tree is deep [G].
- **When to use:** Not given in the sources.
- **When not to use:** Not given in the sources.

## Background
Trilinear Gradient Interpolation is a method used in differentiable volume rendering, particularly in the context of Sparse Voxel Octrees (SVOs) [S1, unofficial].

## Sources
[S1] hectorpiteau/sparse-voxels, https://github.com/hectorpiteau/sparse-voxels, fetched 2026-10-24 (unofficial)
[S2] ldarnbr/volumetric-cloud-renderer, https://github.com/ldarnbr/volumetric-cloud-renderer, fetched 2026-10-27 (unofficial)
