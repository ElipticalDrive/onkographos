# Trilinear Gradient Interpolation

Also called: Trilinear Interpolation Backward Pass

## Overview
Trilinear Gradient Interpolation computes the gradient of the trilinear interpolation function with respect to its input data values, enabling the backpropagation of loss gradients through a differentiable volume rendering or sampling pipeline [S1, unofficial]. It solves the problem of efficiently distributing gradients from output samples back to the source voxel payloads in sparse voxel octrees (SVOs) without recomputing the forward interpolation logic [S1, unofficial]. Unlike [Normal Approximation with Finite Differences](9736-normal-approximation-with-finite-differences.md), which approximates gradients via finite differences of scalar fields, this method relies on the exact analytical derivatives of the trilinear kernel, ensuring smooth gradients and avoiding boundary artifacts [S1, unofficial]. It differs from [Gradient Volume Interpolation (General)](16060-gradient-volume-interpolation-general.md) by being specifically optimized for the trilinear kernel within an SVO structure, rather than providing a generic framework for any interpolation kernel [S1, unofficial].

## How it works
**Inputs:**
- `grad_outputs`: A tensor of shape `(num_points, channels)` containing the gradients of the loss with respect to the output samples [S1, unofficial].
- `points`: An array of 3D coordinates `(x, y, z)` for each point being sampled [S1, unofficial].
- `min_bound`, `max_bound`: The bounding box of the volume [S1, unofficial].
- `max_depth`: The maximum depth of the SVO [S1, unofficial].
- `nodes`: The SVO node structure (array of `NodeDescriptor` or `WideNodeDescriptor`) [S1, unofficial].
- `leaf_payload_indices`: Mapping from leaf IDs to payload indices [S1, unofficial].
- `num_leaves`: Number of leaves in the SVO [S1, unofficial].
- `channels`: Number of channels per payload (e.g., 3 for RGB, 1 for scalar) [S1, unofficial].

**Outputs:**
- `grad_payload`: A tensor of shape `(num_leaves, channels)` initialized to zeros, accumulating the gradients for each leaf payload [S1, unofficial].

**Data Structures:**
- `NodeDescriptor`: Contains `child_mask`, `leaf_mask`, `payload_base`, `child_base`, and `internal_child_mask` [S1, unofficial].
- `WideNodeDescriptor`: Similar to `NodeDescriptor` but uses 64-bit masks for wider traversal [S1, unofficial].
- `payload_index`: Integer index into `grad_payload` [S1, unofficial].

**Steps:**
1. Initialize `grad_payload` as a zero-filled array of size `num_leaves * channels` [S1, unofficial].
2. Loop over each point `p` at index `point_index`. If `p` is outside `min_bound` and `max_bound`, skip to the next point [S1, unofficial].
3. Compute `scale = 2^max_depth`, `extent = max_bound - min_bound`. Compute grid coordinates, base voxel, and fractional offsets `frac` exactly as in the forward pass: `voxel_x = floor(((p.x - min_bound.x) / extent.x) * scale)`, `frac_x = ((p.x - min_bound.x) / extent.x) * scale - voxel_x`, and similarly for `y` and `z` [S1, unofficial].
4. Compute trilinear weights for the 8 corners of the unit cube surrounding `p` by looping `dx, dy, dz` from 0 to 1 and calculating `weight = (1 - frac_x)^(1-dx) * frac_x^dx * (1 - frac_y)^(1-dy) * frac_y^dy * (1 - frac_z)^(1-dz) * frac_z^dz` [S1, unofficial].
5. If `weight` is 0, continue to the next corner [S1, unofficial].
6. Normalize the gradient contribution from the range `[-1, 1]` to `[0, 1]` by computing `(result + 1.0) / 2.0` if the payload data uses this encoding [S1, unofficial].
7. Determine the neighbor voxel coordinates for the current corner and lookup its `payload_index` in the SVO. If `payload_index < 0`, skip [S1, unofficial].
8. Get pointer to gradient row: `grad_row = grad_payload.data() + payload_index * channels` [S1, unofficial].
9. Loop over each channel. Update gradient: `grad_row[channel] += weight * grad_outputs[point_index * channels + channel]` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def trilinear_gradient_interpolation(grad_outputs, points, min_bound, max_bound, max_depth, nodes, leaf_payload_indices, num_leaves, channels):
    num_points = len(points)
    grad_payload = [0.0] * (num_leaves * channels)
    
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
                        min_bound, max_bound, max_depth, nodes, leaf_payload_indices
                    )
                    
                    if payload_index < 0:
                        continue
                        
                    base_idx = payload_index * channels
                    out_base = point_index * channels
                    for c in range(channels):
                        grad_payload[base_idx + c] += weight * grad_outputs[out_base + c]
                        
    return grad_payload

def query_leaf_payload_index(voxel_x, voxel_y, voxel_z, min_bound, max_bound, max_depth, nodes, leaf_payload_indices):
    if not (min_bound.x <= voxel_x and voxel_x < max_bound.x and
            min_bound.y <= voxel_y and voxel_y < max_bound.y and
            min_bound.z <= voxel_z and voxel_z < max_bound.z):
        return -1
        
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

**Edge Cases and Pitfalls:**
- Points outside the volume bounds are skipped [S1, unofficial].
- If a corner voxel does not have a leaf (empty space), its gradient contribution is ignored [S1, unofficial].
- Precision issues may arise if `frac_x`, `frac_y`, or `frac_z` are very close to 0 or 1, leading to numerical instability in weight calculations [G].
- The SVO traversal must be consistent with the forward pass to ensure correct gradient flow [G].

## Subtopics

### [Trilinear Normal Interpolation](4892-trilinear-normal-interpolation.md)
Trilinear Normal Interpolation computes the surface normal at an arbitrary point within a voxel by trilinearly interpolating pre-computed normal vectors stored at the voxel's eight corners. It solves the problem of shading discontinuities that arise when using flat, per-voxel normals or when interpolating scalar fields separately from their derivatives. Unlike [Normal Approximation with Finite Differences](9736-normal-approximation-with-finite-differences.md), which computes gradients on-the-fly from scalar data, this method relies on a pre-computed grid of normals, offering a trade-off between memory usage and runtime gradient calculation cost.

### [Normal Approximation with Finite Differences](9736-normal-approximation-with-finite-differences.md)
Normal Approximation with Finite Differences computes the surface normal at a ray-scalar field intersection point by approximating the gradient via finite differences of the scalar field values. It differs from its parent method, Trilinear Gradient Interpolation, by explicitly requiring trilinear interpolation calls to evaluate the scalar field at displaced points, rather than relying on pre-computed or stored gradients. This approach avoids discontinuities at voxel boundaries that can cause artifacts in shading.

### [Gradient Volume Interpolation (General)](16060-gradient-volume-interpolation-general.md)
Gradient volume interpolation computes the spatial gradient of a scalar field at arbitrary positions within a 3D grid by interpolating pre-computed gradient values stored in a dedicated texture or volume buffer. It solves the problem of obtaining smooth, continuous surface normals for shading in volume rendering, avoiding the artifacts inherent in finite difference approximations. It differs from [Trilinear Gradient Interpolation](3470-trilinear-gradient-interpolation.md) by providing a general framework for gradient access, where the specific interpolation kernel (e.g., trilinear) is a parameter, and from [Normal Approximation with Finite Differences](9736-normal-approximation-with-finite-differences.md) by relying on pre-stored data rather than on-the-fly differentiation.

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Measured Performance:** Not given in the sources.
- **Scaling:** Not given in the sources.
- **Strengths:** Exact gradient computation, efficient for sparse data structures [S1, unofficial].
- **Limitations:** Requires SVO traversal for each corner, which can be costly if the tree is deep [G].
- **When to use:** When differentiable volume rendering is required and the data is stored in an SVO [S1, unofficial].
- **When not to use:** When the data is dense and stored in a regular grid, or when approximate gradients are sufficient [G].

## Background
Trilinear Gradient Interpolation is a method used in differentiable volume rendering, particularly in the context of Sparse Voxel Octrees (SVOs) [S1, unofficial]. It was developed to enable gradient-based optimization of volume rendering parameters, such as material properties or geometry [S1, unofficial]. The method is based on the analytical derivatives of the trilinear interpolation function [S1, unofficial].

## Sources
[S1] hectorpiteau/sparse-voxels, https://github.com/hectorpiteau/sparse-voxels, fetched 2026-10-24 (unofficial)
[S2] ldarnbr/volumetric-cloud-renderer, https://github.com/ldarnbr/volumetric-cloud-renderer, fetched 2026-10-27 (unofficial)
