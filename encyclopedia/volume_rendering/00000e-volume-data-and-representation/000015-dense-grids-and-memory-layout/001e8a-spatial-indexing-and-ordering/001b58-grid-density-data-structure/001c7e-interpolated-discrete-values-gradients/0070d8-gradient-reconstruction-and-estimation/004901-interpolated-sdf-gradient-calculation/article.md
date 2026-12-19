# Interpolated SDF Gradient Calculation
## Overview
This method computes the gradient of a Signed Distance Field (SDF) at an arbitrary continuous position by interpolating pre-computed raw gradients from the corners of a local voxel block [S1, unofficial]. It provides smooth, continuous normal vectors for volume rendering and meshing by avoiding the discontinuities inherent in direct finite differences on discrete grids [G]. It differs from [Linear Gradient Reconstruction](23541-linear-gradient-reconstruction.md) by operating on a fixed 4x4x4 block structure and interpolating corner gradients rather than solving a local regression [S1, unofficial].
## How it works
**Inputs and Outputs:**
- Input: A `VoxelBuffer` containing SDF data and a query position $\mathbf{p}$ in world space [S1, unofficial].
- Output: A 3D vector $\nabla f(\mathbf{p})$ representing the gradient at $\mathbf{p}$ [S1, unofficial].

**Data Structures:**
- The buffer stores voxel data in a contiguous memory layout [S1, unofficial].
- The relevant channel is `CHANNEL_SDF` [S1, unofficial].

**Algorithm Steps:**
1. **Block Selection:** Fetch a 4x4x4 voxel block centered at $\lfloor \mathbf{p} \rfloor - 1$, which covers voxel indices from $\lfloor \mathbf{p} \rfloor$ to $\lfloor \mathbf{p} \rfloor + 2$ [S1, unofficial].
2. **Fractional Position:** Compute the fractional position $\mathbf{pf} = \mathbf{p} - \lfloor \mathbf{p} \rfloor$, which lies in $[0, 1)^3$ and represents the query point's location within the unit voxel at $\lfloor \mathbf{p} \rfloor$ [S1, unofficial].
3. **Jump Strides:** Define strides for accessing adjacent voxels in the 1D span of the 4x4x4 block: $\text{jump}_x = 1$, $\text{jump}_y = 4$, $\text{jump}_z = 16$ [S1, unofficial].
4. **Raw Gradient Computation:** Compute the raw gradient at each of the 8 corners of the unit voxel (local block indices 1 and 2 in each dimension) using central differences [S1, unofficial]. Each component is calculated as $(f(\mathbf{v} + \mathbf{e}_i) - f(\mathbf{v} - \mathbf{e}_i)) / 2$ [S1, unofficial].
5. **Trilinear Interpolation:** Interpolate the 8 corner gradients using the fractional position $\mathbf{pf}$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def get_interpolated_raw_sdf_gradient(voxel_buffer, position):
    """
    Calculates the gradient of the SDF at a continuous position.
    
    Args:
        voxel_buffer: Object providing access to SDF voxel values.
        position: List [x, y, z] representing the query position.
        
    Returns:
        List [gx, gy, gz] representing the gradient at the query position.
    """
    # Pitfall: Compressed data cannot yield accurate gradients
    if voxel_buffer.compression == "COMPRESSION_UNIFORM":
        return [0.0, 0.0, 0.0]

    # Step 1 & 2: Block selection and fractional position
    floor_pos = [int(position[0]), int(position[1]), int(position[2])]
    block_start = [floor_pos[0] - 1, floor_pos[1] - 1, floor_pos[2] - 1]
    pf = [position[0] - floor_pos[0], position[1] - floor_pos[1], position[2] - floor_pos[2]]

    # Step 3: Jump strides for 4x4x4 block layout
    jump_x, jump_y, jump_z = 1, 4, 16

    # Step 4: Compute raw gradients at the 8 corners of the unit voxel
    # The unit voxel at floor_pos corresponds to local indices 1 and 2 in the 4x4x4 block
    corner_grads = []
    for cx in (0, 1):
        for cy in (0, 1):
            for cz in (0, 1):
                # Local coordinates in the 4x4x4 block
                lx = 1 + cx
                ly = 1 + cy
                lz = 1 + cz
                # Absolute voxel coordinates
                vx = block_start[0] + lx
                vy = block_start[1] + ly
                vz = block_start[2] + lz
                # Central difference gradient
                grad = compute_raw_gradient(voxel_buffer, vx, vy, vz, jump_x, jump_y, jump_z)
                corner_grads.append(grad)

    # Step 5: Trilinear interpolation
    result = [0.0, 0.0, 0.0]
    for i, grad in enumerate(corner_grads):
        cx = (i >> 2) & 1
        cy = (i >> 1) & 1
        cz = i & 1
        wx = pf[0] if cx else 1.0 - pf[0]
        wy = pf[1] if cy else 1.0 - pf[1]
        wz = pf[2] if cz else 1.0 - pf[2]
        weight = wx * wy * wz
        result[0] += weight * grad[0]
        result[1] += weight * grad[1]
        result[2] += weight * grad[2]
    return result

def compute_raw_gradient(buffer, x, y, z, jx, jy, jz):
    """Computes the raw gradient at a voxel using central differences."""
    val_pos_x = buffer.get_sdf(x + 1, y, z)
    val_neg_x = buffer.get_sdf(x - 1, y, z)
    val_pos_y = buffer.get_sdf(x, y + 1, z)
    val_neg_y = buffer.get_sdf(x, y - 1, z)
    val_pos_z = buffer.get_sdf(x, y, z + 1)
    val_neg_z = buffer.get_sdf(x, y, z - 1)
    return [(val_pos_x - val_neg_x) / 2.0, (val_pos_y - val_neg_y) / 2.0, (val_pos_z - val_neg_z) / 2.0]
```

**Edge Cases and Pitfalls:**
- If the SDF channel is compressed using `COMPRESSION_UNIFORM`, the gradient returns a zero vector because gradients cannot be accurately computed from compressed data [S1, unofficial].
- Precision issues may arise if the SDF data is stored in low-precision formats and the gradient computation involves subtraction of similar values [G].

## Operating characteristics
- **Time Complexity:** Constant time $O(1)$ per query, as it always accesses a fixed 4x4x4 block and performs a fixed number of arithmetic operations [G].
- **Memory Complexity:** $O(1)$ auxiliary memory, as it only stores the 8 corner gradients and the interpolated result [G].
- **Strengths:** Provides smooth gradients suitable for rendering and meshing, and the 4x4x4 fetch improves cache locality [G].
- **Limitations:** Requires access to uncompressed raw SDF data, and the fixed block size may not be optimal for all scene densities [G].

## Background
This method is part of the voxel module in the Godot Engine, specifically in the `godot_voxel` repository by Zylann [S1, unofficial]. It is used for smooth meshing and raycasting in voxel-based environments [S1, unofficial].

## Sources
[S1] Zylann/godot_voxel, https://github.com/Zylann/godot_voxel, fetched 2026-10-26 (unofficial)
