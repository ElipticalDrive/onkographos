# 3D Volume Atlas Packing

Also called: Multi-volume 3D Texture Packing, Time-step Volume Atlas

## Overview
3D Volume Atlas Packing consolidates multiple 3D volumes (such as animation timesteps) into a single contiguous 3D texture resource [S1, unofficial]. This reduces the number of active texture units required for rendering and simplifies shader logic by providing a unified coordinate space [G]. It differs from [Texture Uniting (Multi-Channel Packing)](2470-texture-uniting-multi-channel-packing.md), which packs different data channels into the RGB/A components of a single volume, by packing distinct volumetric datasets into separate spatial regions of a larger 3D grid [G].

## How it works
**Inputs:**
- `timeCount`: Integer, total number of volumes to pack [S1, unofficial].
- `volumeResolution`: A 3D vector $(V_x, V_y, V_z)$ representing the voxel dimensions of a single volume [S1, unofficial].
- `textureFilter`: Sampling mode for the atlas texture. Default: `LinearFilter` [S1, unofficial].

**Outputs:**
- A 3D texture object with dimensions $(T_x, T_y, T_z)$ and internal format `RedFormat` / `HalfFloatType` [S1, unofficial].
- A flat buffer (`Uint16Array`) containing the voxel data [S1, unofficial].

**Data Structures:**
1. **Voxel Buffer:** A 1D array of size $T_x \times T_y \times T_z$ stored in row-major order (X fastest, then Y, then Z) [S1, unofficial]. Each element is a 16-bit unsigned integer representing a single voxel value [S1, unofficial].
2. **3D Texture:** A `Data3DTexture` with dimensions $(T_x, T_y, T_z)$, format `RedFormat`, type `HalfFloatType`, and wrapping set to `ClampToEdgeWrapping` on all axes [S1, unofficial].

**Algorithm:**
1. Calculate the cubic root of the number of volumes to determine the grid dimensions for packing:
   $$ A_x = \lceil \text{timeCount}^{1/3} \rceil $$
   $$ A_y = A_x $$
   $$ A_z = \lceil \text{timeCount} / (A_x \times A_y) \rceil $$
2. Compute the total texture dimensions:
   $$ T_x = V_x \times A_x $$
   $$ T_y = V_y \times A_y $$
   $$ T_z = V_z \times A_z $$
3. Allocate a flat `Uint16Array` of size $T_x \times T_y \times T_z$ [S1, unofficial].
4. Iterate through each volume $k$ (from $0$ to $\text{timeCount} - 1$) and each voxel within that volume [S1, unofficial]. Map the logical coordinates $(v_x, v_y, v_z)$ of volume $k$ to the physical atlas coordinates $(t_x, t_y, t_z)$:
   $$ B_x = (k \pmod{A_x \times A_y}) \pmod{A_x} $$
   $$ B_y = (k \pmod{A_x \times A_y}) // A_x $$
   $$ B_z = k // (A_x \times A_y) $$
   $$ t_x = v_x + B_x \times V_x $$
   $$ t_y = v_y + B_y \times V_y $$
   $$ t_z = v_z + B_z \times V_z $$
5. Write the voxel value to the buffer at the linear offset corresponding to $(t_x, t_y, t_z)$:
   $$ \text{offset} = t_x + t_y \times T_x + t_z \times T_x \times T_y $$
   $$ \text{buffer}[\text{offset}] = \text{voxelValue} $$
6. Create the 3D texture using the buffer, dimensions $(T_x, T_y, T_z)$, format `RedFormat`, and type `HalfFloatType` [S1, unofficial]. Set min/mag filters to `textureFilter` and wrapping to `ClampToEdgeWrapping` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def pack_volumes(time_count, volume_resolution, texture_filter='linear'):
    import math
    ax = math.ceil(time_count ** (1/3))
    ay = ax
    az = math.ceil(time_count / (ax * ay))
    vx, vy, vz = volume_resolution
    tx = vx * ax
    ty = vy * ay
    tz = vz * az
    buffer_size = tx * ty * tz
    buffer = [0] * buffer_size
    for k in range(time_count):
        bz = k // (ax * ay)
        rem = k % (ax * ay)
        by = rem // ax
        bx = rem % ax
        for z in range(vz):
            for y in range(vy):
                for x in range(vx):
                    # [G] Access voxel value from source volume k at (x, y, z)
                    val = 0
                    tx_coord = x + bx * vx
                    ty_coord = y + by * vy
                    tz_coord = z + bz * vz
                    offset = tx_coord + ty_coord * tx + tz_coord * tx * ty
                    buffer[offset] = val
    # [G] Upload buffer to GPU texture with specified dimensions, format, and wrapping
    texture = create_3d_texture(buffer, tx, ty, tz, format='RedFormat', type='HalfFloatType')
    texture.filter = texture_filter
    texture.wrap = 'ClampToEdge'
    return texture
```

**Edge Cases:**
- **Precision:** The use of `Uint16Array` for storage and `HalfFloatType` for the texture limits voxel values to 16-bit precision [S1, unofficial]. If source data exceeds this range, clipping or normalization is required before packing [G].
- **Boundaries:** Wrapping is set to `ClampToEdge` [S1, unofficial]. Sampling at the boundary of a volume within the atlas will clamp to the edge of that volume, preventing bleeding into adjacent volumes in the atlas [S1, unofficial].

## Subtopics

### [3D Atlas Texture Creation](7164-3d-atlas-texture-creation.md)
Creates a half-precision 3D atlas texture and updates shader uniforms based on volume parameters. It focuses on the GPU-side resource allocation and uniform management rather than the CPU-side packing algorithm [G].

## Operating characteristics
- **Time Complexity:** $O(N \times V)$, where $N$ is the number of volumes and $V$ is the number of voxels per volume [G]. The packing is a linear pass over all data [G].
- **Memory Complexity:** $O(N \times V)$ [G]. The atlas size is the sum of all individual volume sizes [G].
- **Performance:** Not given in the sources.
- **Limitations:** Not given in the sources.

## Background
This method is implemented in the `three.js-volume-renderer` project by Donitzo [S1, unofficial]. It is designed for rendering animated volumetric data (such as NIfTI medical imaging files or fluid simulations) where multiple timesteps need to be visualized efficiently [S1, unofficial]. The approach leverages the 3D texture capabilities of WebGL/Three.js to map logical time steps to spatial coordinates within a single texture resource [S1, unofficial].

## Sources
[S1] three.js-volume-renderer, https://github.com/Donitzo/three.js-volume-renderer, fetched 2026-10-28 (unofficial)
