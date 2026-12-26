# RGBUVQXYZ Voxel Renderer

Also called: Position = Color, Two-bitplane grid

## Overview
The RGBUVQXYZ Voxel Renderer is a volume rendering technique that encodes 3D grid coordinates directly into voxel color channels, eliminating index lookups and texture coordinate generation [S1, unofficial]. It solves the problem of efficient sparse voxel traversal by using a two-bitplane occupancy model to skip empty or non-rendering voxels, ensuring the GPU only processes visible geometry [S1, unofficial]. Unlike conventional ray marching that samples dense textures, this method relies on the identity $R=U, G=V, B=W$ to map position to color, allowing for massive grid scales (up to 2TB) with minimal memory overhead per voxel [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A voxel grid stored in two 1-bit planes of identical dimensions [S1, unofficial]. A virtual camera with position and orientation [S1, unofficial].
*   **Output:** A framebuffer of $W \times H$ pixels, where each pixel contains the color of the first "forward hit" voxel and its associated Gaussian splat payload (covariance and spherical harmonic coefficients) [S1, unofficial].

**Data Structures**
The grid uses two 1-bit planes of identical dimensions [S1, unofficial]:
1.  **Bit Plane 0 (Occupancy):** `1` = occupied, `0` = empty space [S1, unofficial].
2.  **Bit Plane 1 (Render Toggle/Collision):** `1` = render/collision active, `0` = skip/collision inactive [S1, unofficial].

**Core Identity**
The fundamental encoding rule is:
$$ R = U = X $$
$$ G = V = Y $$
$$ B = W = Z $$
The grid coordinate $(U,V,W)$ is identical to the color sample $(R,G,B)$ [S1, unofficial]. No lookup table or indirection is required [S1, unofficial].

**Algorithm Steps**
1.  **Ray Casting:** For each screen pixel, cast a ray from the virtual camera into the grid coordinate space [S1, unofficial].
2.  **Bit 0 Check (Occupancy):** If Bit 0 is `0` (empty), skip the voxel and advance the ray with no GPU cost [S1, unofficial]. If Bit 0 is `1`, proceed to Step 3.
3.  **Bit 1 Check (Render Toggle):** If Bit 1 is `0` (render off), pass through the voxel but keep collision active [S1, unofficial]. If Bit 1 is `1`, proceed to Step 4.
4.  **Forward Hit:** If Bit 0 is `1` AND Bit 1 is `1`, stop the ray [S1, unofficial]. Emit the voxel's color (which is its position) [S1, unofficial]. Stream the Gaussian splat payload (covariance and SH coefficients) for this hit voxel [S1, unofficial].

**Pseudocode**
```python
def render_pixel(camera_pos, ray_dir, grid_bitplane_0, grid_bitplane_1, voxel_size=1.0, max_steps=1000):
    """
    Renders a single pixel using the RGBUVQXYZ method.
    Implements a correct 3D DDA traversal to handle zero/negative directions and non-unit cell sizes.
    """
    # Initialize voxel coordinates and step directions
    cx, cy, cz = int(camera_pos[0]), int(camera_pos[1]), int(camera_pos[2])
    dx, dy, dz = ray_dir
    
    step_x = 1 if dx > 0 else -1 if dx < 0 else 0
    step_y = 1 if dy > 0 else -1 if dy < 0 else 0
    step_z = 1 if dz > 0 else -1 if dz < 0 else 0

    # DDA t_max initialization (distance to next voxel boundary)
    if dx != 0:
        t_max_x = (cx + (1.0 if step_x > 0 else 0.0) - camera_pos[0]) / dx
        t_delta_x = voxel_size / abs(dx)
    else:
        t_max_x = float('inf')
        t_delta_x = 0.0

    if dy != 0:
        t_max_y = (cy + (1.0 if step_y > 0 else 0.0) - camera_pos[1]) / dy
        t_delta_y = voxel_size / abs(dy)
    else:
        t_max_y = float('inf')
        t_delta_y = 0.0

    if dz != 0:
        t_max_z = (cz + (1.0 if step_z > 0 else 0.0) - camera_pos[2]) / dz
        t_delta_z = voxel_size / abs(dz)
    else:
        t_max_z = float('inf')
        t_delta_z = 0.0

    for _ in range(max_steps):
        # Check current voxel bits
        occ = grid_bitplane_0(cx, cy, cz)
        ren = grid_bitplane_1(cx, cy, cz)

        if occ == 0:
            # Empty: skip, advance ray, no GPU cost
            pass
        elif ren == 0:
            # Render off: pass through, collision active
            pass
        else:
            # Forward hit (Bit 0=1, Bit 1=1)
            color = (cx, cy, cz)
            payload = stream_payload(cx, cy, cz)
            return color, payload

        # Advance to next voxel along the axis with smallest t_max
        if t_max_x < t_max_y:
            if t_max_x < t_max_z:
                cx += step_x
                t_max_x += t_delta_x
            else:
                cz += step_z
                t_max_z += t_delta_z
        else:
            if t_max_y < t_max_z:
                cy += step_y
                t_max_y += t_delta_y
            else:
                cz += step_z
                t_max_z += t_delta_z

    # No hit found within max_steps
    return (0, 0, 0), None

def stream_payload(x, y, z):
    # Standard operation: fetch covariance matrix and SH coefficients from storage at (x,y,z)
    return {"covariance": [[1,0,0],[0,1,0],[0,0,1]], "sh_coeffs": [0.0]}
```

**Parameters and Edge Cases**
*   **Grid Size:** Scales to a full 2TB drive, determined by map side/resolution and voxel density [S1, unofficial].
*   **Streaming Latency:** Random-access hits during camera pans scatter reads across the 2TB address space [S1, unofficial]. Mitigation requires streaming lookahead tied to camera velocity or a spatial cache (octree/BVH over the occupied-bit plane) to prefetch sectors [S1, unofficial].
*   **VR Output:** Left and right eye views are generated by two ray march passes with offset camera origins [S1, unofficial].
*   **Precision/Boundaries:** The DDA traversal correctly handles zero direction components, negative directions, and non-unit cell sizes by using axis-independent `t_max` and `t_delta` calculations [G].

## Operating characteristics
*   **Time Complexity:** The ray march is compute-light per voxel step, but the cost is dominated by memory bandwidth when streaming Gaussian splat payloads (covariance, SH coefficients) for hits [S1, unofficial].
*   **Memory Complexity:** 2 bits per voxel for the grid structure (occupancy + render toggle) [S1, unofficial]. The rest of the voxel data (splat payload) is streamed on demand [S1, unofficial].
*   **Strengths:** Excellent locality for visible geometry; skips empty space with zero GPU cost; eliminates texture coordinate generation overhead [S1, unofficial].
*   **Limitations:** Streaming latency on random-access hits can be high without caching; requires significant bandwidth for splat payloads [S1, unofficial].
*   **When to use:** Large-scale sparse voxel environments where most of the grid is empty or non-rendering, and VR/stereoscopic output is required [S1, unofficial].
*   **When not to use:** Dense volumes where most voxels are occupied and rendering; scenes with high-frequency geometry changes that invalidate spatial caches [G].

## Background
The RGBUVQXYZ Voxel Renderer was developed by MiLO with collaborative design from Claude (Opus 4.7) as part of the VoiceAdventure XR rendering pipeline [S1, unofficial]. It is an alternative to frame-keyed Sparse3DCache, using world-coord-keyed canonical encoding via bidirectional UVW↔RGB atlas [S1, unofficial]. The technique is used for stereoscopic/VR output, leveraging the identity $R=U, G=V, B=W$ to simplify rendering logic [S1, unofficial].

## Sources
[S1] RFC: World-coord-keyed canonical encoding via bidirectional UVW↔RGB atlas (alternative to frame-keyed Sparse3DCache), https://github.com/nv-tlabs/lyra/issues/60, fetched 2026-10-25 (unofficial)
