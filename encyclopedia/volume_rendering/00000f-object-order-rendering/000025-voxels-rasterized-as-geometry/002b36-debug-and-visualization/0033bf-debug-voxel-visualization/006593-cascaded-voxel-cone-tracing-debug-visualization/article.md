# Cascaded Voxel Cone Tracing Debug Visualization

Also called: Voxel Cone Tracing Debug Views

## Overview
This method renders ray-traced voxel data from a cascaded voxel cone tracing system into a 2D image buffer to visualize specific voxel attributes [S1, unofficial]. It supports four distinct debug modes (opacity, color, energy, and normals) to inspect the internal state of the voxelization and lighting pipeline [S1, unofficial]. Unlike standard rendering which produces a final lit image, this technique isolates and composites raw voxel data for diagnostic purposes [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Inputs:** Inverted camera view and projection matrices, voxel cascade data (opacity, color, energy, normals), a debug mode selector, and output resolution [S1, unofficial].
*   **Outputs:** A 2D RGBA16F image buffer containing the debug visualization [S1, unofficial].

**Data Structures**
The implementation relies on specific Uniform Buffer Objects (UBOs) and Storage Buffer Objects (SSBOs)/Textures [S1, unofficial]:
1.  **`CommonUBO`** (std140, set 2, binding 0): `uvec4 cascade_size` (xyz component stores size), `uvec4 cascade_mask`, `uint n_cascades`, `float min_voxel_size`, `vec4 anchors[MAX_CASCADES]` [S1, unofficial].
2.  **`DebugUBO`** (std140, set 2, binding 1): `mat4 camera_view_matrix_inv`, `mat4 camera_projection_matrix_inv`, `uint debug_view` [S1, unofficial].
3.  **`DiffuseCascades`** (std430, set 0, binding 3): Flat array of `uint` values representing packed voxel data [S1, unofficial].
4.  **`OpacityCascades`** (std430, set 0, binding 2): Flat array of `float` values [S1, unofficial].
5.  **`u_energy_cascades`** (set 0, binding 0): 3D sampler (`sampler3D`) [S1, unofficial].
6.  **`u_color_cascades`** (set 0, binding 1): 3D sampler (`sampler3D`) [S1, unofficial].
7.  **`u_color_target`** (set 1, binding 0): 2D storage image with format `rgba16f` [S1, unofficial].

**Algorithm Steps**
The visualization is performed per-pixel via a compute or fragment shader loop [S1, unofficial].

1.  **Ray Initialization:**
    *   Compute `ray_origin` from the camera view inverse matrix applied to `[0, 0, 0, 1]` [S1, unofficial]:
        $$ray_{origin} = V_{inv} \times [0, 0, 0, 1]^T$$
    *   Unproject the current pixel's UV coordinates through the inverse projection matrix to get near (`src`) and far (`dst`) plane points in world space, then apply the inverse view matrix [S1, unofficial].
    *   Compute direction: $ray_{dir} = normalize(dst - src)$ [S1, unofficial].

2.  **Accumulation Setup:**
    *   Initialize accumulator: $acc = vec4(0.0)$ [S1, unofficial].
    *   Initialize position: $pos = ray_{origin}$ [S1, unofficial].
    *   Initialize step size: $step = min\_voxel\_size \times 0.25$ [S1, unofficial].

3.  **Ray Marching Loop:**
    *   Iterate up to 1024 times [S1, unofficial].
    *   Increment distance $d$ by $step$ [S1, unofficial].
    *   Advance position: $pos += step \times ray_{dir}$ [S1, unofficial].
    *   Increase step size by 1%: $step_{i+1} = step_i \times 1.01$ [S1, unofficial].
    *   **Boundary Check:** If the global invocation ID exceeds the output resolution (640x360), return early [S1, unofficial].

4.  **Attribute Fetching and Accumulation:**
    Depending on `debug_view`, fetch voxel data and update $acc$ using the standard alpha compositing rule [S1, unofficial]:
    $$C_{acc} = C_{acc} + C_{voxel} \times \rho \times (1 - \rho_{acc})$$
    $$\rho_{acc} = \rho_{acc} + \rho \times (1 - \rho_{acc})$$
    Where $C_{voxel}$ is the voxel color/value, $\rho$ is opacity, and $\rho_{acc}$ is accumulated alpha [S1, unofficial].

    *   **Debug View 0 (Opacity):**
        *   Fetch opacity: $\rho = voxelAt(pos)$ [S1, unofficial].
        *   Fetch cascade index: $c = cascadeAt(pos)$ [S1, unofficial].
        *   Fetch cascade color: $C_{voxel} = cascade\_colors[c \pmod 8]$ [S1, unofficial].
        *   Apply exponential decay: $C_{voxel} *= max(exp(-d \times 0.1), 0.01)$ [S1, unofficial].
        *   Accumulate: $acc.rgb += C_{voxel} \times \rho \times (1.0 - acc.a)$; $acc.a += \rho \times (1.0 - acc.a)$ [S1, unofficial].

    *   **Debug View 1 (Color):**
        *   Fetch voxel color: $C_{voxel} = voxelAt2(pos)$ [S1, unofficial].
        *   Accumulate: $acc.rgb += 0.5 \times C_{voxel}.rgb \times C_{voxel}.a \times (1.0 - acc.a)$; $acc.a += C_{voxel}.a \times (1.0 - acc.a)$ [S1, unofficial].

    *   **Debug View 2 (Energy):**
        *   Compute basis vector: $basis = vec4(-ray_{dir} \times \sqrt{\frac{3}{4\pi}}, \frac{1}{\sqrt{4\pi}})$ [S1, unofficial].
        *   Fetch voxel energy: $E = voxelEnergyAt(pos)$ [S1, unofficial].
        *   Compute energy value: $energy = dot(basis, E)$ [S1, unofficial].
        *   Fetch voxel color: $C_{base} = voxelColorAt(pos)$ [S1, unofficial].
        *   Combine: $C_{voxel} = vec4(energy \times C_{base}.rgb, C_{base}.a)$ [S1, unofficial].
        *   Accumulate: $acc.rgb += 0.5 \times C_{voxel}.rgb \times C_{voxel}.a \times (1.0 - acc.a)$; $acc.a += C_{voxel}.a \times (1.0 - acc.a)$ [S1, unofficial].

    *   **Debug View 3 (Normals):**
        *   Fetch packed data: $packed = packedAt(pos)$ [S1, unofficial].
        *   Unpack normal: $N = unpackNormal(packed)$ [S1, unofficial].
        *   Unpack opacity: $\rho = unpackOpacity(packed)$ [S1, unofficial].
        *   Accumulate: $acc.rgb += N \times \rho \times (1.0 - acc.a)$; $acc.a += \rho \times (1.0 - acc.a)$ [S1, unofficial].

    *   **Early Exit:** If $acc.a > 0.99$, break the loop [S1, unofficial].

5.  **Final Compositing:**
    *   Initialize background color from ray direction: $C_{bg} = vec4(0.5 \times ray_{dir} + 0.5, 1.0)$ [S1, unofficial].
    *   Blend accumulated color with background:
        $$C_{out} = (1 - \rho_{acc}) C_{bg} + \rho_{acc} C_{acc}$$
    *   Store result to `u_color_target` at `global_id` [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

# Constants from evidence
MAX_ITERATIONS = 1024
OPACITY_THRESHOLD = 0.99
STEP_GROWTH = 1.01
INITIAL_STEP_MULT = 0.25
DECAY_FACTOR = 0.1
MIN_COLOR_VALUE = 0.01
COLOR_MULTIPLIER = 0.5
OUTPUT_WIDTH = 640
OUTPUT_HEIGHT = 360
PI = math.pi

# Helper functions: Sources do not provide implementation; 
# standard voxel grid lookup with cascade index bounds check (>= n_cascades returns 0) is assumed.
def voxelAt(pos): ...  # Sources do not provide it.
def cascadeAt(pos): ...  # Sources do not provide it.
def voxelAt2(pos): ...  # Sources do not provide it.
def voxelEnergyAt(pos): ...  # Sources do not provide it.
def voxelColorAt(pos): ...  # Sources do not provide it.
def packedAt(pos): ...  # Sources do not provide it.
def unpackNormal(packed): ...  # Sources do not provide it.
def unpackOpacity(packed): ...  # Sources do not provide it.

def unproject(uv, inv_proj, inv_view, near_z, far_z):
    """Standard unprojection: transform clip space to world space."""
    clip_near = (uv[0], uv[1], near_z, 1.0)
    clip_far = (uv[0], uv[1], far_z, 1.0)
    src = inv_proj @ clip_near
    src = inv_view @ src
    dst = inv_proj @ clip_far
    dst = inv_view @ dst
    return src[:3], dst[:3]

def compute_debug_view(global_id, output_buffer, camera_view_inv, camera_proj_inv, 
                       min_voxel_size, n_cascades, debug_view):
    
    # Boundary check
    if global_id[0] >= OUTPUT_WIDTH or global_id[1] >= OUTPUT_HEIGHT:
        return

    # 1. Ray Initialization
    uv = (global_id[0] / OUTPUT_WIDTH, global_id[1] / OUTPUT_HEIGHT)
    src, dst = unproject(uv, camera_proj_inv, camera_view_inv, -1.0, 1.0)
    ray_dir = (dst[0]-src[0], dst[1]-src[1], dst[2]-src[2])
    ray_dir_len = math.sqrt(ray_dir[0]**2 + ray_dir[1]**2 + ray_dir[2]**2)
    ray_dir = (ray_dir[0]/ray_dir_len, ray_dir[1]/ray_dir_len, ray_dir[2]/ray_dir_len)
    ray_origin = (camera_view_inv[3][0], camera_view_inv[3][1], camera_view_inv[3][2])

    # 2. Accumulation Setup
    acc = (0.0, 0.0, 0.0, 0.0)
    pos = ray_origin
    step = min_voxel_size * INITIAL_STEP_MULT
    d = 0.0

    # 3. Ray Marching Loop
    for _ in range(MAX_ITERATIONS):
        d += step
        pos = (pos[0] + step * ray_dir[0], pos[1] + step * ray_dir[1], pos[2] + step * ray_dir[2])
        step *= STEP_GROWTH

        # Fetch and Accumulate based on debug_view
        cascade_idx = cascadeAt(pos)
        if cascade_idx >= n_cascades:
            cascade_idx = 0  # Fallback per evidence pitfall

        if debug_view == 0:  # Opacity
            occlusion = voxelAt(pos)
            cascade_colors = [
                (1.0, 0.0, 0.0, 1.0), (0.0, 1.0, 0.0, 1.0),
                (0.0, 0.0, 1.0, 1.0), (1.0, 1.0, 0.0, 1.0),
                (1.0, 0.0, 1.0, 1.0), (0.0, 1.0, 1.0, 1.0),
                (1.0, 0.5, 0.0, 1.0), (0.5, 0.5, 0.5, 1.0)
            ]
            voxel_color = cascade_colors[cascade_idx % 8]
            decay = max(math.exp(-d * DECAY_FACTOR), MIN_COLOR_VALUE)
            voxel_color = (voxel_color[0]*decay, voxel_color[1]*decay, voxel_color[2]*decay, voxel_color[3])
            acc = (acc[0] + voxel_color[0]*occlusion*(1.0-acc[3]), acc[1] + voxel_color[1]*occlusion*(1.0-acc[3]),
                   acc[2] + voxel_color[2]*occlusion*(1.0-acc[3]), acc[3] + occlusion*(1.0-acc[3]))
            
        elif debug_view == 1:  # Color
            voxel_color = voxelAt2(pos)
            acc = (acc[0] + COLOR_MULTIPLIER*voxel_color[0]*voxel_color[3]*(1.0-acc[3]),
                   acc[1] + COLOR_MULTIPLIER*voxel_color[1]*voxel_color[3]*(1.0-acc[3]),
                   acc[2] + COLOR_MULTIPLIER*voxel_color[2]*voxel_color[3]*(1.0-acc[3]),
                   acc[3] + voxel_color[3]*(1.0-acc[3]))
            
        elif debug_view == 2:  # Energy
            sqrt_3_4pi = math.sqrt(3.0 / (4.0 * PI))
            inv_sqrt_4pi = 1.0 / math.sqrt(4.0 * PI)
            basis = (-ray_dir[0]*sqrt_3_4pi, -ray_dir[1]*sqrt_3_4pi, -ray_dir[2]*sqrt_3_4pi, inv_sqrt_4pi)
            voxel_energy = voxelEnergyAt(pos)
            energy = basis[0]*voxel_energy[0] + basis[1]*voxel_energy[1] + basis[2]*voxel_energy[2] + basis[3]*voxel_energy[3]
            voxel_color_base = voxelColorAt(pos)
            voxel_color = (energy*voxel_color_base[0], energy*voxel_color_base[1], energy*voxel_color_base[2], voxel_color_base[3])
            acc = (acc[0] + COLOR_MULTIPLIER*voxel_color[0]*voxel_color[3]*(1.0-acc[3]),
                   acc[1] + COLOR_MULTIPLIER*voxel_color[1]*voxel_color[3]*(1.0-acc[3]),
                   acc[2] + COLOR_MULTIPLIER*voxel_color[2]*voxel_color[3]*(1.0-acc[3]),
                   acc[3] + voxel_color[3]*(1.0-acc[3]))
            
        elif debug_view == 3:  # Normals
            packed = packedAt(pos)
            normal = unpackNormal(packed)
            opacity = unpackOpacity(packed)
            acc = (acc[0] + normal[0]*opacity*(1.0-acc[3]), acc[1] + normal[1]*opacity*(1.0-acc[3]),
                   acc[2] + normal[2]*opacity*(1.0-acc[3]), acc[3] + opacity*(1.0-acc[3]))

        # Early exit
        if acc[3] > OPACITY_THRESHOLD:
            break

    # 4. Final Compositing
    bg_color = (0.5*ray_dir[0]+0.5, 0.5*ray_dir[1]+0.5, 0.5*ray_dir[2]+0.5, 1.0)
    out_color = ((1.0-acc[3])*bg_color[0] + acc[3]*acc[0],
                 (1.0-acc[3])*bg_color[1] + acc[3]*acc[1],
                 (1.0-acc[3])*bg_color[2] + acc[3]*acc[2],
                 (1.0-acc[3])*bg_color[3] + acc[3]*acc[3])
    
    output_buffer[global_id] = out_color
```

**Pitfalls**
*   **Early exit condition:** The loop breaks when accumulated alpha exceeds 0.99 to prevent unnecessary computation for opaque regions [S1, unofficial].
*   **Boundary check:** The shader returns early if the global invocation ID exceeds the output resolution (640x360) [S1, unofficial].
*   **Cascade index out of bounds:** The helper functions check if the computed cascade index is greater than or equal to `n_cascades` and return 0 or 0.0 if true [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of ray steps, capped at 1024 iterations per pixel [S1, unofficial]. The 1% step size growth per iteration means the ray covers increasing distances, which can reduce steps in empty space but risks missing thin features if the step exceeds voxel dimensions [S1, unofficial].
*   **Memory Complexity:** Low. The method primarily uses the existing voxel cascade storage buffers and textures without allocating additional large temporary buffers beyond the output image [S1, unofficial].
*   **Performance:** The implementation targets an output resolution of 640x360 pixels [S1, unofficial]. The early exit condition ($acc.a > 0.99$) significantly reduces computation for opaque regions [S1, unofficial].
*   **Strengths:** Provides immediate visual feedback on voxel data integrity, cascade boundaries, and energy distribution [S1, unofficial]. The exponential decay in Debug View 0 helps visualize depth attenuation [S1, unofficial].
*   **Limitations:** The fixed maximum iteration count (1024) may lead to incomplete tracing for very deep scenes if the step size grows too quickly [S1, unofficial]. The visualization relies on implementation-specific voxel layout and helper functions (`voxelAt`, etc.) which are not standardized [S1, unofficial].

## Background
This technique originates from an implementation of cascaded voxel cone tracing designed to handle dynamic geometry and large scenes [S1, unofficial]. It was developed as part of a project using Zig and SDL3, visualizing data from the Sponza scene [S1, unofficial]. The debug views allow developers to inspect the internal state of the voxelization pipeline, such as opacity accumulation, color storage, energy vectors, and normal packing [S1, unofficial].

## Sources
[S1] Sandalmoth/voxel-cone-tracing, https://github.com/Sandalmoth/voxel-cone-tracing, fetched 2026-10-26 (unofficial)
