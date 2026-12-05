# Dynamic Gaussian Splatting Scene Management


## Overview
Dynamic Gaussian Splatting Scene Management handles the lifecycle of 3D Gaussian primitives in a rendering engine, enabling real-time scene updates by immediately copying incoming Gaussian batches to the GPU renderer [S1, unofficial]. It solves the problem of static scene loading by allowing continuous, batched additions of splats without full re-initialization, while managing device memory growth and camera parameter synchronization [S1, unofficial]. It differs from static loading methods by maintaining a mutable, capacity-grown device buffer that supports incremental appends and global scale modifications during runtime [S1, unofficial].

## How it works
The method manages a `DeviceScene` structure resident on the GPU, containing contiguous buffers for Gaussian attributes and metadata. It exposes a C-style API for initialization, appending, and rendering.

**Inputs and Outputs:**
- **Inputs:** Batched Gaussian data (means, quaternions, log-scales, opacities, SH coefficients), camera parameters (view matrix, intrinsics), and configuration (SH degree, capacity) [S1, unofficial].
- **Outputs:** Rendered images (RGBA8, depth, opacity) and scene state (splat count, capacity) [S1, unofficial].

**Data Structures:**
The core state is held in `DeviceScene` (device memory) and `HostRender` (pinned host memory) [S1, unofficial].

`DeviceScene` fields:
- `means`: `float3*` (Size: $N \times 3$)
- `quats`: `float4*` (Size: $N \times 4$)
- `scales`: `float3*` (Size: $N \times 3$)
- `opacities`: `float*` (Size: $N$)
- `features_dc`: `float3*` (Size: $N \times 3$)
- `features_sh`: `float3*` (Size: $N \times \text{num\_sh}$)
- `count`: `int64_t` (Current number of splats)
- `capacity`: `int64_t` (Allocated buffer size)
- `sh_degree`: `int` (Spherical Harmonics degree)
- `num_sh`: `int` (Number of SH coefficients per splat)

`HostRender` fields:
- `rgb`: `float3*` (Readback buffer)
- `scalar`: `float*` (Readback buffer for depth/opacity)
- `rgb_pixels`: `size_t`
- `scalar_pixels`: `size_t`

**Numbered Steps:**

1.  **Initialize Renderer:**
    - Validate `sh_degree` $\in [0, 4]$ and `initial_capacity` $\ge 0$ [S1, unofficial].
    - Reset engine state and release existing scene data [S1, unofficial].
    - Set `scene.sh_degree` and calculate `scene.num_sh` as:
      $$ \text{num\_sh} = (\text{sh\_degree} + 1)^2 - 1 $$
    - Reserve memory for `initial_capacity` [S1, unofficial].
    - Bind scene to engine [S1, unofficial].

2.  **Reserve Scene Capacity:**
    - If requested capacity $C_{req}$ > current capacity $C_{curr}$:
      - Calculate next capacity:
        $$ C_{next} = \max(C_{req}, \max(4096, C_{curr} \times 2)) $$
      - Grow all device buffers (`means`, `quats`, `scales`, `opacities`, `features_dc`) to size $C_{next}$ [S1, unofficial].
      - If `num_sh` > 0, grow `features_sh` to size $C_{next} \times \text{num\_sh}$ [S1, unofficial].
      - Update `scene.capacity` to $C_{next}$ [S1, unofficial].

3.  **Bind Scene to Engine:**
    - Set `state.cur_num_splats` = `scene.count` [S1, unofficial].
    - Set `state.max_num_splats` = `scene.capacity` [S1, unofficial].
    - Set `state.num_sh` = `scene.num_sh` and `state.sh_degree` = `scene.sh_degree` [S1, unofficial].
    - Create `DeviceVector` views for `means`, `quats`, `scales`, `opacities`, `features_dc` with size `capacity` [S1, unofficial].
    - If `num_sh` > 0, create `DeviceTensor2D` view for `features_sh` with dimensions `(capacity, num_sh, 3)`; else empty tensor [S1, unofficial].
    - Set `state.world.initialized` = true if `capacity` > 0 [S1, unofficial].

4.  **Append Splats:**
    - Validate `batch_count` $\ge 0$ and input arrays are non-null [S1, unofficial].
    - Calculate offset: `offset` = `scene.count` [S1, unofficial].
    - Check for integer overflow: if `scene.count` > `INT64_MAX` - `batch_count`, throw `std::overflow_error` [S1, unofficial].
    - Reserve space for `offset + batch_count` (triggering growth if necessary) [S1, unofficial].
    - Copy `means`, `quats`, `scales`, `opacities`, `features_dc` from host to device starting at `offset` [S1, unofficial].
    - If `num_sh` > 0, copy `features_sh` from host to device starting at `offset * num_sh` [S1, unofficial].
    - Increment `scene.count` by `batch_count` [S1, unofficial].
    - Bind scene to engine [S1, unofficial].

5.  **Set Camera:**
    - Validate `width`, `height` > 0 and `view_matrix`, `intrinsics` are non-null [S1, unofficial].
    - Initialize `dist_coeffs[8]` to zero [S1, unofficial].
    - Call `set_camera_params` with:
      - `width`, `height`
      - Projection type: "PINHOLE"
      - Distortion type: "NONE"
      - `view_matrix`: 1x4x4 float (row-major world-to-camera) [S1, unofficial]
      - `intrinsics`: 1x4 float ($f_x, f_y, c_x, c_y$) [S1, unofficial]
      - `dist_coeffs`: 1x8 float [S1, unofficial]
    - Set `width`, `height`, and `camera_ready` = true [S1, unofficial].

6.  **Set Scale Modifier:**
    - Validate `modifier` > 0 and is finite [S1, unofficial].
    - If `modifier` equals current `scale_modifier`, return [S1, unofficial].
    - Calculate log-delta:
      $$ \text{log\_delta} = \log(\text{requested\_modifier} / \text{scale\_modifier}) $$
    - Calculate `numel` = `scene.count` $\times 3$ [S1, unofficial].
    - Allocate device scratch buffer of size `max_chunk` ($2^{20}$) [S1, unofficial].
    - Loop over `numel` in chunks:
      - Copy `log_delta` to device chunk [S1, unofficial].
      - Call `float_add_into` on `scales` chunk and device `delta` chunk [S1, unofficial].
    - Free scratch buffer [S1, unofficial].
    - Update `scale_modifier` [S1, unofficial].

7.  **Render Color:**
    - Validate output buffer size $\ge$ `pixel_count` $\times 4$ [S1, unofficial].
    - If `scene.count` == 0, fill output with black (RGB 0,0,0) and alpha 255 [S1, unofficial].
    - Determine `render_sh_degree`:
      $$ \text{render\_sh\_degree} = \begin{cases} \min(\text{requested\_sh\_degree}, \text{scene.sh\_degree}) & \text{if requested} \ge 0 \\ \text{scene.sh\_degree} & \text{otherwise} \end{cases} $$
    - Call `forward_3dgs("3dgs", render_sh_degree, true)` [S1, unofficial].
    - Get RGB buffer from `state.fwd.renders` [S1, unofficial].
    - Resize `host.rgb` if needed [S1, unofficial].
    - Copy RGB from device to host [S1, unofficial].
    - Write RGB to output buffer using `write_gray_or_rgb` [S1, unofficial].

8.  **Render Depth:**
    - Validate output [S1, unofficial].
    - If `scene.count` == 0, fill black/alpha 255 [S1, unofficial].
    - Call `forward_3dgs` [S1, unofficial].
    - Get depth buffer from `state.fwd.renders` (index 1) [S1, unofficial].
    - Resize `host.scalar` if needed [S1, unofficial].
    - Copy depth from device to host [S1, unofficial].
    - Call `write_depth(output, pixel_count)` [S1, unofficial].

9.  **Render Opacity:**
    - Validate output [S1, unofficial].
    - If `scene.count` == 0, fill black/alpha 255 [S1, unofficial].
    - Call `forward_3dgs` [S1, unofficial].
    - Get transmittance buffer from `state.fwd.render_Ts` [S1, unofficial].
    - Resize `host.scalar` if needed [S1, unofficial].
    - Copy transmittance from device to host [S1, unofficial].
    - Loop over pixels to write opacity (implementation mirrors color/depth logic) [S1, unofficial].

**Parameters:**
- **SH Degree:** Integer, range $[0, 4]$. Determines spherical harmonic complexity [S1, unofficial].
- **Scale Modifier:** Float, must be positive and finite. Applied multiplicatively to splat scales via log-space addition [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
from typing import List
import math

def initialize_renderer(sh_degree: int, initial_capacity: int) -> None:
    if not (0 <= sh_degree <= 4):
        raise ValueError("sh_degree must be in [0, 4]")
    if initial_capacity < 0:
        raise ValueError("initial_capacity must be >= 0")
    reset_engine()
    release_scene_data()
    scene.sh_degree = sh_degree
    scene.num_sh = (sh_degree + 1) ** 2 - 1
    reserve_memory(initial_capacity)
    bind_scene_to_engine()

def reserve_capacity(requested_capacity: int) -> None:
    if requested_capacity > scene.capacity:
        current = scene.capacity
        next_cap = max(requested_capacity, max(4096, current * 2))
        grow_buffer(scene.means, next_cap * 3)
        grow_buffer(scene.quats, next_cap * 4)
        grow_buffer(scene.scales, next_cap * 3)
        grow_buffer(scene.opacities, next_cap)
        grow_buffer(scene.features_dc, next_cap * 3)
        if scene.num_sh > 0:
            grow_buffer(scene.features_sh, next_cap * scene.num_sh)
        scene.capacity = next_cap
        bind_scene_to_engine()

def append_splats(count: int, means: List[float], quats: List[float], 
                  log_scales: List[float], opacities: List[float], 
                  features_dc: List[float], features_sh: List[float]) -> None:
    if count < 0:
        raise ValueError("batch_count must be >= 0")
    if not all(x is not None for x in [means, quats, log_scales, opacities, features_dc, features_sh]):
        raise ValueError("Input arrays cannot be null")
    offset = scene.count
    if scene.count > 2**63 - 1 - count:
        raise OverflowError("Integer overflow in scene count")
    reserve_capacity(offset + count)
    copy_to_device(scene.means, offset * 3, means, count * 3)
    copy_to_device(scene.quats, offset * 4, quats, count * 4)
    copy_to_device(scene.scales, offset * 3, log_scales, count * 3)
    copy_to_device(scene.opacities, offset, opacities, count)
    copy_to_device(scene.features_dc, offset * 3, features_dc, count * 3)
    if scene.num_sh > 0:
        copy_to_device(scene.features_sh, offset * scene.num_sh, features_sh, count * scene.num_sh)
    scene.count += count
    bind_scene_to_engine()

def set_camera(width: int, height: int, view_matrix: List[List[float]], intrinsics: List[float]) -> None:
    if width <= 0 or height <= 0:
        raise ValueError("Width and height must be > 0")
    if view_matrix is None or intrinsics is None:
        raise ValueError("View matrix and intrinsics cannot be null")
    dist_coeffs = [0.0] * 8
    set_camera_params(width, height, "PINHOLE", "NONE", view_matrix, intrinsics, dist_coeffs)
    scene.width = width
    scene.height = height
    scene.camera_ready = True

def set_scale_modifier(modifier: float) -> None:
    if modifier <= 0 or not math.isfinite(modifier):
        raise ValueError("Modifier must be positive and finite")
    if modifier == scene.scale_modifier:
        return
    log_delta = math.log(modifier / scene.scale_modifier)
    numel = scene.count * 3
    scratch = allocate_device_buffer(1 << 20)
    for i in range(0, numel, 1 << 20):
        chunk_size = min(1 << 20, numel - i)
        copy_to_device(scratch, 0, [log_delta] * chunk_size, chunk_size)
        # Device-side addition kernel: float_add_into(scales_chunk, delta_chunk)
        for j in range(chunk_size):
            scene.scales[i + j] += log_delta
    free_device_buffer(scratch)
    scene.scale_modifier = modifier

def render_rgba8(output: List[int], pixel_count: int, requested_sh_degree: int) -> None:
    if len(output) < pixel_count * 4:
        raise ValueError("Output buffer too small")
    if scene.count == 0:
        fill_black_alpha_255(output, pixel_count)
        return
    render_sh_degree = min(requested_sh_degree, scene.sh_degree) if requested_sh_degree >= 0 else scene.sh_degree
    forward_3dgs("3dgs", render_sh_degree, True)
    rgb_device = state.fwd.renders.rgb
    resize_host_buffer(host.rgb, pixel_count)
    copy_from_device(host.rgb, rgb_device, pixel_count * 3)
    write_gray_or_rgb(output, host.rgb, pixel_count)
```

## Subtopics

### [Gaussian Splatting Scene Management & ROS2 Bridge](7494-gaussian-splatting-scene-management-ros2-bridge.md)
Manages dynamic lifecycle of 3D Gaussian splats within a rendering pipeline, bridging incoming data to the GPU renderer. It solves the problem of real-time scene updates by immediately copying incoming Gaussian batches to the renderer state. It differs from static loading by enabling continuous, batched updates without full re-initialization.

## Operating characteristics
- **Time Complexity:** Buffer growth is amortized constant time $O(1)$ per append due to doubling strategy [S1, unofficial]. Scale modification is $O(N)$ where $N$ is the number of splats, performed in chunks to manage memory [S1, unofficial]. Rendering complexity is Not given in the sources.
- **Memory Complexity:** $O(N \cdot D)$ where $D$ is the dimensionality of Gaussian attributes (positions, scales, rotations, opacities, SH coefficients) [S1, unofficial]. Capacity grows exponentially to minimize reallocations [S1, unofficial].
- **Measured Performance:** Not given in the sources.
- **Strengths:** Supports dynamic scene updates without re-initialization; efficient memory management via capacity growth; global scale modification via log-space addition for stability [S1, unofficial].
- **Limitations:** Requires careful handling of integer overflow for large scenes; scale modifier application is $O(N)$ and may cause latency spikes for very large $N$ [S1, unofficial].
- **When to use:** Real-time applications requiring dynamic addition of Gaussian primitives (e.g., SLAM, interactive editing) [S1, unofficial].
- **When not to use:** Not given in the sources.

## Background
Originated in the ROSplat project (Gaussian Splatting Meets ROS2) by Shady G. M., which integrates 3D Gaussian Splatting with ROS2 for robotic applications [S1, unofficial]. The method adapts the Spirula rendering backend's scene management capabilities to support dynamic updates via a C-style API, enabling real-time scene manipulation in a ROS2 environment [S1, unofficial].

## Sources
[S1] Gaussian Splatting Meets ROS2, https://github.com/shadygm/ROSplat, fetched 2026-10-26 (unofficial)
