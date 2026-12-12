# Progressive Interlaced SDF Loading

Also called: Interlaced Loading, Multi-pass Progressive SDF

## Overview
Progressive Interlaced SDF Loading is a technique to progressively fill a 3D Signed Distance Field (SDF) texture by iterating through voxels in multiple passes with decreasing resolution (increasing density), allowing for interactive preview updates before the full resolution is computed [S1, unofficial]. It decouples the visual feedback loop from the full-resolution computation, enabling the renderer to display a coarse approximation of the SDF immediately while fine details are calculated in subsequent passes [S1, unofficial].

## How it works

### Inputs and Outputs
*   **Inputs**:
    *   `bounding_box`: An array of two `Vector3<f32>` representing the minimum and maximum corners of the SDF domain [S1, unofficial].
    *   `max_voxels_side`: The maximum dimension size for the voxel grid, used to scale other dimensions to maintain aspect ratio [S1, unofficial].
    *   `loading_passes`: The number of passes for the interlaced loading. Default is 3 if resetting [S1, unofficial].
    *   `max_delta_time`: The maximum time allowed for the update loop to run, ensuring interactive framerate [S1, unofficial].
    *   `sdf_surface`: An object implementing the `SDFSurface` trait, providing the distance function and a `changed()` method returning an `Option` of bounding box [S1, unofficial].
*   **Outputs**:
    *   `CpuTexture3D`: A 3D texture containing the SDF data, updated incrementally [S1, unofficial].
    *   `update_count`: The number of voxels sampled/updated in the current frame [S1, unofficial].

### Data Structures
**LoadingManager**
Manages the iteration state across passes [S1, unofficial].
*   `step_size`: `u32`. The stride for voxel traversal. Initialized to $2^{passes-1}$ [S1, unofficial].
*   `next_index`: `Vector3<u32>`. The current voxel index $(x, y, z)$ being visited [S1, unofficial].
*   `iterations`: `u32`. The number of iterations completed in the current pass [S1, unofficial].
*   `total_iterations`: `u32`. The total number of iterations completed across all passes [S1, unofficial].
*   `limits`: `Vector3<u32>`. The dimensions of the voxel grid $(width, height, depth)$ [S1, unofficial].

**CpuTexture3D**
*   `name`: `String` [S1, unofficial].
*   `data`: `Vec<[f32; 4]>`. A 1D vector of RGBA floats. Size is $width \times height \times depth$. Initialized with `AIR_DIST` [S1, unofficial].
*   `width`, `height`, `depth`: `u32` [S1, unofficial].
*   `min_filter`, `mag_filter`: `Interpolation`. Set to `Nearest` for blocky visualization [S1, unofficial].
*   `wrap_s`, `wrap_t`, `wrap_r`: `Wrapping`. Set to `MirroredRepeat` [S1, unofficial].

**SDFViewer**
*   `tex0`: `CpuTexture3D`. The primary texture being written to [S1, unofficial].
*   `tex1`: `CpuTexture3D`. A secondary texture (ping-pong buffer), though the primary update logic writes to `tex0` [S1, unofficial].
*   `volume`: `Rc<RefCell<Gm<Mesh, SDFViewerMaterial>>>`. The mesh and material for rendering [S1, unofficial].
*   `loading_mgr`: `LoadingManager` [S1, unofficial].
*   `bounding_box`: `[Vector3<f32>; 2]` [S1, unofficial].
*   `changed_box`: `Option<[Vector3<f32>; 2]>` [S1, unofficial].
*   `changed_box_while_loading`: `bool` [S1, unofficial].
*   `ctx`: `three_d::Context` [S1, unofficial].

### Algorithm Steps
1.  **Initialization**:
    *   Calculate voxel dimensions (`limits`) from `bounding_box` and `max_voxels_side`. The dimension with the largest size in the bounding box is set to `max_voxels_side`, and others are scaled proportionally [S1, unofficial].
    *   Initialize `CpuTexture3D` with `AIR_DIST` for all voxels [S1, unofficial].
    *   Initialize `LoadingManager` with `limits` and `loading_passes`. Call `reset(passes)` [S1, unofficial].
2.  **LoadingManager Reset**:
    *   Set `step_size` to $2^{passes-1}$. If `passes` is 0 or negative, use `max(1, passes)` to ensure at least one pass [S1, unofficial].
    *   Set `next_index` to $(0, 0, 0)$.
    *   Set `iterations` to 0.
    *   Set `total_iterations` to 0 [S1, unofficial].
3.  **Update Loop (Per Frame)**:
    *   Check if `sdf_surface` has changed via `changed()` [S1, unofficial]. If changed, merge bounding boxes and reset `LoadingManager` with 3 passes [S1, unofficial].
    *   Record start time using `instant::Instant` [S1, unofficial].
    *   While `time_elapsed < max_delta_time` AND `LoadingManager` is not idle:
        *   Get next voxel index `v` from `LoadingManager.next()` [S1, unofficial].
        *   If `v` is `None`, break loop.
        *   Compute flat index using the formula below.
        *   Compute SDF value at `v` using `sdf_surface` [G].
        *   Update `tex0.data[flat_index]` with the computed value [S1, unofficial].
        *   Increment `update_count`.
        *   Check time limit [S1, unofficial].
    *   Ensure at least one iteration is performed if the time limit is reached [S1, unofficial].
4.  **LoadingManager Iterator (`next`)**:
    *   If `step_size` is 0, return `None` [S1, unofficial].
    *   Increment `iterations` and `total_iterations` [S1, unofficial].
    *   Return `next_index` [S1, unofficial].
    *   Advance `next_index.x` by `step_size` [S1, unofficial].
    *   If `next_index.x >= limits.x`:
        *   Reset `next_index.x` to 0.
        *   Increment `next_index.y` by `step_size` [S1, unofficial].
        *   If `next_index.y >= limits.y`:
            *   Reset `next_index.y` to 0.
            *   Increment `next_index.z` by `step_size` [S1, unofficial].
            *   If `next_index.z >= limits.z`:
                *   Decrement `step_size` to the previous power of 2: `step_size = prev_power_of_2(step_size - 1)` [S1, unofficial].
                *   If `step_size` becomes 0, the next call to `next()` will return `None` [S1, unofficial].
                *   Reset `next_index` to $(0, 0, 0)$.
                *   Reset `iterations` to 0 [S1, unofficial].
5.  **Helper: `prev_power_of_2`**:
    *   Returns the largest power of 2 less than or equal to the input. For input 0, it returns 0 [S1, unofficial].

### Formulas
*   **Flat Index**: Maps 3D voxel coordinates to a 1D array index using row-major order:
    $$ \text{flat\_index} = (z \times \text{height} + y) \times \text{width} + x $$
    where `width`, `height`, and `depth` are the dimensions of the 3D texture [S1, unofficial].

### Parameters
*   `AIR_DIST`: `f32`. Default value for uncomputed SDF values. Set to $0.1 + 0.001234 = 0.101234$. This value is small to avoid graphical artifacts but not too small to slow down rendering [S1, unofficial].
*   `max_voxels_side`: `usize`. Maximum dimension size for the voxel grid [S1, unofficial].
*   `loading_passes`: `usize`. Number of passes. Default 3 [S1, unofficial].
*   `max_delta_time`: `f64`. Time limit per update loop [S1, unofficial].

### Edge Cases and Pitfalls
*   **Texture Format**: The texture data must be `RgbaF32`. If not, the code panics with 'developer error: expected RgbaF32 texture data' [S1, unofficial].
*   **Step Size Zero**: If `step_size` is 1, `step_size - 1` is 0. `prev_power_of_2(0)` returns 0, causing the next pass to terminate immediately [S1, unofficial].
*   **Bounding Box Consistency**: The code assumes the SDF surface is consistent and the `changed()` method returns accurate bounding boxes [S1, unofficial].
*   **SDF Surface Modification**: The code assumes the SDF surface is not modified during the update process [S1, unofficial].
*   **Time Limit**: The update loop ensures at least one iteration is performed if needed, even if the time limit is reached [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import time
import math
from dataclasses import dataclass
from typing import Optional, Tuple

def prev_power_of_2(n: int) -> int:
    """Returns the largest power of 2 less than or equal to n. Returns 0 if n <= 0."""
    if n <= 0:
        return 0
    return 1 << (n.bit_length() - 1)

@dataclass
class LoadingManager:
    limits: Tuple[int, int, int]  # (width, height, depth)
    step_size: int
    next_index: Tuple[int, int, int]
    iterations: int
    total_iterations: int

    def reset(self, passes: int):
        effective_passes = max(1, passes)
        self.step_size = 1 << (effective_passes - 1)
        self.next_index = (0, 0, 0)
        self.iterations = 0
        self.total_iterations = 0

    def next(self) -> Optional[Tuple[int, int, int]]:
        if self.step_size == 0:
            return None
        self.iterations += 1
        self.total_iterations += 1
        idx = self.next_index
        x, y, z = idx
        w, h, d = self.limits
        x += self.step_size
        if x >= w:
            x = 0
            y += self.step_size
            if y >= h:
                y = 0
                z += self.step_size
                if z >= d:
                    self.step_size = prev_power_of_2(self.step_size - 1)
                    if self.step_size == 0:
                        return idx
                    x = 0
                    y = 0
                    z = 0
                    self.iterations = 0
        self.next_index = (x, y, z)
        return idx

    def passes_left(self) -> int:
        if self.step_size == 0:
            return 0
        return int(math.log2(self.step_size)) + 1

    def len(self) -> int:
        """Calculates remaining iterations by summing steps for each pass."""
        remaining = 0
        s = self.step_size
        w, h, d = self.limits
        while s > 0:
            remaining += ((w + s - 1) // s) * ((h + s - 1) // s) * ((d + s - 1) // s)
            s = prev_power_of_2(s - 1)
        return remaining

class CpuTexture3D:
    def __init__(self, limits: Tuple[int, int, int]):
        self.width, self.height, self.depth = limits
        self.data = [0.101234] * (self.width * self.height * self.depth)
        self.min_filter = "Nearest"
        self.mag_filter = "Nearest"
        self.wrap_s = "MirroredRepeat"
        self.wrap_t = "MirroredRepeat"
        self.wrap_r = "MirroredRepeat"

class SDFViewer:
    def __init__(self, bounding_box: list, max_voxels_side: int, loading_passes: int = 3):
        self.bounding_box = bounding_box
        self.max_voxels_side = max_voxels_side
        self.loading_passes = loading_passes
        self.limits = self._calculate_limits(bounding_box, max_voxels_side)
        self.tex0 = CpuTexture3D(self.limits)
        self.loading_mgr = LoadingManager(self.limits, 0, (0, 0, 0), 0, 0)
        self.loading_mgr.reset(loading_passes)
        self.ctx = None
        self.sdf_surface = None

    def _calculate_limits(self, bb: list, max_side: int) -> Tuple[int, int, int]:
        min_v, max_v = bb[0], bb[1]
        size = (max_v.x - min_v.x, max_v.y - min_v.y, max_v.z - min_v.z)
        max_dim = max(size)
        if max_dim == 0:
            return (1, 1, 1)
        scale = max_side / max_dim
        return (max(1, int(size[0] * scale)), max(1, int(size[1] * scale)), max(1, int(size[2] * scale)))

    def update(self, sdf_surface, max_delta_time: float) -> int:
        self.sdf_surface = sdf_surface
        changed_box = sdf_surface.changed()
        if changed_box is not None:
            self.loading_mgr.reset(3)
        if self.loading_mgr.step_size == 0:
            return 0
        start_time = time.monotonic()
        updates = 0
        while True:
            if time.monotonic() - start_time > max_delta_time:
                break
            voxel = self.loading_mgr.next()
            if voxel is None:
                break
            x, y, z = voxel
            w, h, d = self.limits
            flat_index = (z * h + y) * w + x
            dist = sdf_surface.distance(x, y, z)
            self.tex0.data[flat_index] = [dist, 0.0, 0.0, 0.0]
            updates += 1
        if updates == 0:
            voxel = self.loading_mgr.next()
            if voxel is not None:
                x, y, z = voxel
                w, h, d = self.limits
                flat_index = (z * h + y) * w + x
                dist = sdf_surface.distance(x, y, z)
                self.tex0.data[flat_index] = [dist, 0.0, 0.0, 0.0]
                updates = 1
        return updates
```

## Operating characteristics
*   **Time Complexity**: The number of iterations in the loading manager is proportional to the total number of voxels divided by the step size, summed over all passes [S1, unofficial].
*   **Memory Complexity**: $O(N)$ for the 3D texture data, where $N = width \times height \times depth$ [S1, unofficial].
*   **Measured Performance**: The method is designed for interactive performance, using `max_delta_time` to limit the work per frame [S1, unofficial]. Test cases include cube sizes $2\times2\times2$, $8\times8\times8$, $64\times64\times64$, non-cube $11\times11\times11$, and non-cube $8\times11\times17$ [S1, unofficial].
*   **Strengths**: Provides immediate visual feedback with a coarse SDF, improving user experience during loading [S1, unofficial].
*   **Limitations**: Requires multiple passes to achieve full resolution [S1, unofficial]. The ping-pong buffer (`tex1`) is present but not fully utilized in the primary update logic described, potentially leading to confusion about its purpose [S1, unofficial].
*   **When to Use**: Interactive SDF viewers where immediate preview is valuable [G].
*   **When Not to Use**: Batch processing where full resolution is required immediately, or when memory bandwidth is severely constrained and multiple texture copies are prohibitive [G].

## Background
*   **Origin**: This method is implemented in the `yeicor/sdf-viewer` project, an unofficial tool for visualizing Signed Distance Fields [S1, unofficial].
*   **History**: The technique leverages the concept of progressive rendering, adapted for 3D voxel grids [S1, unofficial]. By starting with a sparse grid (large step size) and refining it, the viewer can display a recognizable shape quickly [S1, unofficial].
*   **Usage**: Used in the `SDFViewer` application to manage the loading of SDF textures, allowing users to interact with the scene while the full resolution SDF is being computed in the background [S1, unofficial].

## Sources

[S1] yeicor/sdf-viewer, https://github.com/yeicor/sdf-viewer, fetched 2026-10-27 (unofficial)
