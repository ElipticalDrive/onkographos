# Window/Level Volume Raycasting with Bricking

Also called: LQ/HQ Volume Rendering, Volume Raycasting with Window/Level and Bricking, Window/Level Volume Rendering

## Overview
Window/Level Volume Raycasting with Bricking is a direct volume rendering technique that casts rays through a brick-structured dataset, applies a window/level transfer function to map voxel densities to color and opacity, and accumulates results using front-to-back blending [G]. It supports dual-resolution quality modes (LQ/HQ) that adjust sampling density and thresholding parameters [S1, unofficial]. Unlike [Wavelet-based Volume Rendering](1052-wavelet-based-volume-rendering.md) which relies on frequency-domain decomposition, this method operates directly on spatially partitioned voxel grids, and unlike [Octree-based Void Culling](3828-octree-based-void-culling.md) which uses hierarchical empty-space skipping, it primarily uses fixed-size bricks with configurable marching step multipliers for acceleration [S1, unofficial].

## How it works
The method renders a volume by casting rays through a brick-structured dataset, applying a window/level transfer function to map voxel densities to color and opacity, and accumulating results using front-to-back blending [G]. It supports two quality modes (Low Quality/LQ and High Quality/HQ) that adjust sampling density, gradient calculation, and thresholding parameters [S1, unofficial].

### Inputs and Outputs
**Inputs:**
*   **Volume Data:** A 3D grid of voxel values, partitioned into bricks [S1, unofficial]. Dimensions are `volumeWidth`, `volumeHeight`, `volumeDepth` [S1, unofficial].
*   **Brick Layout:** Defined by `chunkSize` (brick dimension), and `numChunksX`, `numChunksY`, `numChunksZ` (number of bricks per dimension) [S1, unofficial].
*   **Voxel Spacing:** A buffer `voxelSpacingBuffer` containing spacing values for x, y, z dimensions [S1, unofficial].
*   **Camera/View:** Ray origin and direction, derived from the view matrix and screen coordinates [G].
*   **Clipping Bounds:** Optional cutting cube defined by `xmin, xmax, ymin, ymax, zmin, zmax` [S1, unofficial]. Defaults to $[-1.0, 1.0]$ if `gCuttingCube` is null [S1, unofficial].

**Outputs:**
*   **Rendered Image:** A 2D color buffer (typically RGBA) generated via the render pipeline [G].

### Data Structures
1.  **Brick Buffer:** Stores voxel data. Each brick is a 3D array of size `chunkSize` $\times$ `chunkSize` $\times$ `chunkSize` [G]. The total number of bricks is `numChunksX` $\times$ `numChunksY` $\times$ `numChunksZ` [S1, unofficial].
2.  **Parameter Buffers:**
    *   `gLevel` (float): Window center.
    *   `gWindow` (float): Window width.
    *   `gAmbient` (float): Ambient lighting intensity.
    *   `densityForMarchSpaceSkipping` (float): Threshold for skipping steps. Mode-dependent: `gDensityForMarchSpaceSkippingLQ` or `gDensityForMarchSpaceSkippingHQ` [S1, unofficial].
    *   `skipMultiplier` (float): Multiplier for step skipping. Mode-dependent: `gSkipMultiplierLQ` or `gSkipMultiplierHQ` [S1, unofficial].
    *   `subtleSurfaceThreshold` (float): Threshold for subtle surface detection. Mode-dependent: `gSubtleSurfaceThresholdLQ` or `gSubtleSurfaceThresholdHQ` [S1, unofficial].
    *   `surfaceThreshold` (float): Threshold for surface rendering. Mode-dependent: `gSurfaceThresholdLQ` or `gSurfaceThresholdHQ` [S1, unofficial].
    *   `maxSteps` (int): Maximum ray marching steps. Mode-dependent: `gMaxStepsLQ` or `gMaxStepsHQ` [S1, unofficial].
    *   `minGradientMagnitude` (float): Minimum gradient magnitude for calculation. Mode-dependent: `gMinGradientMagnitudeLQ` or `gMinGradientMagnitudeHQ` [S1, unofficial].
    *   `accumulatedThreshold` (float): Threshold for accumulated opacity to terminate. Mode-dependent: `gAccumulatedThresholdLQ` or `gAccumulatedThresholdHQ` [S1, unofficial].
    *   `transmittanceThreshold` (float): Threshold for transmittance to terminate. Mode-dependent: `gTransmittanceThresholdLQ` or `gTransmittanceThresholdHQ` [S1, unofficial].
    *   `toggleGradient` (bool): Enables gradient calculation. Uses `gUseGradientLQ` if not HQ, else `gUseGradientHQ` [S1, unofficial].

### Algorithm Steps

1.  **Initialization:**
    *   Retrieve the mesh buffer for a cube primitive from the mesh manager using key "cube" [S1, unofficial].
    *   Initialize ray parameters based on camera position and viewport [G].
    *   Initialize accumulated color $C_{acc} = (0, 0, 0, 0)$ and transmittance $T = 1.0$ [G].
    *   Determine current quality mode (LQ or HQ) to select appropriate thresholds [S1, unofficial].

2.  **Ray Marching Loop:**
    *   For each pixel, cast a ray through the volume [G].
    *   Iterate through bricks along the ray [G]. For each brick:
        *   Calculate intersection of the ray with the brick boundaries [G].
        *   If the ray does not intersect the brick, skip to the next brick [G].
        *   If the ray intersects, determine the entry and exit points within the brick [G].
        *   March along the ray segment within the brick [G]. The step size $d$ is derived from `voxelSpacingBuffer` [S1, unofficial].
        *   **Step Skipping Logic:** If the current voxel density is below `densityForMarchSpaceSkipping`, multiply the step size by `skipMultiplier` to skip empty space [S1, unofficial].
        *   **Termination Checks:**
            *   If accumulated opacity $1 - T > accumulatedThreshold$, break loop [G].
            *   If transmittance $T < transmittanceThreshold$, break loop [G].
            *   If number of steps exceeds `maxSteps`, break loop [G].
        *   **Sampling and Shading:**
            *   Sample voxel value $v$ at current position using trilinear interpolation [G].
            *   Apply Window/Level transfer function:
                $$ \text{opacity} = \text{map}(v, \text{gLevel}, \text{gWindow}) $$
                $$ \text{color} = \text{map\_color}(v, \text{gLevel}, \text{gWindow}) $$
                *(Note: Exact mapping functions are implementation-specific, but standard window/level maps values within $[gLevel - gWindow/2, gLevel + gWindow/2]$ to $[0, 1]$)* [G].
            *   If `toggleGradient` is true:
                *   Compute gradient $\nabla v$ using finite differences or precomputed gradient textures [G].
                *   If $|\nabla v| < minGradientMagnitude$, set gradient to zero [G].
                *   Apply Phong shading model using the gradient as the surface normal, `gAmbient` lighting, and view/light directions [G].
                *   Adjust color based on shading [G].
            *   **Surface Detection:**
                *   If density exceeds `surfaceThreshold` or `subtleSurfaceThreshold`, enhance opacity or color to highlight surfaces [G].
        *   **Front-to-Back Blending:**
            *   Update accumulated color and transmittance:
                $$ C_{acc} = C_{acc} + T \cdot \text{color} \cdot \text{opacity} $$
                $$ T = T \cdot (1 - \text{opacity}) $$

3.  **Rendering:**
    *   Call the volume render pipeline with the offscreen render pass, vertex buffer, index buffer, and index count [S1, unofficial].
    *   The pipeline rasterizes the ray-cast results to produce the final image [G].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_volume(volume_data, brick_layout, camera, params):
    # [S1, unofficial] Retrieve mesh buffer for cube primitive
    cube_mesh = get_mesh_buffer("cube")
    
    # Determine quality mode parameters
    is_hq = params.quality_mode == "HQ"
    density_skip = params.gDensityForMarchSpaceSkippingHQ if is_hq else params.gDensityForMarchSpaceSkippingLQ
    skip_mult = params.gSkipMultiplierHQ if is_hq else params.gSkipMultiplierLQ
    subtle_thresh = params.gSubtleSurfaceThresholdHQ if is_hq else params.gSubtleSurfaceThresholdLQ
    surface_thresh = params.gSurfaceThresholdHQ if is_hq else params.gSurfaceThresholdLQ
    max_steps = params.gMaxStepsHQ if is_hq else params.gMaxStepsLQ
    min_grad = params.gMinGradientMagnitudeHQ if is_hq else params.gMinGradientMagnitudeLQ
    acc_thresh = params.gAccumulatedThresholdHQ if is_hq else params.gAccumulatedThresholdLQ
    trans_thresh = params.gTransmittanceThresholdHQ if is_hq else params.gTransmittanceThresholdLQ
    use_grad = params.gUseGradientHQ if is_hq else params.gUseGradientLQ

    ambient = params.gAmbient
    window_center = params.gLevel
    window_width = params.gWindow
    voxel_spacing = params.voxelSpacingBuffer
    
    # Compute volume bounding box from dimensions and spacing [G]
    vol_xmin, vol_ymin, vol_zmin = 0.0, 0.0, 0.0
    vol_xmax = params.volumeWidth * voxel_spacing[0]
    vol_ymax = params.volumeHeight * voxel_spacing[1]
    vol_zmax = params.volumeDepth * voxel_spacing[2]

    # Initialize clipping bounds
    if params.gCuttingCube is not None:
        xmin, xmax, ymin, ymax, zmin, zmax = params.gCuttingCube
    else:
        xmin, xmax, ymin, ymax, zmin, zmax = vol_xmin, vol_xmax, vol_ymin, vol_ymax, vol_zmin, vol_zmax

    # For each pixel in the output image
    for y in range(params.image_height):
        for x in range(params.image_width):
            ray_origin, ray_direction = camera.get_ray(x, y)
            ray_direction = normalize(ray_direction) # [G] Normalize ray direction
            
            acc_color = [0.0, 0.0, 0.0, 0.0]
            transmittance = 1.0
            step_count = 0
            current_pos = ray_origin
            
            # Intersect ray with volume bounding box first [G]
            t_min, t_max = ray_box_intersection(ray_origin, ray_direction, vol_xmin, vol_xmax, vol_ymin, vol_ymax, vol_zmin, vol_zmax)
            if t_max < 0:
                set_pixel_color(x, y, acc_color)
                continue
            current_pos = ray_origin + ray_direction * t_min

            while step_count < max_steps and transmittance > trans_thresh and (1.0 - transmittance) < acc_thresh:
                # Check clipping bounds
                if not (xmin <= current_pos[0] <= xmax and ymin <= current_pos[1] <= ymax and zmin <= current_pos[2] <= zmax):
                    next_pos = ray_box_intersection(current_pos, ray_direction, xmin, xmax, ymin, ymax, zmin, zmax)
                    if next_pos is None:
                        break
                    current_pos = next_pos
                    continue

                # Sources do not specify brick traversal and sampling implementation [G]
                brick_id = get_brick_id(current_pos, brick_layout)
                local_coords = get_local_coords(current_pos, brick_layout, brick_id)
                voxel_val = sample_voxel(volume_data, brick_id, local_coords)
                
                # Step skipping logic
                step_size = voxel_spacing[0]
                if voxel_val < density_skip:
                    step_size *= skip_mult
                
                next_pos = current_pos + ray_direction * step_size
                step_count += 1
                
                # Midpoint sampling
                sample_pos = current_pos + ray_direction * (step_size / 2.0)
                sample_brick_id = get_brick_id(sample_pos, brick_layout)
                sample_local = get_local_coords(sample_pos, brick_layout, sample_brick_id)
                sample_val = sample_voxel(volume_data, sample_brick_id, sample_local)
                
                # Apply Window/Level Transfer Function
                # Standard mapping: val = (v - (gLevel - gWindow/2)) / gWindow [G]
                opacity, color = apply_window_level(sample_val, window_center, window_width)
                
                # Gradient and Shading
                if use_grad:
                    grad = compute_gradient(volume_data, sample_brick_id, sample_local)
                    if magnitude(grad) > min_grad:
                        normal = normalize(grad)
                        light_dir = get_light_direction()
                        view_dir = normalize(-ray_direction)
                        diffuse = max(0.0, dot(normal, light_dir))
                        specular = pow(max(0.0, dot(reflect(-light_dir, normal), view_dir)), 32.0)
                        shading = ambient + diffuse + specular
                        color = color * shading
                
                # Surface enhancement
                if sample_val > surface_thresh or sample_val > subtle_thresh:
                    opacity = max(opacity, 0.5)
                
                # Front-to-back blending
                acc_color = acc_color + transmittance * color * opacity
                transmittance = transmittance * (1.0 - opacity)
                
                current_pos = next_pos

            set_pixel_color(x, y, acc_color)

    # [S1, unofficial] Call render pipeline
    gVolumeRenderPipeline.render(offscreen_render_pass, cube_mesh.vertex_buffer, cube_mesh.index_buffer, cube_mesh.index_count)

# Helper definitions for self-contained implementation
def get_mesh_buffer(key):
    return {"vertex_buffer": [], "index_buffer": [], "index_count": 0} # [G] Placeholder for mesh retrieval

def get_brick_id(pos, layout):
    return (int(pos[0] / layout.chunkSize), int(pos[1] / layout.chunkSize), int(pos[2] / layout.chunkSize)) # [G]

def get_local_coords(pos, layout, brick_id):
    return (pos[0] - brick_id[0] * layout.chunkSize, pos[1] - brick_id[1] * layout.chunkSize, pos[2] - brick_id[2] * layout.chunkSize) # [G]

def sample_voxel(data, brick_id, local_coords):
    return data[brick_id][local_coords] # [G] Trilinear interpolation assumed

def apply_window_level(val, center, width):
    normalized = (val - (center - width / 2.0)) / width # [G]
    opacity = max(0.0, min(1.0, normalized))
    color = [opacity, opacity, opacity, 1.0] # [G] Grayscale mapping
    return opacity, color

def ray_box_intersection(origin, direction, xmin, xmax, ymin, ymax, zmin, zmax):
    tmin = (xmin - origin[0]) / direction[0] if direction[0] != 0 else float('-inf')
    tmax = (xmax - origin[0]) / direction[0] if direction[0] != 0 else float('inf')
    if tmin > tmax: tmin, tmax = tmax, tmin
    tymin = (ymin - origin[1]) / direction[1] if direction[1] != 0 else float('-inf')
    tymax = (ymax - origin[1]) / direction[1] if direction[1] != 0 else float('inf')
    if tymin > tymax: tymin, tymax = tymax, tymin
    if (tmin > tymax) or (tymin > tmax): return None, None
    if tymin > tmin: tmin = tymin
    if tymax < tmax: tmax = tymax
    tzmin = (zmin - origin[2]) / direction[2] if direction[2] != 0 else float('-inf')
    tzmax = (zmax - origin[2]) / direction[2] if direction[2] != 0 else float('inf')
    if tzmin > tzmax: tzmin, tzmax = tzmax, tzmin
    if (tmin > tzmax) or (tzmin > tmax): return None, None
    if tzmin > tmin: tmin = tzmin
    if tzmax < tmax: tmax = tzmax
    return tmin, tmax

def compute_gradient(data, brick_id, local_coords):
    return [0.0, 0.0, 0.0] # [G] Finite differences assumed

def magnitude(v):
    return (v[0]**2 + v[1]**2 + v[2]**2)**0.5

def get_light_direction():
    return [0.0, 0.0, 1.0] # [G] Default light direction

def set_pixel_color(x, y, color):
    pass # [G] Output buffer write
```

### Edge Cases and Pitfalls
*   **Precision:** Floating-point precision errors in ray marching can cause gaps or overlaps in large volumes. Using double precision for ray position calculation may be necessary for very large datasets [G].
*   **Boundary Conditions:** When a ray exits the volume or clipping bounds, proper termination is required to avoid accessing invalid memory [G]. The default clipping bounds of $[-1.0, 1.0]$ must be handled if `gCuttingCube` is null [S1, unofficial].
*   **Unmapped Blocks:** If a brick is not loaded into memory, the renderer must handle this gracefully [S2]. Strategies include skipping the block or dynamically increasing the resolution level to find a coarser, available representation [S2].
*   **Empty Blocks:** Iteratively checking coarser levels for empty blocks can improve performance, but an unnecessary increase in resolution level adds overhead [S2]. The overhead is limited to at most one unnecessary increase [S2].

## Subtopics

### Octree-based Void Culling [3828-octree-based-void-culling.md]
Octree-based void culling is a spatial acceleration technique used in direct volume ray casting to reduce rasterization load by skipping empty regions within volume bricks [S1, unofficial]. It builds on [Window/Level Volume Raycasting with Bricking](2775-window-level-volume-raycasting-with-bricking.md) by introducing a per-brick octree structure that describes only the geometry of visible data, allowing the renderer to bypass void areas before invoking the GPU [S1, unofficial]. Unlike sibling methods that may rely on global spatial structures or GPU-side culling, this approach generates and traverses the octree on the CPU to minimize GPU workload, while the GPU handles the actual interpolation, transfer function application, and blending [S1, unofficial]. Choose it when CPU-side culling significantly reduces GPU draw calls and the dataset contains large empty regions [S1, unofficial].

### Refined Data Addressing for Bricked Volumes [5695-refined-data-addressing-for-bricked-volumes.md]
This method addresses the performance penalty incurred by computing two separate offsets (brick offset and element offset) when accessing data in a bricked volume layout [S1, unofficial]. It specifically targets the avoidance of pipeline flushes caused by conditional branches in `if-else` statements, which are costly on CPUs with long instruction pipelines [S1, unofficial]. Choose it when CPU-based brick traversal causes branch misprediction stalls [S1, unofficial].

### Raycasting with Bricking and Phong Shading [6813-raycasting-with-bricking-and-phong-shading.md]
A CPU-based raycasting algorithm for volume rendering that uses a brick-based data layout for acceleration, computes gradients for Phong shading, and accumulates color and opacity using front-to-back blending [S1, unofficial]. It differs from its parent [Window/Level Volume Raycasting with Bricking](2775-window-level-volume-raycasting-with-bricking.md) by explicitly integrating Phong shading and gradient calculation into the ray loop, and from its sibling [Octree-based Void Culling](3828-octree-based-void-culling.md) by relying on fixed-size bricks and distance volume tables rather than hierarchical void culling for acceleration [S1, unofficial]. Choose it when surface shading quality is prioritized over GPU acceleration [S1, unofficial].

### Dynamic Resolution Hierarchy Traversal
Dynamic adaptation of the resolution level $l$ in cases such as handling unmapped blocks or exploiting empty blocks, while targeting the desired level of detail [S2].
*   **Handling unmapped blocks:** Strategy 1 - Skip the block as though it were empty until data is constructed and mapped. Strategy 2 - Increase resolution level $l$ dynamically, testing successively lower resolutions. Max steps limited to $k$ (e.g., $k=4$) [S2].
*   **Spatial Coherence:** The reduced level $l + i$ (with $i \le k$) is re-used for all subsequent samples that map to the same page table entry, exploiting spatial coherence [S2].
*   **Exploiting empty blocks:** If the page table entry for $(l, p)$ is empty, iteratively access coarser levels $(l + i, p)$ starting with $i = 1$. If $(l + i)$ is also empty, increase $i$. The skip amount is determined by $l + i - 1$ [S2].
*   **Dynamic data streaming:** When new data arrives or alignment matrices change, the visualization stage unmaps corresponding blocks. They are then requested again to ensure correct data [S2].
*   **Pitfall:** The performance overhead of empty block skipping is at most one unnecessary increase of $l$, because all other increases improve performance by skipping larger empty areas [S2].

## Operating characteristics
*   **Time Complexity:** $O(N \cdot S)$, where $N$ is the number of pixels and $S$ is the average number of steps per ray [G]. Step skipping reduces $S$ significantly in sparse volumes [G].
*   **Memory Complexity:** $O(V)$, where $V$ is the total volume of data [G]. Bricking allows for streaming and caching of bricks, reducing peak memory usage compared to loading the entire volume [G].
*   **Measured Performance:** Reading back 300 KB of state for a screen resolution of $1024 \times 1024$ and a block cache size of 1 GB takes less than 1 ms on the test system [S2].
*   **Strengths:** Efficient handling of large datasets via bricking; adaptive quality modes (LQ/HQ) allow for real-time interaction; window/level transfer function is intuitive for medical imaging [S1, unofficial].
*   **Limitations:** Fixed-size bricks may not be optimal for all data distributions; gradient calculation can be expensive; performance depends heavily on the efficiency of the brick traversal and caching [S1, unofficial][S2].
*   **When to use:** Suitable for interactive visualization of large volumetric datasets, especially in medical imaging where window/level adjustment is critical [S1, unofficial].
*   **When not to use:** Not ideal for highly heterogeneous data where fixed brick sizes lead to poor cache locality or excessive memory overhead [G].

## Background
The method originates from implementations of interactive volume rendering systems that combine bricking with window/level transfer functions [S1, unofficial]. The dynamic resolution hierarchy traversal aspect is described in the context of petascale microscopy data streams, where visualization-driven construction of 3D volume blocks is crucial for handling streaming data [S2]. The integration of Phong shading with bricking is a common extension for enhancing visual quality in CPU-based raycasting [S1, unofficial].

## Sources
[S1] dongeronimo/webgpu_volume_renderer_demo, https://github.com/dongeronimo/webgpu_volume_renderer_demo, fetched 2026-10-29 (unofficial)
[S2] PDF Interactive Volume Exploration of Petascale Microscopy Data Streams ..., https://vccvisualization.org/publications/2012_hadwiger_petascale.pdf, fetched 2026-10-28
