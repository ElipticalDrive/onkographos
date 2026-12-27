# Voxel selection via pick ray intersection

Also called: Basic picker, Pick ray intersection for voxel selection, Voxel Picking with Bresenham's Algorithm, Voxel Selecting

## Overview
Voxel selection via pick ray intersection is a method to extract spatial information from a simulation or volume by determining which voxel corresponds to a user's 2D screen input (mouse click or drag) [S1, S3, unofficial]. It solves the problem of translating 2D screen coordinates into 3D voxel indices for direct manipulation, such as segmentation seeding or painting [S2, S3, unofficial]. Unlike [Ray-Box Intersection for Interaction](2638-ray-box-interaction-for-interaction.md) which focuses on bounding box entry/exit for editing, this method computes the exact voxel index using either discrete traversal or analytic ray-solid intersection [S1, S2, unofficial]. It differs from [FBO-based Picking / Color Buffer Hit Testing](6454-fbo-based-picking-color-buffer-hit-testing.md) by computing the voxel index mathematically rather than via framebuffer readback [S1, S2, unofficial].

## How it works
**Inputs:**
- Screen coordinates $(x_s, y_s)$ of the user input [S2, S3, unofficial].
- Camera projection matrix $P$ and view matrix $V$ (or their inverse) [G].
- Volume bounding box defined by min/max extents in world space $\mathbf{b}_{min}, \mathbf{b}_{max}$ [S2, unofficial].
- Voxel grid dimensions $(N_x, N_y, N_z)$ and voxel size $\Delta$ [G].

**Outputs:**
- Voxel coordinates $(i, j, k)$ in the volume grid [S2, unofficial].

**Data Structures:**
- **Pick Ray:** Defined by origin $\mathbf{o}$ and direction $\mathbf{d}$ [G].
- **Volume Bounds:** Axis-aligned bounding box (AABB) [S2, unofficial].
- **Voxel Grid:** Implicit or explicit 3D array indexed by $(i, j, k)$ [G].

**Steps:**

1.  **Construct Pick Ray:**
    Convert screen coordinates $(x_s, y_s)$ to normalized device coordinates and then to world space to obtain the ray origin $\mathbf{o}$ and direction $\mathbf{d}$ using the inverse camera matrices [G]. For orthographic projection, $\mathbf{o}$ lies on the near plane and $\mathbf{d}$ is the constant view direction [S1, unofficial]. For perspective projection, $\mathbf{o}$ is the camera position and $\mathbf{d}$ points from the camera to the world position of $(x_s, y_s)$ [G].

2.  **Intersect with Volume Bounds:**
    Perform ray-AABB intersection to find the entry distance $t_{min}$ and exit distance $t_{max}$ along $\mathbf{d}$ [S2, unofficial]. If the ray does not intersect the bounding box, return null.

3.  **Traverse Voxel Grid:**
    There are two primary implementations found in sources:

    **Method A: Modified Bresenham's Algorithm (Orthographic)**
    Used when the projection is orthographic [S1, unofficial].
    - Initialize current voxel index $(i, j, k)$ based on the ray origin's position within the volume bounds.
    - Determine step directions $(\Delta i, \Delta j, \Delta k)$ based on the signs of the ray direction components.
    - Use integer arithmetic to step through adjacent voxels along the ray path until the exit bound is reached or a specific condition is met [S1, unofficial].
    - *Note:* This method is strictly limited to orthographic projections [S1, unofficial].

    **Method B: Analytic Ray-Solid Intersection (General)**
    Used for general cases, including perspective [S2, unofficial].
    - Calculate the intersection point $\mathbf{p}$ on the volume boundary closest to the camera using $t_{entry} = \max(0, t_{min})$ [G].
    - Convert $\mathbf{p}$ to voxel coordinates:
      $$ i = \left\lfloor \frac{p_x - b_{min,x}}{\Delta_x} \right\rfloor, \quad j = \left\lfloor \frac{p_y - b_{min,y}}{\Delta_y} \right\rfloor, \quad k = \left\lfloor \frac{p_z - b_{min,z}}{\Delta_z} \right\rfloor $$
    - This provides the "seed" voxel for segmentation or selection [S2, unofficial].

4.  **Handle Edge Cases:**
    - If the ray originates inside the volume, $t_{entry} = 0$ and traversal starts from the containing voxel [G].
    - Clamp voxel indices to $[0, N_x-1] \times [0, N_y-1] \times [0, N_z-1]$ to handle boundary precision issues [G].

**Pseudocode (Method B - Analytic):**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def voxel_selection_via_pick_ray(screen_x, screen_y, camera, volume_bounds, voxel_size):
    # 1. Construct Pick Ray
    near_point = camera.unproject(screen_x, screen_y, z=0.0)
    far_point = camera.unproject(screen_x, screen_y, z=1.0)
    ray_origin = near_point
    ray_direction = far_point - near_point
    ray_direction = ray_direction / ray_direction.length()
    
    # 2. Intersect with Volume Bounds (AABB)
    min_vec = volume_bounds.min
    max_vec = volume_bounds.max
    
    t_min = float('-inf')
    t_max = float('inf')
    
    for axis in range(3):
        if abs(ray_direction[axis]) < 1e-8:
            if ray_origin[axis] < min_vec[axis] or ray_origin[axis] > max_vec[axis]:
                return None
        else:
            t1 = (min_vec[axis] - ray_origin[axis]) / ray_direction[axis]
            t2 = (max_vec[axis] - ray_origin[axis]) / ray_direction[axis]
            if t1 > t2:
                t1, t2 = t2, t1
            t_min = max(t_min, t1)
            t_max = min(t_max, t2)
            if t_min > t_max:
                return None
                
    if t_max < 0:
        return None
        
    t_entry = max(0.0, t_min)
    intersection_point = ray_origin + ray_direction * t_entry
    
    # 3. Convert to Voxel Coordinates
    voxel_x = int((intersection_point.x - min_vec.x) / voxel_size.x)
    voxel_y = int((intersection_point.y - min_vec.y) / voxel_size.y)
    voxel_z = int((intersection_point.z - min_vec.z) / voxel_size.z)
    
    # 4. Clamp to valid range
    voxel_x = max(0, min(voxel_x, volume_bounds.num_voxels.x - 1))
    voxel_y = max(0, min(voxel_y, volume_bounds.num_voxels.y - 1))
    voxel_z = max(0, min(voxel_z, volume_bounds.num_voxels.z - 1))
    
    return (voxel_x, voxel_y, voxel_z)
```

## Subtopics

### [Reverse Index Map for Voxel Location](1097-reverse-index-map-for-voxel-location.md)
A technique to determine the voxel location in volume coordinates ($V$) from the fragment location in the framebuffer plus current slice z-offset, using a reverse index map (P->V).

### [BrushController](2362-brushcontroller.md)
A CPU-side controller for voxel painting and erasing that uses Digital Differential Analysis (DDA) raycasting to determine brush position and normal on the voxel grid, with a fallback to ray-AABB intersection if voxel data is unavailable. It solves the problem of translating 2D user input into precise 3D spatial edits within a discrete volumetric representation. Unlike static voxelization, it supports dynamic editing where the system computes the adjacent empty voxel position for addition or the current voxel position for removal based on the raycast hit normal. It differs from [Volume Painting for Selection](6454-volume-painting-for-selection.md) by directly modifying the underlying voxel data structure rather than generating a selection mask for later processing.

### [Ray-Box Intersection for Interaction](2638-ray-box-intersection-for-interaction.md)
This method determines the 3D location within a simulation volume where a user intends to inject smoke and velocity based on 2D mouse input. It also determines if a camera ray intersects the voxel grid's bounding box to enable adding or removing voxels via mouse interaction. It solves the problem of translating 2D screen-space mouse input into 3D voxel coordinates for editing.

### [Voxel Picking via Face Normal Detection](15231-voxel-picking-via-face-normal-detection.md)
This method determines the voxel coordinates intersected by a pick ray by transforming the intersection point into the mesh's local space and identifying the hit face based on which axis has a zero fractional offset. It builds on [Voxel selection via pick ray intersection](893-voxel-selection-via-pick-ray-intersection.md) to resolve the exact voxel index from a continuous raycast hit. Unlike [Reverse Index Map for Voxel Location](1097-reverse-index-map-for-voxel-location.md) which uses spatial hashing, or [BrushController](2362-brushcontroller.md) which manages brush volumes, this method relies on geometric face detection. It differs from [Ray-Box Intersection for Interaction](2638-ray-box-interaction-for-interaction.md) by explicitly using the fractional part of the local coordinates to determine surface orientation rather than just entering/exiting the volume.

### Metadata-Based Picking
A technique that searches for user-defined data values or user-defined properties of metadata along the ray [S4]. It suffers from the same problem as maximum data value picking in DVR settings, as it relies on data/metadata properties rather than visual visibility [S4].

### Scribble-based Selection with Ray-marching Reprojection
A method to select volumetric regions in a NeRF by projecting 2D user scribbles into 3D space using ray-marching, converting screen-space input into voxel seeds [S5].
- **Steps:**
  1. Ray-march from the camera through the scribbled pixels until accumulated transmittance drops below a threshold; terminate ray at this point [S5].
  2. Map the 3D termination point of each ray to the nearest voxel index in a binary occupancy grid covering the scene; mark these voxels as 'seeds' [S5].
- **Parameters:** Transmittance threshold for ray termination: $10^{-3}$ for standard selection; $0.8$ for floater removal [S5].
- **Layout:** Binary occupancy grid: 3D grid storing discretized values (0 or 1) indicating voxel selection status, structured similarly to Instant-NGP occupancy grids [S5].

### FBO-based Picking / Color Buffer Hit Testing
Performs object picking by rendering voxel groups to a framebuffer object (FBO) with unique colors, then reading pixel data to map screen coordinates to voxel groups [S6, unofficial].
- **Steps:**
  1. Initialize FBO with camera viewport projection: `voxelsFbo.init(camera.vp)` [S6, unofficial].
  2. Set FBO viewport to camera viewport and clear depth and color buffers before rendering: `glClearColor(0f, 0f, 0f, 1f)`, `glClear(GL_DEPTH_BUFFER_BIT or GL_COLOR_BUFFER_BIT)` [S6, unofficial].
  3. Read rendered pixels from FBO texture into a ByteBuffer: `voxelsFbo.texture.readPixels(voxelsFboBytes)` [S6, unofficial].
  4. Convert screen coordinates to FBO texture coordinates: `x = posX.toInt()`, `y = voxelsFbo.texture.height - posY.toInt()` (OpenGL uses bottom-left origin) [S6, unofficial].
  5. Validate coordinates are within texture bounds: `if (x < 0 || x >= width || y < 0 || y >= height) return null` [S6, unofficial].
  6. Calculate byte offset in buffer: `buf.safePosition((y * width + x) * channels)`, where `channels = 3` (RGB) [S6, unofficial].
  7. Decode RGB bytes to ColorRGBa and lookup corresponding SceneVoxelGroup in voxelGroups map [S6, unofficial].
- **Layout:** `voxelsFboBytes` stores pixel data in RGB format, bottom-left corner, row by row [S6, unofficial].
- **Pitfall:** OpenGL texture origin is bottom-left, but screen coordinates are top-left; must invert Y coordinate [S6, unofficial].

## Operating characteristics
- **Time Complexity:** $O(1)$ for analytic intersection (Method B) [S2, unofficial]. $O(N)$ for Bresenham traversal where $N$ is the number of voxels along the ray path within the volume [S1, unofficial].
- **Memory Complexity:** $O(1)$ auxiliary memory for analytic method. $O(1)$ for Bresenham if no history is stored.
- **Performance:** Analytic intersection is "quick and reliable" [S2, unofficial]. Bresenham's algorithm is advantageous for voxel grids due to integer arithmetic efficiency [S1, unofficial].
- **Strengths:** Direct mapping from screen to voxel; no need for complex acceleration structures for single-pick queries [S2, unofficial].
- **Limitations:** The Bresenham implementation described is limited to orthographic projections [S1, unofficial]. Analytic methods require accurate camera matrices.
- **When to use:** When direct voxel manipulation (seeding, painting) is required and the volume is accessible in world space [S1, S2, unofficial].

## Background
The method originated in the context of volume visualization and segmentation applications, specifically the "SIV" (Segmentation of Isosurfaces in Volumes) system [S2, unofficial]. It was also implemented in homebrew voxel engines for real-time simulation interaction [S1, unofficial]. The technique is part of a broader set of "seed selecting interface techniques" used in isosurface segmentation to collect seed points via mouse clicks and drags [S3, unofficial].

## Sources
[S1] Homebrew Voxel Engine, http://weigert.vsos.ethz.ch/2019/10/27/homebrew-voxel-engine/, fetched 2026-10-26 (unofficial)
[S2] Volume Visualisation Via Variable-Detail Non-Photorealistic Illustration, https://uwspace.uwaterloo.ca/bitstream/10012/1104/1/jlmckinl2002.pdf, fetched 2026-10-26 (unofficial)
[S3] Efficient and Effective Volume Visualization with Enhanced Isosurface Rendering, https://doi.org/10.48550/arxiv.1202.5360, fetched 2026-10-26 (unofficial)
[S4] WYSIWYP: What You See Is What You Pick, https://doi.org/10.1109/tvcg.2012.292, fetched 2026-11-05
[S5] NeRFshop, https://doi.org/10.1145/3585499, fetched 2026-10-26
[S6] Hunternif/VoxelArchitecture, https://github.com/Hunternif/VoxelArchitecture, fetched 2026-10-27 (unofficial)
