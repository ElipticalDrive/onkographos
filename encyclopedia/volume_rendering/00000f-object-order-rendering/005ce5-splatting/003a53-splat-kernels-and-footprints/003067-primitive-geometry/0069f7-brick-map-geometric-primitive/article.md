# Brick Map Geometric Primitive

Also called: BKM geometric primitive, brickmap geometry

## Overview
The Brick Map Geometric Primitive is a 3D data structure that functions as a first-class geometric primitive, allowing brick maps to be rendered via the Reyes algorithm, ray traced, motion blurred, shaded, and displacement mapped [S1]. It solves the problem of efficiently rendering large-scale surface and volume data by storing information in hierarchical, compressed bricks and rendering each voxel as a disk [S1]. It is distinguished from sibling splatting methods by its specific hierarchical storage format (brick maps) and its dual capability to handle both opaque surface data (with baked position/normal) and semitransparent volume data via alpha compositing [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A brick map file (`.bkm`) containing hierarchical voxel data. Data attributes may include Color ($C_s$), Opacity ($O_s$), Position ($P$), and Normal ($N$) [S1].
*   **Output:** A 2D image buffer with accumulated color and opacity [S1].

**Data Structures:**
The brick map is a hierarchical structure where data is stored in "bricks" (sub-volumes) at multiple levels of detail [S1].
*   **Levels:** The hierarchy allows selection of the appropriate resolution based on screen size or ray differential [S1].
*   **Voxel Attributes:** Each voxel in the brick map stores attributes. If $P$ and $N$ are present, they define the surface geometry; otherwise, the voxel is treated as a point source [S1]. If $C_s$ and $O_s$ are present, they define the appearance; otherwise, global Color and Opacity attributes are used [S1].
*   **Layout:** The exact binary layout of the `.bkm` file is not specified in the sources [S1].

**Numbered Steps:**
1.  **Selection:** The renderer selects the appropriate level of detail (LOD) in the brick map based on the screen size of the primitive (for rasterization) or the ray differential size (for ray tracing) [S1].
2.  **Loading:** Bricks are read on demand at the selected size and cached in a brick cache [S1].
3.  **Primitive Generation:** Each voxel in the selected brick is treated as a geometric primitive [S1].
    *   **Surface Mode:** If $P$ and $N$ data are baked into the brick map, the primitive is rendered using these values for accurate silhouette representation [S1].
    *   **Fallback Mode:** If $P$ and $N$ data are absent, the primitive is a disk centered at the voxel center and facing the camera [S1].
4.  **Footprint Definition:** Each brick voxel is rendered as a disk [S1]. The radius of the disk is determined by the voxel size and the shading rate [S1].
5.  **Attribute Retrieval:**
    *   If $C_s$ exists in the brick map, it is used; otherwise, the global Color attribute is used [S1].
    *   If $O_s$ exists in the brick map, it is used; otherwise, the global Opacity attribute is used [S1] [G].
6.  **Compositing:**
    *   **Surface:** Standard alpha blending is applied [G].
    *   **Volume:** For volume brick maps, all semitransparent brick voxels are alpha-composited during rendering [S1].
7.  **Ray Tracing (Alternative Path):** If ray traced, the level is selected based on ray differential size. When a ray hits a semitransparent brick voxel, it continues to the next voxel, composing colors and opacities along the ray (ray marching) [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_brick_map(brick_map_file, shading_rate, is_ray_traced=False):
    # 1. Select LOD based on screen size or ray differential
    if is_ray_traced:
        lod = select_lod_by_ray_differential(brick_map_file)
    else:
        lod = select_lod_by_screen_size(brick_map_file, shading_rate)
    
    # 2. Load bricks into cache
    bricks = load_bricks(brick_map_file, lod)
    
    for brick in bricks:
        for voxel in brick.voxels:
            # 3. Determine primitive geometry
            if voxel.has_position_and_normal():
                p = voxel.position
                n = voxel.normal
                # Use baked P and N for accurate silhouette
                primitive = create_disk_from_normal(p, n, voxel.radius)
            else:
                # Fallback: center at voxel center, face camera
                p = voxel.center
                n = camera_direction
                primitive = create_disk_from_normal(p, n, voxel.radius)
            
            # 4. Retrieve attributes
            if voxel.has_color():
                c = voxel.color
            else:
                c = global_color_attribute
            
            if voxel.has_opacity():
                alpha = voxel.opacity
            else:
                alpha = global_opacity_attribute
            
            # 5. Render primitive
            if is_ray_traced and alpha < 1.0:
                # Ray marching through volume
                ray_march_through_voxel(primitive, c, alpha)
            else:
                # Splatting/Rasterization
                splat_disk(primitive, c, alpha)
```

**Parameters:**
*   **ShadingRate:** Controls the granularity of brick rendering. Higher values reveal the disk nature of voxels. Lower values help with thin geometry representation at the cost of file size [S1]. Typical values mentioned: 100 and 100000 [S1].

**Edge Cases and Pitfalls:**
*   **Silhouette Bloat:** Without baked $P$ and $N$ data, silhouettes are bloated because disks are centered at voxel centers and face the camera [S1].
*   **Thin Geometry:** For long thin geometry (e.g., cylinders), points along the length are far apart. To cover gaps, disk radii must be large, causing significant silhouette bloat [S1]. Workaround: reduce ShadingRate when baking and rendering to create smaller brick voxels, increasing file size [S1].
*   **Motion Blur:** Deformation motion blur is not supported in PRMan 13.0.4 [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Depends on the brick map file size and cache. Reducing ShadingRate to improve thin geometry representation increases file size and memory usage [S1].
*   **Performance:** Rendering speed is influenced by the shading rate and the number of bricks loaded. Caching bricks on demand helps manage memory [S1].
*   **Strengths:** Supports Reyes rendering, ray tracing, motion blur (static), shading, and displacement mapping. Efficiently handles large datasets via hierarchical brick structure [S1].
*   **Limitations:** Silhouette quality degrades without baked normals. Thin geometry requires high-resolution (small voxel) brick maps, increasing storage. Deformation motion blur is unsupported in older versions [S1].
*   **When to use:** When rendering large surface or volume datasets that benefit from hierarchical LOD and Reyes-style rendering or ray tracing.
*   **When not to use:** When high-fidelity silhouettes for thin geometry are required without accepting large file sizes, or when deformation motion blur is needed (in PRMan 13.0.4) [S1].

## Background
The Brick Map Geometric Primitive was introduced in PRMan 12.0 as a 3D data structure for textures on surfaces and in volumes [S1]. It was extended in PRMan 13.0 to function as a geometric primitive on equal footing with quadrics, polygon meshes, NURBS patches, and subdivision surfaces [S1]. This extension allowed brick maps to be rendered using the Reyes algorithm, ray traced, motion blurred, shaded, and displacement mapped [S1].

## Sources
[S1] The Brick Map Geometric Primitive, https://smartcg.com/tech/cg/refs/man/RMS_1.0/rman/prman_technical_rendering/AppNotes/brickmapgprim.html, fetched 2026-10-28
