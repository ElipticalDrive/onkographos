# Brick Map Geometric Primitive

Also called: BKM geometric primitive, brickmap geometry

## Overview
The Brick Map Geometric Primitive is a hierarchical 3D data structure for representing textures on surfaces and in volumes, extended in PRMan 13.0 to function as a first-class geometric primitive alongside polygon meshes, NURBS, and subdivision surfaces [S1]. It solves the problem of efficiently rendering large, complex datasets by storing data in multi-resolution bricks that are loaded on demand and cached during rendering [S1]. Unlike standard voxel splatting that treats voxels as simple cubes, this method explicitly renders each brick voxel as a disk to handle silhouettes and transparency, with specific fallback behavior when position and normal data are not baked [S1].

## How it works
**Inputs and Outputs:**
- **Input:** A Brick Map file (`.bkm`) containing hierarchical data bricks, where each voxel may store Color ($C_s$), Opacity ($O_s$), Position ($P$), and Normal ($N$) [S1].
- **Output:** A rendered image via the Reyes rasterization algorithm, or ray intersection results for ray tracing [S1].

**Data Structures:**
The brick map organizes data into hierarchical bricks (typically $8 \times 8 \times 8$ voxels) across multiple levels of detail [S1].
- **Level 0:** Coarsest resolution.
- **Higher Levels:** Finer resolutions up to the original point cloud or volume resolution [S1].
- **Voxel Data:** Each voxel stores attributes such as color, opacity, position, and normal [S1]. If $P$ and $N$ are not baked, the rendering system defaults to centering the primitive at the voxel center and facing it toward the camera [S1].

**Numbered Steps:**

1. **Selection of LOD:** Determine the appropriate level of detail based on the screen size of the primitive and the `ShadingRate` [S1]. For ray tracing, select the level based on the ray differential size [S1].
2. **Loading:** Read the required bricks on demand at the selected size and cache them in a brick cache [S1].
3. **Primitive Definition:** Each voxel in the brick map is treated as a geometric primitive [S1].
    - **Position:** If $P$ data is baked, use it. Otherwise, center the primitive at the voxel center [S1].
    - **Orientation:** If $N$ data is baked, orient the primitive using the normal. Otherwise, face the primitive toward the camera [S1].
    - **Attributes:** Use $C_s$ and $O_s$ from the brick map if present; otherwise, fall back to the global `Color` and `Opacity` attributes [S1].
4. **Rasterization (Reyes Algorithm):** Render each brick voxel as a disk [S1]. The disk radius is determined by the voxel size and the shading rate [S1]. If $P$ and $N$ are not baked, the disk is centered at the voxel center and faces the camera, which can cause silhouette bloat [S1].
5. **Compositing:** For surface brick maps, standard alpha blending is applied [S1]. For volume brick maps, all semitransparent brick voxels are alpha-composited during rendering [S1].
6. **Ray Tracing:** Select the LOD based on ray differential size [S1]. When a ray hits a semitransparent brick voxel, it continues to the next voxel, composing colors and opacities along the ray path via ray marching [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_brick_map(brick_map, shading_rate, camera):
    """Renders a Brick Map Geometric Primitive using rasterization."""
    lod = select_lod(brick_map, shading_rate)
    bricks = load_bricks(brick_map, lod)
    image = create_buffer()
    for brick in bricks:
        for voxel in brick.voxels:
            p = voxel.position if voxel.has_position() else voxel.center
            n = voxel.normal if voxel.has_normal() else vector_to_camera(camera.pos, p)
            c = voxel.color if voxel.has_color() else brick_map.global_color
            a = voxel.opacity if voxel.has_opacity() else brick_map.global_opacity
            rasterize_disk(image, p, n, voxel.radius, c, a)
    return image

def ray_trace_brick_map(brick_map, ray_origin, ray_dir, step_size):
    """Ray traces a Brick Map Geometric Primitive using ray marching."""
    lod = select_lod_ray(brick_map, ray_differential(ray_origin, ray_dir))
    bricks = load_bricks(brick_map, lod)
    t = 0.0
    acc_color = [0.0, 0.0, 0.0]
    acc_alpha = 0.0
    while t < ray_length:
        voxel = get_voxel_at(brick_map, ray_origin + ray_dir * t)
        if voxel is not None and voxel.has_opacity():
            a = voxel.opacity
            c = voxel.color
            alpha_splat = a
            acc_color = [acc_color[i] * (1 - alpha_splat) + c[i] * alpha_splat for i in range(3)]
            acc_alpha = acc_alpha * (1 - alpha_splat) + alpha_splat
            if acc_alpha >= 1.0:
                break
        t += step_size
    return acc_color, acc_alpha

def select_lod(brick_map, shading_rate):
    """Selects LOD based on screen size and shading rate."""
    # [G] Standard LOD selection: compare projected brick size to shading rate threshold
    return max(0, min(len(brick_map.levels) - 1, int(shading_rate / brick_map.bounding_box_screen_size)))

def load_bricks(brick_map, lod):
    """Loads bricks on demand and caches them."""
    # [G] Standard cache lookup: return bricks at specified LOD, evicting oldest if cache full
    return brick_map.levels[lod].bricks

def vector_to_camera(camera_pos, point):
    """Computes direction from point to camera."""
    return normalize(camera_pos - point)

def rasterize_disk(image, p, n, radius, color, alpha):
    """Rasters a disk primitive onto the image buffer."""
    # [G] Standard disk rasterization: compute AABB, iterate pixels, evaluate footprint, blend
    bbox = compute_disk_aabb(p, n, radius)
    for pixel in image.pixels_in_bbox(bbox):
        weight = evaluate_disk_footprint(pixel, p, n, radius)
        a_splat = alpha * weight
        c_splat = color * weight
        image.composite(pixel, c_splat, a_splat)

def ray_differential(origin, direction):
    """Computes ray differential size for LOD selection."""
    # [G] Standard ray differential: estimate pixel footprint size at current depth
    return estimate_pixel_footprint_size(origin, direction)

def get_voxel_at(brick_map, point):
    """Retrieves voxel data at a 3D point."""
    # [G] Standard grid lookup: map point to voxel coordinates, return data or None
    coords = point_to_voxel_coords(brick_map, point)
    return brick_map.get_voxel(coords) if coords is not None else None

def create_buffer():
    """Initializes the output image buffer."""
    # [G] Standard buffer allocation
    return ImageBuffer(width=1024, height=1024)

def compute_disk_aabb(p, n, radius):
    """Computes axis-aligned bounding box for a disk."""
    # [G] Standard AABB computation for a disk facing n at p with radius
    return AABB(p - radius, p + radius)

def evaluate_disk_footprint(pixel, p, n, radius):
    """Evaluates spatial weight of a disk at a pixel."""
    # [G] Standard disk footprint: 1.0 inside radius, 0.0 outside
    dist = length(pixel - p)
    return 1.0 if dist <= radius else 0.0

def estimate_pixel_footprint_size(origin, direction):
    """Estimates pixel footprint size at current depth."""
    # [G] Standard estimation based on camera FOV and depth
    return 0.01  # Placeholder for standard camera projection math

def point_to_voxel_coords(brick_map, point):
    """Maps a 3D point to voxel grid coordinates."""
    # [G] Standard coordinate transformation
    return (point - brick_map.origin) / brick_map.voxel_size

def ray_length:
    return 100.0  # [G] Standard ray length parameter
```

**Parameters:**
- **ShadingRate:** Controls the granularity of the brick rendering. Higher values reveal the disk nature of voxels. Lower values help with thin geometry representation at the cost of increased file size [S1].

**Edge Cases and Pitfalls:**
- **Silhouette Bloat:** If $P$ and $N$ data are not baked, disks are centered at voxel centers and face the camera, leading to bloated silhouettes [S1].
- **Thin Geometry:** For long thin geometry (e.g., cylinders), points are far apart along the length, requiring large radii to cover gaps, causing significant silhouette bloat [S1]. The workaround is to reduce `ShadingRate` during baking and rendering, which increases file size [S1].
- **Motion Blur:** Deformation motion blur is not supported in PRMan 13.0.4 [S1].

## Operating characteristics
- **Time Complexity:** Not given in the sources. Rendering time depends on the number of visible bricks and the selected LOD [S1].
- **Memory Complexity:** Not given in the sources. Memory usage is proportional to the number of loaded bricks, with the hierarchical structure allowing coarse levels to be used when fine detail is not needed [S1].
- **Strengths:** Efficient handling of large datasets; supports both surface and volume rendering; integrates with the Reyes algorithm and ray tracing [S1].
- **Limitations:** Silhouette quality degrades without baked $P$ and $N$ data; thin geometry requires careful tuning of `ShadingRate` [S1].
- **When to Use:** Suitable for rendering large point clouds, surfaces, and volumes where hierarchical data access is beneficial [S1].
- **When Not to Use:** When high-fidelity silhouettes are critical without baked $P/N$ data, or when deformation motion blur is required, as it is not supported in PRMan 13.0.4 [S1].

## Background
The Brick Map Geometric Primitive was introduced in PRMan 12.0 as a 3D data structure for textures on surfaces and in volumes [S1]. It was extended in PRMan 13.0 to function as a geometric primitive on equal footing with quadrics, polygon meshes, NURBS patches, and subdivision surfaces [S1]. This extension allows brick maps to be rendered using the Reyes algorithm, ray traced, motion blurred, shaded, and displacement mapped [S1].

## Sources
[S1] The Brick Map Geometric Primitive, https://smartcg.com/tech/cg/refs/man/RMS_1.0/rman/prman_technical_rendering/AppNotes/brickmapgprim.html, fetched 2026-10-28
