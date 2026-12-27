# Single-Pass Splat Rendering Pipeline

Also called: Single-Pass High-Quality Splatting

## Overview
A real-time splat rendering pipeline that combines splat and mesh rendering components to enable high-quality shader effects (reflection, refraction) in a single rendering pass, avoiding multi-pass blending artifacts and reducing memory/workload compared to dense point sets [S1, unofficial]. It differs from sibling methods like the [Three-Pass GPU Point Rendering Pipeline](2837-three-pass-gpu-point-rendering-pipeline.md) by replacing screen-space blending with object-space attribute interpolation on regular grid patches, thereby eliminating the need for multiple render targets or additional blending passes [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D point set representing a surface, partitioned into patches. Each patch is parameterized as an elevation map over a planar domain [S1, unofficial].
*   **Output:** A rendered image with continuous attributes (normals, colors) and high-quality lighting effects (reflection, refraction) in a single pass [S1, unofficial].

**Data Structures:**
The resampled model is stored completely on graphics hardware [S1, unofficial]. The data layout per patch is as follows:
1.  **Patch Geometry:**
    *   **Plane Parameters:** A 3D point (origin), a normal vector, and the grid resolution ($N \times M$) [S1, unofficial].
    *   **Height Field:** A rectangular array of height values (elevation data) [S1, unofficial]. Some grid points may be flagged using a special height value indicating that the patch does not include a point above that grid point, allowing for arbitrarily shaped supports [S1, unofficial].
    *   **Attribute Maps:** Corresponding attribute fields of arbitrary resolution, such as color texture maps and normal maps, stored as texture objects [S1, unofficial].
2.  **VBO (Vertex Buffer Object):** Stores point positions and elevation data for each patch [S1, unofficial]. Point positions on the patch plane are expressed by a single index value (combined row and column address in the sampling grid) [S1, unofficial].
3.  **Index Buffer:** A linear list $1, 2, \dots, n$, where $n$ is the number of points in the patch [S1, unofficial]. No connectivity encoding is needed [S1, unofficial].
4.  **Model Side Information:** One $4 \times 4$ transformation matrix per patch [S1, unofficial].

**Parameters:**
*   **Epsilon ($\epsilon$):** A positive value used during patch construction [S1, unofficial]. An input point is included in a patch if its $\epsilon$-neighborhood intersects the point set of the region [S1, unofficial]. This ensures patches slightly overlap to prevent gaps [S1, unofficial].
*   **Sampling Step Size ($\mu$):** The distance between grid points on the patch plane [S1, unofficial].

**Steps:**
1.  **Patch Construction (Pre-processing):** Partition the input 3D point set into patches [S1, unofficial]. Parameterize each patch as a height field over a planar domain [S1, unofficial]. Resample the surface using Moving Least Squares (MLS) [S1, unofficial]. To ensure continuous rendering despite potential gaps from MLS, include input points near patch boundaries if their $\epsilon$-neighborhood intersects the region [S1, unofficial]. Resample attributes (normals, colors) onto the regular grid [S1, unofficial]. Upload VBOs, index buffers, texture objects, and transformation matrices to GPU memory [S1, unofficial].
2.  **Rendering Loop:** Iterate over all patches [S1, unofficial]. For each patch, address the respective texture objects and trigger the corresponding VBO for rendering using the linear index buffer [S1, unofficial].
3.  **Vertex Shader:** Translate point positions according to their elevation values [S1, unofficial]. Rotate the translated points using the patch's $4 \times 4$ transformation matrix to place them on the surface of the original model [S1, unofficial]. Set the radius of each point according to Eq. (1) to define the extension of the point sprite for rasterization [S1, unofficial].
4.  **Fragment Shader:** Transform point-sprite fragments to simulate splatting, since point sprites are screen-aligned primitives [S1, unofficial]. Determine per-fragment UV coordinates using continuous attribute interpolation [S1, unofficial]. Perform final illumination by summing contributions from lighting, texture mapping, reflectance mapping, and refraction mapping [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def preprocess_patches(point_set, epsilon):
    patches = []
    for region in point_set:
        # Parameterize as height field over planar domain
        plane_origin, plane_normal, grid_res = parameterize_region(region)
        # Resample surface using MLS
        height_field = resample_mls(region.points, plane_origin, plane_normal, grid_res)
        # Ensure overlap to prevent gaps
        height_field = apply_epsilon_overlap(height_field, region.points, epsilon)
        # Resample attributes
        color_map = resample_attribute_map(region.points, 'color', grid_res)
        normal_map = resample_attribute_map(region.points, 'normal', grid_res)
        # Model side info
        transform_matrix = build_transformation_matrix(plane_origin, plane_normal)
        patches.append({
            'height_field': height_field,
            'color_map': color_map,
            'normal_map': normal_map,
            'transform_matrix': transform_matrix,
            'grid_res': grid_res,
            'plane_origin': plane_origin,
            'plane_normal': plane_normal
        })
    return patches

def render_pipeline(patches):
    for patch in patches:
        bind_texture(patch['color_map'], unit=0)
        bind_texture(patch['normal_map'], unit=1)
        bind_vbo(patch['height_field'])
        # Linear index buffer 1..n
        index_buffer = list(range(1, patch['grid_res'][0] * patch['grid_res'][1] + 1))
        draw_indexed_points(index_buffer, patch)

def vertex_shader(index, patch):
    grid_res = patch['grid_res']
    row = (index - 1) // grid_res[1]
    col = (index - 1) % grid_res[1]
    height = patch['height_field'][row, col]
    if height is None: # Flagged grid point
        return None
    # Translate according to elevation
    local_pos = patch['plane_origin'] + height * patch['plane_normal']
    # Rotate using 4x4 matrix
    world_pos = patch['transform_matrix'] @ vec4(local_pos, 1.0)
    # Set radius based on sampling step and elevation variance
    mu = grid_res.step_size
    variance = compute_elevation_variance(patch['height_field'], row, col)
    # Exact formula not fully specified in sources; scales base radius by elevation variance and angle constants [S1, unofficial]
    radius = 0.5 * math.sqrt(2) * mu * (1.0 + variance)
    return world_pos, radius

def fragment_shader(splat_pos, uv_coords, patch):
    # Project fragment back to patch to interpolate UVs from nearby points
    interpolated_uv = project_fragment_to_patch(splat_pos, patch.plane_origin, patch.plane_normal)
    # Sample attributes
    color = sample_texture(patch['color_map'], interpolated_uv)
    normal = sample_texture(patch['normal_map'], interpolated_uv)
    # Final illumination
    lighting = compute_phong_lighting(normal, view_direction, light_direction)
    reflection = compute_cube_map_reflection(normal, view_direction, patch['env_map'])
    refraction = compute_cube_map_refraction(normal, view_direction, patch['env_map'])
    return lighting + color + reflection + refraction

# Helper definitions
def parameterize_region(region):
    return region.origin, region.normal, region.grid_resolution

def resample_mls(points, origin, normal, res):
    # Moving Least Squares surface reconstruction on regular grid [S1, unofficial]
    return mls_surface_grid(points, origin, normal, res)

def apply_epsilon_overlap(height_field, points, epsilon):
    for point in points:
        if distance_to_region(point, region) <= epsilon:
            grid_coords = project_to_grid(point, region)
            height_field[grid_coords] = point.elevation
    return height_field

def resample_attribute_map(points, attr_type, res):
    return bilinear_interpolation_grid(points, region.projection, attr_type, res)

def build_transformation_matrix(origin, normal):
    return look_at_matrix(origin, origin + normal, up_vector)

def compute_elevation_variance(height_field, row, col):
    neighbors = [height_field[r, c] for r, c in neighbors_of(row, col) if valid(r, c)]
    return variance(neighbors)

def project_fragment_to_patch(fragment_pos, plane_origin, plane_normal):
    # Project screen-aligned fragment back onto the patch plane for UV lookup [S1, unofficial]
    return fragment_pos - plane_origin

def compute_phong_lighting(normal, view_dir, light_dir):
    return diffuse_component(normal, light_dir) + specular_component(normal, view_dir, light_dir)

def compute_cube_map_reflection(normal, view_dir, env_map):
    reflect_vec = reflect(view_dir, normal)
    return sample_cube_map(env_map, reflect_vec)

def compute_cube_map_refraction(normal, view_dir, env_map):
    refract_vec = refract(view_dir, normal, 1.0/1.5)
    return sample_cube_map(env_map, refract_vec)
```

**Edge Cases and Pitfalls:**
*   **Gaps between patches:** Moving least squares resampling cannot guarantee no gaps [S1, unofficial]. Patches must slightly overlap using $\epsilon$ to ensure continuous error-free rendering [S1, unofficial].
*   **Holes between splats:** Elevating samples in the normal direction may result in holes [S1, unofficial]. Splat radii are adjusted based on the variance between neighboring elevation values and the angle between them, using scaling and maximal radius constants [S1, unofficial].
*   **Performance:** The pipeline avoids performance-hungry GPU functionality such as multiple render targets and additional blending passes [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** One single rendering pass [S1, unofficial]. This simplifies overall rendering complexity compared to current GPU-based splatting techniques which require at least three rendering passes [S1, unofficial].
*   **Memory Complexity:** The resampled model is stored completely on graphics hardware [S1, unofficial]. Connectivity is implicit and reconstructed in the fragment shader, requiring no additional memory for connectivity structures [S1, unofficial].
*   **Strengths:** Enables high-quality shader effects (reflection, refraction) without densely sampled models [S1, unofficial]. Improves quality of reconstructed attributes (normals, texture coordinates) by interpolating in object space rather than blending in screen space [S1, unofficial]. Continuous attributes on and between splats [S1, unofficial].
*   **Limitations:** Requires pre-processing to construct patches and resample data [S1, unofficial]. Relies on point sprite extensions and specific GPU shader capabilities [S1, unofficial].
*   **When to use:** Real-time rendering of point-sampled surfaces where high-quality shading effects are required and performance is critical [S1, unofficial].
*   **When not to use:** Scenes requiring dynamic topology changes that are difficult to re-partition into patches, or when strict multi-pass post-processing is required for other effects [S1, unofficial].

## Background
*   **Origin:** Introduced by Tilo Ochotta, Stefan Hiller, and Dietmar Saupe in September 2006 [S1, unofficial].
*   **Publication:** Published as Konstanzer Schriften in Mathematik und Informatik Nr. 219 [S1, unofficial].
*   **History:** The method was developed to address the limitations of existing splatting approaches that required multiple passes and suffered from blurring due to screen-space blending [S1, unofficial]. It leverages the compactness of elevation maps and the efficiency of point sprites to achieve real-time performance with high visual quality [S1, unofficial].

## Sources
[S1] Single-Pass High-Quality Splatting, http://nbn-resolving.de/urn:nbn:de:bsz:352-opus-22395, fetched 2026-10-26 (unofficial)
