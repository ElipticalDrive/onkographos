# LinPrim Differentiable Rendering Pipeline

Also called: LinPrim Rendering, LinPrim rasterizer, Linear Primitive Rendering, Linear Primitives for Differentiable Volumetric Rendering, Octahedron Rendering

## Overview
LinPrim is a differentiable rendering pipeline that replaces the standard 3D Gaussian ellipsoids with convex polyhedra, specifically octahedra, to enable efficient volumetric rendering via ray-primitive intersection [S1]. Unlike sibling methods that rely on analytic Gaussian responses or complex volume density fields, LinPrim computes opacity based on the physical path length of a ray through the primitive, allowing for direct backpropagation of gradients through geometric intersection calculations [S1]. It builds on the core 3D Gaussian Splatting pipeline but diverges in attribute representation and rasterization logic, offering a bounded, triangular geometry that expands the applicability of differentiable rendering while retaining real-time performance [S1].

## How it works
The method consists of a two-stage process: per-primitive preprocessing followed by per-pixel rasterization and compositing [S1].

### Inputs and Outputs
*   **Inputs:**
    *   Scene primitives defined by position, distances (defining shape), rotation, and Spherical Harmonic (SH) coefficients [S1].
    *   Camera pose and intrinsic parameters [S1].
    *   Image resolution [S1].
*   **Outputs:**
    *   Final composited image with color and opacity per pixel [S1].

### Data Structures
Each primitive stores the following attributes [S1]:
1.  **Position:** 3D center coordinate $\mathbf{p} \in \mathbb{R}^3$ [S1].
2.  **Shape (Distances):** For octahedra, a single distance value $d$ is stored to describe opposing corners, enforcing symmetry such that opposite vertices share the same distance from the center [S1]. This reduces complexity and ensures the center is the true geometric center [S1]. (Note: Tetrahedra require 12 floats due to lack of full symmetry [S1]).
3.  **Rotation:** Orientation of the primitive in 3D space [S1].
4.  **Color:** 48 Spherical Harmonic (SH) coefficients (floats) to capture view-dependent color and illumination effects [S1]. This accounts for the majority of memory per primitive [S1].
5.  **Opacity:** A scalar opacity parameter $\alpha$ [S1].

### Numbered Steps

1.  **Primitive Construction:** Construct polyhedra (octahedra) from Structure-from-Motion (SfM) points in a fully differentiable manner [S1]. The primitive is defined by its center, rotation, and symmetric distance parameters [S1].

2.  **Preprocessing (Per-Primitive):**
    *   Transform the primitive into the camera's coordinate system using the camera pose [S1].
    *   Calculate the view-dependent color using the SH coefficients and the viewing direction [S1].
    *   Project the primitive into the 3D affine ray space approximation (EWA Splatting) [S1]. This approximation is valid because small primitives keep the error negligible [S1].
    *   Compute the projected 2D Axis-Aligned Bounding Box (AABB) in screen space to determine visibility [S1].
    *   Store the $L_1$-slab parameters of the projected octahedron for rasterization [S2, unofficial].

3.  **Global Sorting and Tiling:**
    *   Tile the screen into regions [S1].
    *   Sort primitives within each tile according to an approximate front-to-back order, leveraging techniques from 3DGS [S1].

4.  **Rasterization (Per-Pixel):**
    *   For each pixel, reconstruct the pixel ray using the +0.5 pixel-center convention [S2, unofficial].
    *   Determine if the ray intersects the convex primitive [S1]. Since primitives are convex, the ray intersects either twice or not at all [S1].
    *   Use the Möller-Trumbore Intersection Algorithm (MTIA) to find the entry and exit intersection points [S1]. This algorithm is fully differentiable [S1].
    *   If two intersections exist, calculate the path length (distance between intersection points) [S1].

5.  **Opacity and Density Calculation:**
    *   Normalize intersection distances to handle scale ambiguity [S1]. Determine the smallest distance $d$ among all primitives and scale all distance measurements accordingly [S1].
    *   Compute the density $\sigma$ based on the primitive's opacity $\alpha$ and the normalized distances $d_x, d_y, d_z$ (where $d_x, d_y, d_z$ are the normalized distances along the axes) [S1]:
        $$
        \sigma(\alpha) = -\frac{\log(1 - 0.99 \cdot \alpha)}{2 \cdot \min(d_x, d_y, d_z)}
        $$
    *   Compute the Beer-Lambert opacity contribution from the ray’s entry and exit depths through the octahedron using the calculated density and path length [S2, unofficial].

6.  **Compositing:**
    *   Aggregate color contributions of all visible primitives via alpha blending in front-to-back order [S1].
    *   Stop blending once the cumulative opacity reaches a threshold of 0.999 [S1].

7.  **Optimization (Training):**
    *   Backpropagate image-space errors through the MTIA intersection calculations to distribute gradients onto the geometric features (position, rotation, distances) of each polyhedron [S1].
    *   Adjust primitives' features and population based on gradient flow by comparing the rendered view with a known ground-truth view [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import numpy as np

def linprim_render(primitives, camera, image_width, image_height):
    """
    Renders the scene using the LinPrim pipeline.
    
    Args:
        primitives: List of primitive dicts with keys: center, distance, rotation, sh_coeffs, opacity
        camera: Dict with keys: pose (4x4 matrix), intrinsics (fx, fy, cx, cy)
        image_width, image_height: Integer dimensions.
        
    Returns:
        color_image: (H, W, 3) array
        opacity_image: (H, W) array
    """
    # 1. Preprocessing
    transformed_primitives = []
    for p in primitives:
        p_cam = transform_to_camera_space(p, camera['pose'])
        view_dir = get_view_direction(p_cam, camera)
        color = evaluate_sh(p['sh_coeffs'], view_dir)
        aabb = project_primitive_to_screen(p_cam, camera)
        slab_params = compute_l1_slab_params(p_cam)
        transformed_primitives.append({
            'center': p_cam['center'], 'distance': p_cam['distance'],
            'rotation': p_cam['rotation'], 'color': color, 'opacity': p['opacity'],
            'aabb': aabb, 'slab_params': slab_params
        })

    # 2. Global Sorting and Tiling
    tiles = create_tiles(image_width, image_height)
    tile_primitives = {}
    for prim in transformed_primitives:
        tile_id = get_tile_id(prim['aabb'], tiles)
        if tile_id not in tile_primitives: tile_primitives[tile_id] = []
        tile_primitives[tile_id].append(prim)
    for tile_id in tile_primitives:
        tile_primitives[tile_id].sort(key=lambda p: depth_of_center(p, camera))

    # 3. Rasterization and Compositing
    color_image = np.zeros((image_height, image_width, 3))
    opacity_image = np.zeros((image_height, image_width))
    min_d_global = min(p['distance'] for p in transformed_primitives)

    for tile_id, tile_prims in tile_primitives.items():
        for y, x in tile_pixels_in_tile(tile_id, tiles):
            ray_origin, ray_direction = reconstruct_pixel_ray(x, y, camera)
            cumulative_opacity = 0.0
            accumulated_color = np.zeros(3)
            for prim in tile_prims:
                t_near, t_far = mtia_intersect(ray_origin, ray_direction, prim)
                if t_near is None: continue
                path_length = t_far - t_near
                # Normalize distances relative to global minimum
                norm_d = prim['distance'] / min_d_global
                d_x, d_y, d_z = norm_d, norm_d, norm_d
                # Calculate density using the exact formula from sources [S1]
                alpha = prim['opacity']
                density = -math.log(1 - 0.99 * alpha) / (2 * min(d_x, d_y, d_z))
                # Beer-Lambert opacity from entry/exit depths [S2, unofficial]
                transmittance = math.exp(-density * path_length)
                segment_opacity = 1.0 - transmittance
                weight = segment_opacity * (1.0 - cumulative_opacity)
                accumulated_color += weight * prim['color']
                cumulative_opacity += weight
                if cumulative_opacity > 0.999: break
            color_image[y, x] = accumulated_color
            opacity_image[y, x] = cumulative_opacity
    return color_image, opacity_image

# Helper definitions (standard operations)
def transform_to_camera_space(p, pose):
    """Applies inverse camera pose to position and rotation [G]."""
    inv_pose = np.linalg.inv(pose)
    center = inv_pose[:3, :3] @ p['center'] + inv_pose[:3, 3]
    rotation = inv_pose[:3, :3] @ p['rotation']
    return {'center': center, 'distance': p['distance'], 'rotation': rotation}

def get_view_direction(p_cam, camera):
    """Computes normalized direction from camera origin to primitive center [G]."""
    return (p_cam['center'] - camera['origin']) / np.linalg.norm(p_cam['center'] - camera['origin'])

def evaluate_sh(coeffs, view_dir):
    """Evaluates 48 SH coefficients for the given viewing direction [G]."""
    return np.array(coeffs).reshape(3, 16) @ sh_basis(view_dir)

def project_primitive_to_screen(p_cam, camera):
    """Projects primitive vertices to screen space and computes AABB [G]."""
    verts_cam = construct_octahedron_vertices(p_cam)
    proj_verts = []
    for v in verts_cam:
        if v[2] <= 0: continue
        px = (camera['fx'] * v[0] / v[2]) + camera['cx']
        py = (camera['fy'] * v[1] / v[2]) + camera['cy']
        proj_verts.append([px, py])
    if not proj_verts:
        return {'min': [0, 0], 'max': [0, 0]}
    proj_verts = np.array(proj_verts)
    return {'min': proj_verts.min(axis=0), 'max': proj_verts.max(axis=0)}

def compute_l1_slab_params(p_cam):
    """Stores the L1-slab parameters of the projected octahedron [S2, unofficial]."""
    return {'slab_min': -p_cam['distance'], 'slab_max': p_cam['distance']}

def create_tiles(w, h):
    """Divides image into 16x16 pixel tiles [G]."""
    tile_w, tile_h = 16, 16
    return {'w': tile_w, 'h': tile_h, 'cols': math.ceil(w / tile_w), 'rows': math.ceil(h / tile_h)}

def get_tile_id(aabb, tiles):
    """Maps AABB center to tile index [G]."""
    cx = (aabb['min'][0] + aabb['max'][0]) / 2
    cy = (aabb['min'][1] + aabb['max'][1]) / 2
    return int(cy // tiles['h']) * tiles['cols'] + int(cx // tiles['w'])

def tile_pixels_in_tile(tile_id, tiles):
    """Yields pixel coordinates belonging to a tile [G]."""
    row, col = divmod(tile_id, tiles['cols'])
    for y in range(row * tiles['h'], min((row + 1) * tiles['h'], tiles['rows'] * tiles['h'])):
        for x in range(col * tiles['w'], min((col + 1) * tiles['w'], tiles['cols'] * tiles['w'])):
            yield y, x

def reconstruct_pixel_ray(x, y, camera):
    """Reconstructs ray using +0.5 pixel-center convention [S2, unofficial]."""
    cx = x + 0.5
    cy = y + 0.5
    origin = np.array([0.0, 0.0, 0.0])
    direction = np.array([(cx - camera['cx']) / camera['fx'], 
                          (cy - camera['cy']) / camera['fy'], 
                          1.0])
    return origin, direction / np.linalg.norm(direction)

def depth_of_center(p, camera):
    """Projects primitive center to camera Z for sorting [G]."""
    return p['center'][2]

def mtia_intersect(origin, direction, primitive):
    """Runs MTIA on all octahedron faces, returns min/max t [G]."""
    vertices = construct_octahedron_vertices(primitive)
    faces = get_octahedron_faces()
    t_values = []
    for face in faces:
        v0, v1, v2 = vertices[face[0]], vertices[face[1]], vertices[face[2]]
        t = ray_triangle_intersect(origin, direction, v0, v1, v2)
        if t is not None: t_values.append(t)
    if len(t_values) >= 2:
        t_values.sort()
        return t_values[0], t_values[-1]
    return None, None

def ray_triangle_intersect(origin, direction, v0, v1, v2):
    """Standard Möller-Trumbore intersection algorithm [G]."""
    edge1 = v1 - v0
    edge2 = v2 - v0
    h = np.cross(direction, edge2)
    a = np.dot(edge1, h)
    if abs(a) < 1e-8: return None
    f = 1.0 / a
    s = origin - v0
    u = f * np.dot(s, h)
    if u < 0.0 or u > 1.0: return None
    q = np.cross(s, edge1)
    v = f * np.dot(direction, q)
    if v < 0.0 or u + v > 1.0: return None
    t = f * np.dot(edge2, q)
    return t if t > 1e-8 else None

def construct_octahedron_vertices(p):
    """Generates 6 octahedron vertices from center, rotation, and distance [G]."""
    base = np.array([[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]])
    verts = p['rotation'] @ (base * p['distance']) + p['center']
    return verts

def get_octahedron_faces():
    """Returns indices of 8 triangular faces for an octahedron [G]."""
    return [[0,2,4],[0,4,3],[0,5,2],[0,3,5],[1,4,2],[1,3,4],[1,5,3],[1,2,5]]

def sh_basis(view_dir):
    """Computes 16 SH basis values for degree 2 [G]."""
    x, y, z = view_dir
    return np.array([0.282095, -0.488603*z, 0.488603*y, -0.488603*x, 
                     1.092548*x*y, -1.092548*y*z, 0.315392*(3*z**2-1), 
                     -1.092548*x*z, 0.546274*(x**2-y**2), 0, 0, 0, 0, 0, 0, 0])
```

### Parameters
*   **SH Degree:** 48 coefficients (typically degree 2) are stored per primitive [S1].
*   **Opacity Threshold:** Blending stops when cumulative opacity reaches 0.999 [S1].
*   **Normalization Factor:** The smallest distance $d$ among all primitives is used to scale distances for consistency [S1].

### Edge Cases and Pitfalls
*   **Scale Ambiguity:** Without normalization, the appearance of primitives varies across different scene sizes [S1]. This is handled by scaling all distance measurements relative to the smallest primitive distance $d$ [S1].
*   **Approximation Error:** The 3D affine ray space approximation error grows with distance from the center points [S1]. However, for small primitives required for high-fidelity reconstruction, this error remains negligible [S1].
*   **Degenerate Input:** The method assumes convex primitives [S1].

## Operating characteristics
*   **Time Complexity:** Real-time performance is achieved due to efficient parallelization in preprocessing and tiling-based rasterization [S1]. The use of MTIA enables fully differentiable ray-primitive intersections [S1].
*   **Memory Complexity:** Dominated by the storage of 48 SH coefficients per primitive [S1]. Reducing SH degree or primitive count is the primary way to reduce memory [S1].
*   **Strengths:** Fully differentiable through geometric intersections; bounded geometry simplifies some downstream tasks; comparable photometric quality to 3DGS with real-time speeds [S1].
*   **Limitations:** Scale ambiguity requires global normalization; approximation error in ray space projection (though negligible for small primitives) [S1].
*   **When to use:** When differentiable rendering of volumetric scenes with bounded geometry is required, and real-time performance is critical [S1].
*   **When not to use:** If high-degree view-dependent effects are needed without the memory overhead of 48 SH coefficients per primitive, or if scene scale varies drastically without proper normalization handling [S1].

## Background
LinPrim was introduced in the paper "LinPrim: Linear Primitives for Differentiable Volumetric Rendering" [S1]. It extends the 3D Gaussian Splatting pipeline by replacing Gaussian ellipsoids with octahedra and tetrahedra [S1]. The method was developed to provide an intuitive, bounded representation that allows for differentiable optimization of geometric features via ray-triangle intersections [S1]. It is cited in the XPR renderer documentation as a key example of a point-based primitive that uses slab parameters and ray path length for evaluation [S2, unofficial].

## Sources
[S1] LinPrim: Linear Primitives for Differentiable Volumetric Rendering, https://arxiv.org/abs/2501.16312, fetched 2026-10-26
[S2] XPR: An Extensible Cross-Platform Point-Based Differentiable Renderer, https://doi.org/10.48550/arxiv.2606.11529, fetched 2026-10-26 (unofficial)
