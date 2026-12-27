# Hybrid Rendering for Stress Tensor Fields

Also called: Focus and context visualization

## Overview
Hybrid Rendering for Stress Tensor Fields is a visualization technique that decouples the display of global context from local detail in stress tensor datasets by combining volume rendering with explicit geometric representations (glyphs and tensorlines) [S1, book]. It solves the problem of visual clutter and occlusion in dense tensor fields by allowing users to interactively select specific features via diagram views, which generates a mask to render those features as high-fidelity geometry while the remaining data is shown as a lower-opacity volume [S1, book].

## How it works
The method maintains two parallel rendering paths: a context path (volume rendering) and a focus path (geometric primitives) [S1, book]. Selection of focus regions is driven by user interaction with auxiliary diagram views, such as scatterplots or Mohr diagrams [S1, book].

### Inputs and Outputs
*   **Input:** A 3D stress tensor field $\mathbf{T}(\mathbf{x})$ defined on a voxel grid; user selections from 2D diagram views (e.g., eigenvalue plots) [S1, book].
*   **Output:** A composite image showing volume-rendered context and geometric focus elements [S1, book].

### Data Structures
1.  **Mask Volume $M(\mathbf{x})$:** A 3D volume of the same resolution as the tensor field. Each voxel stores a binary value: $M(\mathbf{x}) = 1$ for focus regions, $M(\mathbf{x}) = 0$ for context regions [S1, book].
2.  **Depth Image of the Geometry:** Stores depth values of rendered geometric focus elements to handle intersections between volume rendering and opaque scene geometry (glyphs/tensorlines) [S1, book].

### Parameters
*   **Scalar Invariant for Context:** Typically von Mises stress, chosen by the user [S1, book].
*   **Opacity Modulation:** Opacity in focus regions is decreased to allow visibility of underlying or overlapping geometry [S1, book].
*   **Glyph Mapping Parameters:** $c$ determines the slope of the antisymmetric mapping function at the origin; $\alpha$ is a scaling parameter; a global scale parameter adjusts glyph size [S1, book].

### Steps
1.  **Mask Generation:** The user selects features in a diagram view [S1, book]. The system maps these selections to the 3D dataset, updating the mask volume $M(\mathbf{x})$ [S1, book].
2.  **Focus Rendering (Geometry):** Selected features are mapped to geometrical tensor representations [S1, book].
    *   **Tensorlines:** Seeds are randomly placed inside voxels where $M(\mathbf{x}) = 1$ [S1, book]. Lines are integrated starting at each seed using a fourth-order Runge-Kutta scheme [S1, book]. Integration stops when the line enters an isotropic region [S1, book].
    *   **Tensor Glyphs:** Ellipsoids are drawn in focus regions [S1, book]. The local tensor is mapped to a positive-definite metric using an antisymmetric mapping to distinguish between positive and negative eigenvalues [S1, book]:
        $$ f(\sigma_i, c, \alpha) = \exp(\alpha \arctan(c \cdot \sigma_i)) $$
        where $\sigma_i$ are the eigenvalues of the tensor [S1, book]. Glyphs are scaled using the global scale parameter [S1, book].
    *   Geometric primitives are rendered into the scene, updating the depth image of the geometry [S1, book].
3.  **Context Rendering (Volume):** Standard GPU ray-casting is performed for the volume rendering of the chosen scalar invariant [S1, book]. During volume traversal, the depth image is checked; rays are stopped as soon as they hit geometry positions to ensure correct intersection and prevent visual overlap [S1, book]. Opacity is decreased in regions where $M(\mathbf{x}) = 1$ to enhance focus geometry visibility [S1, book].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def hybrid_render_stress_tensor(tensor_field, mask_volume, scalar_invariant_func, camera_params):
    """
    Renders a stress tensor field using hybrid focus+context visualization.
    tensor_field: 3D list of tensors T(z,y,x)
    mask_volume: 3D boolean array M(z,y,x)
    scalar_invariant_func: function returning scalar from tensor
    camera_params: dict with origin, direction, near, far, width, height
    """
    D, H, W = len(tensor_field), len(tensor_field[0]), len(tensor_field[0][0])
    cam_depth = [[float('inf')] * W for _ in range(H)]
    color_buffer = [[[0.0, 0.0, 0.0] for _ in range(W)] for _ in range(H)]

    # Step 2: Render Focus Geometry
    # Tensorlines: Random seeds in masked volume, integrate with RK4
    seeds = []
    for z in range(D):
        for y in range(H):
            for x in range(W):
                if mask_volume[z][y][x]:
                    seeds.append([x + 0.5, y + 0.5, z + 0.5])
    for seed in seeds:
        p = seed[:]
        dt = 0.1
        for _ in range(20):
            # [G] Standard RK4 integration for streamlines
            k1 = get_principal_direction(tensor_field, p)
            p2 = [p[i] + 0.5 * dt * k1[i] for i in range(3)]
            k2 = get_principal_direction(tensor_field, p2)
            p3 = [p[i] + 0.5 * dt * k2[i] for i in range(3)]
            k3 = get_principal_direction(tensor_field, p3)
            p4 = [p[i] + dt * k3[i] for i in range(3)]
            k = [k1[i] + 2*k2[i] + 2*k3[i] + k4[i] for i in range(3)]
            p = [p[i] + (dt / 6.0) * k[i] for i in range(3)]
            if is_isotropic(tensor_field, p):
                break
        # [G] Rasterize line segment to depth buffer
        update_depth_buffer_line(seed, p, cam_depth)

    # Tensor Glyphs: Ellipsoids in focus regions
    for z in range(D):
        for y in range(H):
            for x in range(W):
                if mask_volume[z][y][x]:
                    tensor = tensor_field[z][y][x]
                    # [G] Compute eigenvalues/vectors, apply antisymmetric mapping, build ellipsoid mesh
                    glyph_verts = build_ellipsoid_glyph(tensor)
                    update_depth_buffer_glyph(glyph_verts, cam_depth)

    # Step 3: Context Rendering (Volume Ray-casting)
    for y in range(H):
        for x in range(W):
            ray_origin = camera_params['origin']
            ray_dir = camera_params['direction']
            t = camera_params['near']
            alpha_accum = 0.0
            color = [0.0, 0.0, 0.0]
            while t < camera_params['far']:
                # Stop ray traversal if geometry depth is closer than current ray position
                if cam_depth[y][x] <= t:
                    break
                voxel = interpolate_tensor(tensor_field, ray_origin, ray_dir, t)
                scalar_val = scalar_invariant_func(voxel.tensor)
                # Decrease opacity in focus regions
                opacity = 0.1 if mask_volume[voxel.z][voxel.y][voxel.x] else 0.5
                rgb = map_scalar_to_color(scalar_val)
                alpha_accum += (1.0 - alpha_accum) * opacity
                color = [color[i] + rgb[i] * opacity * (1.0 - alpha_accum) for i in range(3)]
                t += 0.1
                if alpha_accum >= 0.99:
                    break
            color_buffer[y][x] = color
    return color_buffer

def get_principal_direction(tensor_field, p):
    # [G] Computes eigenvector corresponding to largest eigenvalue at p
    return [0.0, 0.0, 1.0]

def is_isotropic(tensor_field, p):
    # [G] Checks if eigenvalues at p are equal (shear stress near zero)
    return False

def update_depth_buffer_line(start, end, cam_depth):
    # [G] Projects line segment to camera space and updates cam_depth[y][x]
    pass

def build_ellipsoid_glyph(tensor):
    # [G] Computes eigenvalues/vectors, applies antisymmetric mapping, builds ellipsoid mesh
    return []

def update_depth_buffer_glyph(verts, cam_depth):
    # [G] Rasterizes glyph vertices to camera space and updates cam_depth
    pass

def interpolate_tensor(tensor_field, origin, direction, t):
    # [G] Interpolates tensor at origin + t*direction
    return type('Voxel', (), {'tensor': tensor_field[0][0][0], 'z': 0, 'y': 0, 'x': 0})()

def map_scalar_to_color(scalar_val):
    # [G] Maps scalar invariant to RGB
    return [0.0, 0.0, 0.0]
```

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, book].
*   **Memory Complexity:** Not given in the sources [S1, book].
*   **Strengths:** Provides clear separation of focus and context, allowing detailed analysis of specific stress features without losing the global spatial context provided by the volume rendering [S1, book].
*   **Limitations:** The quality of the focus representation depends on the density of seeds (for tensorlines) or the resolution of the glyph placement [S1, book].
*   **When to use:** When analyzing stress tensor fields where both global distribution (context) and local tensor orientation/magnitude (focus) are critical, and when users need to interactively select regions based on tensor properties [S1, book].
*   **When not to use:** Not given in the sources [S1, book].

## Background
This method was introduced in the context of visual analysis of stress tensor fields, specifically in the paper "A Visual Approach to Analysis of Stress Tensor Fields" [S1, book]. It builds on the general concept of Focus+Context visualization, adapting it to the specific challenges of tensor data, such as the need to represent both magnitude and orientation [S1, book]. The approach leverages the structural relationships in tensor data, often visualized through Mohr diagrams or eigenvalue scatterplots, to drive the selection of focus regions [S1, book]. The use of antisymmetric mapping for glyphs allows for the distinction of eigenvalue signs, which is crucial in stress analysis [S1, book].

## Sources
[S1] A Visual Approach to Analysis of Stress Tensor Fields, https://doi.org/10.4230/dfu.vol2.sciviz.2011.188, fetched 2026-10-26 (book)
