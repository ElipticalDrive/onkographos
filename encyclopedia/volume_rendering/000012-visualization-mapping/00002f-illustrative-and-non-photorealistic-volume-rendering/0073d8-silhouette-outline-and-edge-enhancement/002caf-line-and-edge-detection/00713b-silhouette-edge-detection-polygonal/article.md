# Silhouette Edge Detection (Polygonal)
Also called: Image-based silhouette rendering of polygonal isosurfaces, Polygonal Silhouette Detection, Two-pass silhouette rendering, Wireframe silhouette extraction

## Overview
This method identifies and renders the silhouette edges of a polygonal mesh by distinguishing between front-facing and back-facing polygons [S2, unofficial]. It solves the problem of defining object boundaries in non-photorealistic rendering by leveraging the z-buffer to isolate edges where the surface orientation relative to the camera changes [S2, unofficial]. It is distinguished from continuous surface methods by operating directly on discrete polygonal topology and from image-space methods by relying on geometric visibility tests during rasterization rather than post-processing depth buffers [S1][S2, unofficial].

## How it works
**Inputs and Outputs**
- **Input:** A polygonal mesh (vertices, faces, normals), camera position and orientation, z-buffer, color buffer, shading function [G].
- **Output:** A rendered image where silhouette edges are highlighted via wireframe rendering of specific edges [S2, unofficial].

**Data Structures**
- **Polygon:** Defined by a list of vertices, a computed normal vector, and a centroid [G].
- **Z-Buffer:** A 2D array storing depth values for each pixel, initialized to the far plane depth [G].

**Definitions**
- Let $n_p$ be the surface normal of a polygon [G].
- Let $c$ be the camera origin [S1].
- Let $p$ be a point on the polygon (e.g., centroid) [G].
- The dot product $D = n_p \cdot (p - c)$ determines facing direction [G].
- **Front-facing:** $D > 0$ (assuming standard right-handed coordinate system and outward normals) [G].
- **Back-facing:** $D < 0$ [G].
- **Silhouette Edge:** An edge shared by one front-facing polygon and one back-facing polygon [S1]. For continuous surfaces, the silhouette condition is $n_p \cdot (p - c) = 0$ [S1].

**Steps**
1. **Initialize Z-Buffer:** Clear the depth buffer to the maximum depth value (far plane) [G].
2. **Pass 1 (Front-Facing):**
   - Iterate through all polygons in the mesh [G].
   - Calculate the dot product $D = n_p \cdot (p - c)$ for each polygon [G].
   - If $D > 0$ (front-facing):
     - Render the polygon with the required shading style (e.g., Phong diffuse reflection) [S2, unofficial].
     - Update the z-buffer with the depth values of the rendered pixels [G].
3. **Pass 2 (Back-Facing Silhouette Extraction):**
   - Set the depth test function to `LEQUAL` (less than or equal) [S2, unofficial].
   - Iterate through all polygons in the mesh [G].
   - If $D < 0$ (back-facing):
     - Render the polygon in **wireframe mode** (drawing only edges) [S2, unofficial].
     - The depth test ensures that only the edges of back-facing polygons that are *not* occluded by front-facing polygons (from Pass 1) are drawn [S2, unofficial]. Since front-facing polygons fill the z-buffer, the only visible parts of the back-facing wireframe are the edges adjacent to the front-facing polygons, i.e., the silhouette edges [S2, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_polygonal_silhouette(mesh, camera_pos, z_buffer, color_buffer, shading_func, highlight_color):
    # Initialize z-buffer to maximum depth (far plane)
    for y in range(z_buffer.height):
        for x in range(z_buffer.width):
            z_buffer[y, x] = float('inf')

    # Pass 1: Render front-facing polygons with shading
    for poly in mesh.polygons:
        dot_val = dot(poly.normal, sub(poly.centroid, camera_pos))
        if dot_val > 0:  # Front-facing
            for pixel in rasterize_filled(poly):
                depth = interpolate_depth(pixel, poly)
                color = shading_func(pixel, poly)
                if depth <= z_buffer[pixel]:
                    z_buffer[pixel] = depth
                    color_buffer[pixel] = color

    # Pass 2: Render back-facing polygons in wireframe to extract silhouettes
    # Depth test is set to LEQUAL (draw if new_depth <= existing_depth)
    for poly in mesh.polygons:
        dot_val = dot(poly.normal, sub(poly.centroid, camera_pos))
        if dot_val < 0:  # Back-facing
            for edge in poly.edges:
                for pixel in rasterize_line(edge):
                    depth = interpolate_depth(pixel, poly)
                    if depth <= z_buffer[pixel]:  # LEQUAL test
                        z_buffer[pixel] = depth
                        color_buffer[pixel] = highlight_color

# Standard mathematical and rasterization operations
def dot(v1, v2): return sum(a * b for a, b in zip(v1, v2))
def sub(v1, v2): return tuple(a - b for a, b in zip(v1, v2))
def rasterize_filled(poly):
    # Standard scanline rasterization returning screen-space pixel coordinates
    return []
def interpolate_depth(pixel, poly):
    # Perspective-correct depth interpolation from polygon vertices
    return 0.0
def rasterize_line(edge):
    # Standard DDA line rasterization returning screen-space pixel coordinates
    return []
```

**Parameters**
- **Depth Test:** Must be `LEQUAL` in the second pass [S2, unofficial].
- **Shading Style:** Optional in Pass 1. Commonly uses diffuse reflection from a light source [S2, unofficial].

**Edge Cases and Pitfalls**
- **Degenerate Polygons:** Polygons with zero area or collinear vertices may have undefined normals. These should be skipped or handled with a default normal [G].
- **Precision Errors:** Floating-point inaccuracies in dot product calculation may cause polygons to be classified incorrectly (e.g., $D \approx 0$). A small epsilon threshold may be needed, though the sources do not specify one [G].
- **Open Meshes:** The method assumes closed manifolds. Border edges appear in open polyhedral edges and have only one adjacent polygon, so they are not silhouettes by this definition [S1].

## Operating characteristics
- **Time Complexity:** $O(N)$ where $N$ is the number of polygons, as each polygon is processed twice (once in each pass) [G].
- **Memory Complexity:** $O(W \times H)$ for the z-buffer, where $W$ and $H$ are the image dimensions [G].
- **Limitations:** Only detects silhouettes; does not detect internal edges (creases, ridges) without additional logic; dependent on z-buffer precision; may suffer from z-fighting if depth precision is insufficient [S1][S2, unofficial].
- **When to Use:** When a quick, geometrically accurate silhouette outline is needed for illustrative purposes [G].
- **When Not to Use:** When internal feature edges (creases, valleys) are required, or when working with continuous volume data without a polygonal mesh [G].

## Background
The method is described as an image-based approach utilizing z-buffering to highlight silhouette edges, which are defined as edges connecting front-facing to back-facing polygons [S2, unofficial]. The theoretical basis for silhouette detection on continuous surfaces is given by the condition $n_p \cdot (p - c) = 0$, but for polygonal models, the discrete change in sign of the dot product across shared edges is used [S1]. This approach is part of a broader family of edge rendering techniques that classify edges based on geometric properties [S1].

## Sources
[S1] State of the Art Non-Photorealistic Rendering (NPR) Techniques, https://doi.org/10.2312/localchapterevents/tpcg/tpcg06/089-098, fetched 2026-10-26
[S2] GMS | GMS Current Topics in Computer and Robot Assisted Surgery | Expressive anatomical illustrations based on scanned patien..., https://www.egms.de/static/de/journals/curac/2006-1/curac000009.shtml, fetched 2026-10-30 (unofficial)
