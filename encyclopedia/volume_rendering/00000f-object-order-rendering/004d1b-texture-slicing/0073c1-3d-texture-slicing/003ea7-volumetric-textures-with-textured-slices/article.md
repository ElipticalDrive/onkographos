# Volumetric textures with textured slices

Also called: 3D layer mapping on surface, Textured slices for vegetation

## Overview
Volumetric textures with textured slices is a method for rendering continuous volumetric layers, such as vegetation or fur, by mapping a 3D data set as a texture pattern onto a series of textured slices intersecting a proxy surface [S1]. It solves the problem of efficiently rendering dense, heterogeneous volumes in real-time by leveraging hardware acceleration for filtering and compositing [S1]. Unlike polygonal approaches that require sorting and blending of individual primitives, this method generates fragments that are inherently 3D at their proper depth, providing perfect parallax and smooth hardware-managed filtering [S1]. It requires significantly fewer polygons than other approaches because each instance of the pattern corresponds to a portion of forest which can contain several trees [S1].

## How it works
**Inputs:**
*   A proxy surface representing the base of the volume [S1].
*   A 3D texture data set representing the volumetric pattern [S1].
*   Slicing parameters: spacing, direction selection strategy, and optional multi-resolution criteria [S1, S2].

**Outputs:**
*   A rasterized image of the volumetric layer with correct depth, parallax, and filtering [S1].

**Data Structures:**
*   **Slicing Planes:** A list of parallel planes defined by an origin and a normal vector [S1].
*   **Texture Coordinates:** 3D coordinates mapped from vertex positions to the 3D texture space [S1].

**Algorithm Steps:**
1.  **Determine Slicing Direction:** Select the orientation of the slicing planes based on the viewpoint or surface properties [S1].
2.  **Generate Slicing Planes:** Create a series of parallel planes intersecting the volume bounds [G].
3.  **Compute Intersections:** For each plane, calculate intersection points with the edges of the proxy surface [G].
4.  **Tessellate:** Sort the intersection points on the plane (e.g., by pseudo-angle) and triangulate them into polygons [G].
5.  **Map Texture Coordinates:** Assign 3D texture coordinates to each vertex of the polygons based on their world position relative to the 3D texture's origin and size [S1].
6.  **Hardware Compositing:** Render the textured slices using hardware alpha blending to composite fragments into the frame buffer [G].

**Formulas:**
*   **Plane-Segment Intersection:** For a plane with normal $\mathbf{n}$ and origin $\mathbf{o}$, and a segment from $\mathbf{p}_1$ to $\mathbf{p}_2$:
    $$ t = \frac{\mathbf{n} \cdot (\mathbf{o} - \mathbf{p}_1)}{\mathbf{n} \cdot (\mathbf{p}_2 - \mathbf{p}_1)} $$
    The intersection point is $\mathbf{p}_1 + t(\mathbf{p}_2 - \mathbf{p}_1)$ if $0 \le t \le 1$ [G].
*   **Texture Coordinate Mapping:** For a vertex at position $\mathbf{v}$ and a 3D texture with origin $\mathbf{t}_{origin}$ and size $\mathbf{t}_{size}$:
    $$ \mathbf{v}_{tex} = \left( \frac{\mathbf{v}_x - \mathbf{t}_{origin,x}}{\mathbf{t}_{size,x}}, \frac{\mathbf{v}_y - \mathbf{t}_{origin,y}}{\mathbf{t}_{size,y}}, \frac{\mathbf{v}_z - \mathbf{t}_{origin,z}}{\mathbf{t}_{size,z}} \right) $$
    [S1].
*   **Multi-resolution Criterion C1:** Minimum sections $n$ based on distance $d$ and angle $a$:
    $$ H \times \tan(a) < n \quad \text{if} \quad H \times \tan(a) < d_0 $$
    where $d_0$ is a constant [S2].
*   **Multi-resolution Criterion C2:** Spacing such that projected screen distance $l < d_1$ (pixels):
    $$ F \times H \times \sin(a) < n $$
    where $F$ is a focal factor, $H$ is the height, and $a$ is the viewing angle [S2].
*   **Final Layer Count:**
    $$ n_{final} = \max(C1, C2) $$
    [S2].

**Parameters:**
*   **Spacing:** Distance between slicing planes. Not given in the sources.
*   **Slicing Directions:** Typically 3 directions (1 horizontal, 2 vertical) [S1].
*   **Multi-resolution Constants:** $d_0$, $d_1$, $F$ [S2].

**Edge Cases and Pitfalls:**
*   **Grazing Angles:** Slicing must be adapted to the viewpoint to prevent seeing gaps between slices at grazing angles [S1].
*   **Heterogeneous Data:** Surface-parallel slicing with fins works well for homogeneous data like fur but fails for heterogeneous data like trees [S1].
*   **Degenerate Quality:** When the viewing angle is very acute, the primary slicing direction may produce degenerated quality; alternate directions should be introduced [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def render_volumetric_texture(surface_mesh, volume_texture, camera, spacing, use_multi_resolution=False):
    # 1. Determine slicing direction
    slicing_direction = choose_slicing_direction(camera, surface_mesh)
    
    # 2. Generate parallel planes
    planes = generate_planes(surface_mesh, slicing_direction, spacing)
    
    # 3. Intersect planes with surface and tessellate
    polygons = []
    for plane in planes:
        intersections = []
        for edge in surface_mesh.edges:
            denom = dot(plane.normal, edge.direction)
            if abs(denom) > 1e-6:
                t = dot(plane.normal, plane.origin - edge.start) / denom
                if 0.0 <= t <= 1.0:
                    intersections.append(edge.start + t * edge.direction)
        polygons.extend(triangulate(intersections, plane.normal))
        
    # 4. Sort polygons back-to-front relative to camera [G]
    polygons.sort(key=lambda p: dot(p.centroid, camera.view_vector), reverse=True)
    
    # 5. Render polygons with 3D texture mapping
    for poly in polygons:
        for v in poly.vertices:
            v.tex_coords = map_to_3d_texture(v.position, volume_texture)
        rasterize(poly, volume_texture)

def choose_slicing_direction(camera, mesh):
    # MN98 variant: switch between 3 directions
    # 1 horizontal (parallel to ground), 2 vertical (orthogonal to ground)
    # Choose based on view direction scalar product with texel axes [S1]
    directions = [
        [0, 1, 0],  # Horizontal
        [1, 0, 0],  # Vertical U
        [0, 0, 1]   # Vertical V
    ]
    best_dir = directions[0]
    max_dot = -1
    for d in directions:
        dot_val = abs(dot(normalize(d), camera.view_vector))
        if dot_val > max_dot:
            max_dot = dot_val
            best_dir = d
    return normalize(best_dir)

def generate_planes(mesh, direction, spacing):
    if spacing <= 0:
        return []
    planes = []
    min_proj = min(dot(mesh.bbox.min, direction), dot(mesh.bbox.max, direction))
    max_proj = max(dot(mesh.bbox.min, direction), dot(mesh.bbox.max, direction))
    current = min_proj
    while current <= max_proj:
        planes.append({'origin': [direction[i] * current for i in range(3)], 'normal': direction})
        current += spacing
    return planes

def triangulate(points, plane_normal):
    if len(points) < 3:
        return []
    # Project to 2D plane, subtract centroid to ensure correct angular sorting [G]
    centroid = [sum(p[i] for p in points)/len(points) for i in range(3)]
    if abs(plane_normal[0]) < 0.9:
        u = normalize(cross(plane_normal, [1, 0, 0]))
    else:
        u = normalize(cross(plane_normal, [0, 1, 0]))
    v = cross(plane_normal, u)
    points_2d = [(dot(p - centroid, u), dot(p - centroid, v)) for p in points]
    sorted_indices = sorted(range(len(points)), key=lambda i: math.atan2(points_2d[i][1], points_2d[i][0]))
    sorted_points = [points[i] for i in sorted_indices]
    return [{'vertices': [sorted_points[0], sorted_points[i], sorted_points[i+1]]} for i in range(1, len(sorted_points)-1)]

def map_to_3d_texture(position, texture):
    return [
        (position[0] - texture.origin[0]) / texture.size[0],
        (position[1] - texture.origin[1]) / texture.size[1],
        (position[2] - texture.origin[2]) / texture.size[2]
    ]

def dot(v1, v2):
    return sum(a*b for a, b in zip(v1, v2))

def cross(v1, v2):
    return [v1[1]*v2[2] - v1[2]*v2[1], v1[2]*v2[0] - v1[0]*v2[2], v1[0]*v2[1] - v1[1]*v2[0]]

def normalize(v):
    length = math.sqrt(sum(x*x for x in v))
    return [x/length for x in v]

def rasterize(poly, texture):
    # Sources do not specify the exact shader pipeline implementation. [G]
    pass
```

## Subtopics

### Surface-parallel slicing with fins
Uses only slicing planes parallel to the surface and adds fins (edges extruded along the normal) near the silhouette [S1]. This works well for homogeneous data like fur but fails for heterogeneous data like trees [S1].

### 3D slicing with direction switching
Switches between 3 slicing directions: one horizontal (parallel to the ground) and two vertical (orthogonal to the ground and following the u or v texture parameterization) [S1]. This helps avoid seeing between slices at grazing angles [S1].

### Multi-resolution Layer Selection
Reduces the number of display layers while maintaining visual quality by balancing realism and computing speed [S2]. It calculates the minimum number of layers based on distance and viewing angle criteria (C1 and C2) and precomputes intermediate images using Porter-Duff compositing [S2]. When the viewing angle is acute, it introduces alternate slicing directions to avoid degenerated quality [S2].

## Operating characteristics
*   **Time Complexity:** Proportional to the number of generated slices and their tessellation [G].
*   **Memory Complexity:** Not given in the sources [G].
*   **Performance:** Requires far fewer polygons than polygonal approaches because each texture instance covers a portion of the forest containing several trees [S1]. Hardware acceleration provides smooth filtering and perfect parallax [S1].
*   **Strengths:** Perfect parallax, smooth hardware filtering, fewer polygons, real-time capability [S1].
*   **Limitations:** Slicing must be adapted to the viewpoint to prevent gaps at grazing angles [S1]. Surface-parallel slicing fails for heterogeneous data [S1]. Multi-resolution adds complexity to precomputation [S2].
*   **When to Use:** Rendering continuous volumetric layers like vegetation or fur where hardware acceleration is available and parallax is important [S1].
*   **When Not to Use:** Heterogeneous data with surface-parallel slicing [S1]. When gaps between slices are unacceptable without adaptive direction switching [S1].

## Background
The volumetric textures approach was first introduced in ray-tracing [KK89, Ney98] and later adapted to hardware rendering [MN98, LPFH01] [S1]. It is especially adapted to layers of continuous vegetation covering a landscape [S1]. Real-time volume rendering tools such as Volumizer generally prefer slices facing the view direction for better antialiasing, but this can complicate adaptive slicing of 3D layers mapped on surfaces [S1].

## Sources
[S1] Rendering Forest Scenes in Real-Time, https://doi.org/10.2312/egwr/egsr04/093-102, fetched 2026-10-26
[S2] Integration of Voxel Colouring Technique in the Volumetric Textures Representation Based on Image Layers, https://doi.org/10.3844/jcssp.2006.600.606, fetched 2026-10-26
