# 3D Texture Slicing

Also called: Volumetric Texture Slicing, 3D Layer Slicing

## Overview
3D Texture Slicing is a family of object-order volume rendering techniques that represent volumetric data as a series of parallel planar slices textured with a 3D texture map . It solves the problem of efficiently rendering dense, heterogeneous volumetric layers (such as vegetation, fur, or continuous canopies) by leveraging hardware texture filtering for smooth antialiasing and correct parallax, which polygonal representations lack . It sets itself apart from sibling methods by generating fragments that are "really 3D" at their proper depth, allowing for natural surface-conforming geometry without forcing slices to face the camera as in view-aligned slicing .

## Shared principles
The 3D Texture Slicing family shares the following mechanism, terms, and mathematical foundations:

1.  **Proxy Geometry:** The volume is intersected by a series of parallel planes . These planes are represented as geometric primitives (typically quads, triangles, or triangle strips) in screen space or object space . The geometry represents the "cut" through the volume [G].
2.  **Intersection Computation:** The core algorithm involves calculating the intersection points between the slicing plane and the volume's bounding box or individual cells [G]. For bounding box approaches, this involves solving line-plane intersection equations [G]. For cell-based approaches, it involves slicing individual grid cells .
3.  **Polygon Tessellation:** The resulting intersection points are sorted and tessellated into triangles or triangle strips suitable for rasterization . Sorting is often done by projecting points onto a 2D plane and computing a pseudo-angle to avoid trigonometric functions .
4.  **Texture Mapping:** The generated polygons are textured using the volume data . Texture coordinates are specified at the polygon corners and interpolated across the plane by the graphics hardware to sample the scalar field .
5.  **Hardware Compositing:** The fragments are composited into the frame buffer using hardware-supported alpha blending . The standard blending equation is:
    $$ C_{dest} = C_{src} \cdot A_{src} + C_{dest} \cdot (1 - A_{src}) $$
    where $C_{src}$ and $A_{src}$ are the color and opacity from the texture sample, and $C_{dest}$ is the current frame buffer color [G]. This implements the discrete volume rendering integral when slices are processed in correct depth order .
6.  **Depth Ordering:** To ensure correct transparency, slices must be rendered in back-to-front (or front-to-back with appropriate blending) order relative to the viewer .

**Algorithm Steps:**
1. Determine the slicing direction based on the viewpoint or surface normal .
2. Generate a series of parallel planes intersecting the volume bounds, spaced according to distance/angle criteria or a fixed value .
3. Compute intersections between each plane and the proxy surface edges [G].
4. Project intersection points onto the slicing plane, sort them by pseudo-angle, and tessellate into a triangle fan .
5. Sort all generated polygons back-to-front relative to the camera view vector .
6. Rasterize polygons with 3D texture coordinates mapped from vertex world positions, using hardware alpha blending for compositing .

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def render_volumetric_texture(surface_mesh, volume_texture, camera, spacing):
    # 1. Determine slicing direction based on viewpoint or surface normal 
    slicing_direction = choose_direction(camera, surface_mesh)
    
    # 2. Generate parallel planes intersecting the volume bounds 
    planes = generate_planes(surface_mesh, slicing_direction, spacing)
    
    # 3. Intersect planes with surface and tessellate into triangles [G]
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
        
    # 4. Sort polygons back-to-front relative to camera 
    polygons.sort(key=lambda p: dot(p.centroid, camera.view_vector), reverse=True)
    
    # 5. Render polygons with 3D texture mapping 
    for poly in polygons:
        for v in poly.vertices:
            # Map 3D position to normalized 3D texture coordinates 
            v.tex_coords = [(v.position[i] - volume_texture.origin[i]) / volume_texture.size[i] for i in range(3)]
        rasterize(poly, volume_texture)

def choose_direction(camera, mesh):
    # Returns a unit vector for the slicing plane normal 
    # MN98 variant selects between horizontal or two vertical directions based on view 
    return mesh.normal

def generate_planes(mesh, direction, spacing):
    # Returns list of plane origins along the direction 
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
    # Projects points to 2D plane for sorting by pseudo-angle 
    if len(points) < 3:
        return []
    if abs(plane_normal[0]) < 0.9:
        u = normalize(cross(plane_normal, [1, 0, 0]))
    else:
        u = normalize(cross(plane_normal, [0, 1, 0]))
    v = cross(plane_normal, u)
    points_2d = [(dot(p, u), dot(p, v)) for p in points]
    sorted_indices = sorted(range(len(points)), key=lambda i: math.atan2(points_2d[i][1], points_2d[i][0]))
    sorted_points = [points[i] for i in sorted_indices]
    return [{'vertices': [sorted_points[0], sorted_points[i], sorted_points[i+1]]} for i in range(1, len(sorted_points)-1)]

def dot(v1, v2):
    return sum(a*b for a, b in zip(v1, v2))

def cross(v1, v2):
    return [v1[1]*v2[2] - v1[2]*v2[1], v1[2]*v2[0] - v1[0]*v2[2], v1[0]*v2[1] - v1[1]*v2[0]]

def normalize(v):
    length = math.sqrt(sum(x*x for x in v))
    return [x/length for x in v]

def rasterize(poly, texture):
    # Standard GPU rasterization with 3D texture sampling and alpha blending [G]
    # Sources do not specify the exact shader pipeline implementation.
    pass
```

## Subtopics

### [Volumetric textures with textured slices](9800-volumetric-textures-with-textured-slices.md)
Renders a 3D layer (e.g., vegetation) on a surface by mapping a 3D data set as a texture pattern onto parallel slices. It provides perfect parallax and leverages hardware filtering for antialiasing, unlike polygonal data. It differs from view-aligned slicing by not forcing slices to face the camera, allowing surface-conforming geometry but requiring viewpoint adaptation to prevent gaps. Choose it for dense, heterogeneous volumetric layers like fur or canopies.

### [3D Texture Generation](10399-3d-texture-generation.md)
Encompasses methods for storing volumetric scalar field data directly into a 3D texture object, allowing the GPU to perform volume rendering operations via hardware-accelerated texture lookups. It focuses on the fundamental mechanism of populating a 3D texture array for direct hardware sampling, offloading composition and interpolation from the CPU. Choose it when offloading volume composition to the GPU texture unit is required.

### [Hardware-Accelerated Texture Mapping](21070-hardware-accelerated-texture-mapping.md)
Exploits GPUs to achieve interactive frame rates for structured grids by utilizing hardware parallel logic, cache coherency, and native support for trilinear interpolation and alpha compositing. It differs from Shear-Warp by avoiding the final warp step and from Custom Hardware Units by using general-purpose programmable GPUs. Choose it for structured grids fitting in main memory where software rendering is too slow.

## Background
The technique originated in the late 1990s as a method to render complex volumetric phenomena like fur and vegetation efficiently on available graphics hardware [G]. It was developed to address the limitations of polygonal rendering for dense, fine-grained structures and the high computational cost of pure ray casting [G]. The approach relies on the maturity of 3D texture mapping and hardware alpha blending capabilities in graphics pipelines [G].

## Sources
