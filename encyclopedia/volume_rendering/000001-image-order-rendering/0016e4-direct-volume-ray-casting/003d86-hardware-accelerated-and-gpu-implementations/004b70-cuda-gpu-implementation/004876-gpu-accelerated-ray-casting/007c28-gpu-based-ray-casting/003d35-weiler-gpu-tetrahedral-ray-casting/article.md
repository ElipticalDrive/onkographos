# Weiler GPU Tetrahedral Ray Casting


## Overview
Weiler GPU Tetrahedral Ray Casting is a hardware-accelerated direct volume rendering method that performs ray traversal and front-to-back compositing on the GPU for unstructured tetrahedral meshes [G]. It builds on [GPU-based Ray Casting](14281-gpu-based-ray-casting.md) by adapting the pipeline to explicit tetrahedral geometry rather than regular grids [G]. It differs from [GPU Isosurface Raycasting of FCC Datasets](4085-gpu-isosurface-raycasting-of-fcc-datasets.md) by operating on unstructured tetrahedral meshes rather than face-centered cubic lattices [G], and from [GPU-based Fast Ray Casting for Metaballs](9502-gpu-based-fast-ray-casting-for-metaballs.md) by using explicit geometric primitives instead of implicit scalar fields [G]. Interactive rendering of mid-sized models is possible with 2 to 5 fps [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A tetrahedral mesh defined by vertex positions and cell connectivity; a scalar field associated with vertices; camera parameters (origin, direction per pixel); transfer function mapping scalar values to color and opacity [G].
*   **Output:** A 2D image with RGBA values [G].

**Data Structures:**
*   **Vertices:** Array of 3D coordinates $(x, y, z)$ [G].
*   **Tetrahedra:** Array of indices referencing four vertices per tetrahedron [G].
*   **Scalar Field:** Array of scalar values associated with vertices [G].
*   **Ray:** Defined by origin $\mathbf{o}$ and direction $\mathbf{d}$ [G].

**Algorithm Steps:**
1.  **Ray Generation:** For each pixel $(u, v)$, compute the ray origin $\mathbf{o}$ and direction $\mathbf{d}$ in world space [G].
2.  **Ray-Tetrahedron Intersection:** For each tetrahedron, compute the intersection interval $[t_{enter}, t_{exit}]$ with the ray [G].
3.  **Sorting & Traversal:** Collect all valid intervals, sort them by $t_{enter}$, and process them front-to-back [G].
4.  **Sample Extraction:** Within the intersected tetrahedron, sample the scalar field value at the intersection point using barycentric interpolation [G].
5.  **Transfer Function:** Map the sampled scalar value to color $C$ and opacity $\alpha$ using a transfer function [G].
6.  **Front-to-Back Compositing:** Accumulate the color and opacity using the standard front-to-back blending equation:
    $$ C_{out} = C_{in} + C_{sample} \cdot \alpha_{sample} \cdot (1 - \alpha_{in}) $$
    $$ \alpha_{out} = \alpha_{in} + \alpha_{sample} \cdot (1 - \alpha_{in}) $$
    where $C_{in}$ and $\alpha_{in}$ are the accumulated color and opacity from previous steps, and $C_{sample}$ and $\alpha_{sample}$ are the color and opacity of the current sample [G].
7.  **Termination:** Stop when the accumulated opacity exceeds a threshold or the ray exits the volume [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def weiler_gpu_tetrahedral_ray_casting(ray_origin, ray_direction, tetrahedra, vertices, scalar_field, transfer_function, max_t):
    accumulated_color = [0.0, 0.0, 0.0, 0.0]
    hits = []
    for tet in tetrahedra:
        v0, v1, v2, v3 = vertices[tet[0]], vertices[tet[1]], vertices[tet[2]], vertices[tet[3]]
        s0, s1, s2, s3 = scalar_field[tet[0]], scalar_field[tet[1]], scalar_field[tet[2]], scalar_field[tet[3]]
        t_enter, t_exit = intersect_ray_tetrahedron(ray_origin, ray_direction, v0, v1, v2, v3)
        if t_enter is not None and t_enter < max_t and t_exit > 0.0:
            hits.append((t_enter, t_exit, v0, v1, v2, v3, s0, s1, s2, s3))
    hits.sort(key=lambda x: x[0])
    for t_enter, t_exit, v0, v1, v2, v3, s0, s1, s2, s3 in hits:
        if t_enter < 0.0:
            continue
        point = ray_origin + ray_direction * t_enter
        scalar = interpolate_scalar(point, v0, v1, v2, v3, s0, s1, s2, s3)
        color, alpha = transfer_function(scalar)
        accumulated_color[0] += color[0] * alpha * (1.0 - accumulated_color[3])
        accumulated_color[1] += color[1] * alpha * (1.0 - accumulated_color[3])
        accumulated_color[2] += color[2] * alpha * (1.0 - accumulated_color[3])
        accumulated_color[3] += alpha * (1.0 - accumulated_color[3])
        if accumulated_color[3] >= 1.0:
            break
    return accumulated_color

def intersect_ray_tetrahedron(ray_origin, ray_direction, v0, v1, v2, v3):
    faces = [(v0, v1, v2), (v0, v2, v3), (v0, v1, v3), (v1, v2, v3)]
    t_vals = []
    for p0, p1, p2 in faces:
        normal = cross_product(subtract(p1, p0), subtract(p2, p0))
        denom = dot_product(normal, ray_direction)
        if abs(denom) < 1e-8:
            continue
        t = dot_product(normal, subtract(ray_origin, p0)) / denom
        if t > 1e-8:
            t_vals.append(t)
    if len(t_vals) < 2:
        return None, None
    t_vals.sort()
    t_enter = t_vals[0]
    t_exit = t_vals[1]
    mid_t = (t_enter + t_exit) / 2.0
    mid_point = ray_origin + ray_direction * mid_t
    bary = barycentric_coordinates(mid_point, v0, v1, v2, v3)
    if all(b >= -1e-6 for b in bary):
        return t_enter, t_exit
    return None, None

def barycentric_coordinates(point, v0, v1, v2, v3):
    v0v1 = subtract(v1, v0)
    v0v2 = subtract(v2, v0)
    v0v3 = subtract(v3, v0)
    p0v = subtract(point, v0)
    det = dot_product(cross_product(v0v1, v0v2), v0v3)
    if abs(det) < 1e-8:
        return [0.0, 0.0, 0.0, 0.0]
    w1 = dot_product(cross_product(p0v, v0v2), v0v3) / det
    w2 = dot_product(cross_product(v0v1, p0v), v0v3) / det
    w3 = dot_product(cross_product(v0v1, v0v2), p0v) / det
    w0 = 1.0 - w1 - w2 - w3
    return [w0, w1, w2, w3]

def interpolate_scalar(point, v0, v1, v2, v3, s0, s1, s2, s3):
    bary = barycentric_coordinates(point, v0, v1, v2, v3)
    return bary[0]*s0 + bary[1]*s1 + bary[2]*s2 + bary[3]*s3
```

**Parameters:**
*   **Transfer Function:** Maps scalar values to color and opacity [G].
*   **Opacity Threshold:** Threshold for terminating ray casting [G].

**Edge Cases and Pitfalls:**
*   **Precision:** Floating-point precision errors can cause gaps or overlaps in the rendered volume [G].
*   **Boundaries:** Ray intersection with the bounding box of the volume must be handled correctly [G].
*   **Degenerate Input:** Tetrahedra with zero volume or coplanar vertices should be handled or excluded [G].

## Subtopics

### [GPU Raytracing with Compute Shaders](25611-gpu-raytracing-with-compute-shaders.md)
This method implements a general-purpose raytracer on the GPU using OpenGL Compute Shaders, bypassing the traditional rasterization pipeline for the core rendering logic. It solves the problem of performing complex ray-scene intersection tests and shading calculations in parallel by dispatching compute work groups that map to image pixels. It differs from hardware-accelerated ray tracing (such as Vulkan Ray Tracing or DirectX Raytracing) by relying on explicit shader-based intersection logic rather than dedicated hardware BVH traversal units, and it differs from the parent [GPU-based Ray Casting](14281-gpu-based-ray-casting.md) by supporting general geometric primitives and lighting models rather than being restricted to tetrahedral volume data.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Interactive rendering of mid-sized models is possible with 2 to 5 fps [S1, unofficial].
*   **Strengths:** Efficient parallelization on GPU; supports unstructured meshes [G].
*   **Limitations:** Performance can degrade with large meshes without acceleration structures; complex intersection tests [G].

## Background
Not given in the sources.

## Sources
[S1] Interactive Volume Rendering Techniques, https://www.scribd.com/document/479714183/Interactive-Volume-Rendering-with-Ray-Tracing, fetched 2026-10-25 (unofficial)
