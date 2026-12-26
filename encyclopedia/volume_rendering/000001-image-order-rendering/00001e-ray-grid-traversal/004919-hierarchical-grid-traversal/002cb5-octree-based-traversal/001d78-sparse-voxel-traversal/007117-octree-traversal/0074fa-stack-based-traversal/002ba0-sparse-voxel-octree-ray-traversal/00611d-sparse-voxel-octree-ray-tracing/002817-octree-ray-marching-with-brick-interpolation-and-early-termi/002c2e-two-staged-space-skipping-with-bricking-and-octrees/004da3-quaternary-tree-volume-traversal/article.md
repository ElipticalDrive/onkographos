# Quaternary Tree Volume Traversal

Also called: CPU-GPU Split Volume Rendering, Tile-based Ray Casting

## Overview
Quaternary Tree Volume Traversal is a two-stage rasterization process distributed between a central processor and a graphics processing unit [S1]. The CPU divides object space using a quaternary tree to find intersections, and the GPU performs ray casting and shading [S1].

## How it works
**Inputs:**
- Object data (functionally defined or geometric primitives) [S1].
- A target tile size parameter that terminates the CPU subdivision [S1].

**Outputs:**
- A rendered image with smooth shading and lighting [S1].
- Z-coordinates and surface normals for each pixel [S1].

**Data Structures:**
- **Quaternary Tree:** Each node represents a square region in the XY plane and branches into four children corresponding to the quadrants of the parent region [S1].
- **Fragment List:** A list of fragments where geometric objects intersect with tiles, serving as primitives for the GPU stage [S1].

**Algorithm Steps:**
1. CPU: Divide the current region into four equal parts in the XY plane [S1].
2. CPU: Test each part for intersection with the object [S1].
3. CPU: If a part does not intersect the object, neglect it; if it intersects, repeat the division procedure on that part [S1].
4. CPU: Stop recursion when the current part corresponds to a tile of the predefined size [S1].
5. CPU: Generate a list of fragments representing the geometric objects intersecting with the tiles [S1].
6. GPU: Feed the fragment list to the GPU input [S1].
7. GPU: For each pixel, test the relevant fragment for intersection with a ray directed along the Z-axis [S1].
8. GPU: Perform a binary search along the ray to find the nearest intersection point, defined as the first point where the object function vanishes [S1].
9. GPU: Determine the z-coordinate and surface normal for each pixel [S1].
10. GPU: Apply a local lighting model using the coordinates and normals to compute the final pixel color [S1].

**Formulas:**
- Surface condition: $f(x, y, z) = 0$ defines the object boundary [S1].
- Binary search midpoint: $z_{mid} = (z_{low} + z_{high}) / 2$ [G].
- Normal approximation via central finite differences: $\mathbf{n} = \nabla f / \|\nabla f\|$ [G].

**Parameters:**
- **Tile Size:** The size parameter that terminates the CPU subdivision recursion [S1].
- **Ray Direction:** Fixed along the Z-axis for the GPU stage [S1].

**Pitfalls:**
- **Memory Optimization:** Registers should be used to a maximum degree, and memory should be used jointly to avoid performance penalties from general GPU memory access [S1].
- **Intersection Test Accuracy:** The source does not specify the exact intersection test method, so implementers must choose a robust test appropriate for their object representation [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Fragment:
    def __init__(self, xy_bounds, z_bounds):
        self.xy = xy_bounds
        self.z_bounds = z_bounds

def intersects_object(xy_bounds, z_bounds):
    # [G] Standard axis-aligned bounding box intersection test against object bounds
    obj_min, obj_max = 0.0, 1.0
    return (xy_bounds[0] < obj_max and xy_bounds[1] > obj_min and
            xy_bounds[2] < obj_max and xy_bounds[3] > obj_min)

def build_quaternary_tree(xy_bounds, z_bounds, tile_size):
    """CPU stage: recursively divide XY region until tile size is reached."""
    width = xy_bounds[1] - xy_bounds[0]
    height = xy_bounds[3] - xy_bounds[2]
    if width <= tile_size and height <= tile_size:
        if intersects_object(xy_bounds, z_bounds):
            return [Fragment(xy_bounds, z_bounds)]
        return []
    mid_x = (xy_bounds[0] + xy_bounds[1]) / 2
    mid_y = (xy_bounds[2] + xy_bounds[3]) / 2
    quadrants = [
        (xy_bounds[0], mid_x, xy_bounds[2], mid_y),
        (mid_x, xy_bounds[1], xy_bounds[2], mid_y),
        (xy_bounds[0], mid_x, mid_y, xy_bounds[3]),
        (mid_x, xy_bounds[1], mid_y, xy_bounds[3])
    ]
    fragments = []
    for quad in quadrants:
        if intersects_object(quad, z_bounds):
            fragments.extend(build_quaternary_tree(quad, z_bounds, tile_size))
    return fragments

def evaluate_scalar_field(x, y, z):
    # [G] Standard evaluation of the implicit surface function f(x,y,z)
    return 0.0

def binary_search_z(origin_x, origin_y, z_min, z_max):
    """GPU stage: binary search along Z for first vanishing point."""
    low, high = z_min, z_max
    for _ in range(32):
        mid_z = (low + high) / 2
        val = evaluate_scalar_field(origin_x, origin_y, mid_z)
        if abs(val) < 1e-4:
            return mid_z
        if val > 0:
            high = mid_z
        else:
            low = mid_z
    return (low + high) / 2

def calculate_normal(x, y, z):
    # [G] Central finite differences for gradient
    h = 1e-5
    dx = evaluate_scalar_field(x+h, y, z) - evaluate_scalar_field(x-h, y, z)
    dy = evaluate_scalar_field(x, y+h, z) - evaluate_scalar_field(x, y-h, z)
    dz = evaluate_scalar_field(x, y, z+h) - evaluate_scalar_field(x, y, z-h)
    length = (dx*dx + dy*dy + dz*dz)**0.5
    return (dx/length, dy/length, dz/length)

def apply_lighting(x, y, z, normal):
    # [G] Simple diffuse lighting model
    return 0.5 + 0.5 * max(0.0, normal[2])

def render(fragments, image_width, image_height, tile_size):
    image = [[0.0] * image_width for _ in range(image_height)]
    for y in range(image_height):
        for x in range(image_width):
            frag = None
            for f in fragments:
                if f.xy[0] <= x < f.xy[1] and f.xy[2] <= y < f.xy[3]:
                    frag = f
                    break
            if frag is not None:
                z_intersect = binary_search_z(x, y, frag.z_bounds[0], frag.z_bounds[1])
                if z_intersect is not None:
                    normal = calculate_normal(x, y, z_intersect)
                    image[y][x] = apply_lighting(x, y, z_intersect, normal)
    return image
```

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Depends on the number of fragments generated, and memory is optimized by using registers and joint memory access [S1].
- **Performance:** Tested on Intel Core2 CPU E8400 3.0 GHz and NVIDIA GeForce GTX 470 GPU, and the method reduces visualization time by effective use of computational resources [S1].
- **Strengths:** At an early stage, larger parts of the cube that do not contain the object can be neglected, reducing the workload on the GPU [S1].
- **Limitations:** Requires a two-stage pipeline with CPU-GPU communication, and the method is specific to functionally defined objects and assumes rays directed along the Z-axis [S1].

## Background
The method was proposed in the paper "GPU-based volume-oriented rendering of functionally defined objects" [S1]. It was implemented using NVIDIA CUDA architecture and DirectX API [S1]. The testing was conducted on an Intel Core2 CPU E8400 3.0 GHz and an NVIDIA GeForce GTX 470 GPU [S1]. The research focuses on optimizing volume-oriented rendering by splitting the rasterization process between the CPU and GPU [S1].

## Sources
[S1] GPU-based volume-oriented rendering of functionally defined objects, https://doi.org/10.21279/1454-864x-18-i2-005, fetched 2026-10-26
