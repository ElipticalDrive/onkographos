# Interactive Large Iso-Surface Ray Tracing

Also called: Brute-force ray tracing for isosurfaces, DeMarle approach, Direct ray-isosurface intersection, Interactive Ray Tracing for Isosurface Rendering, Out-of-core iso-surface ray tracing

## Overview
This method renders isosurfaces from large rectilinear scalar fields by tracing rays through the volume and performing analytic intersections, thereby avoiding the explicit generation of polygonal surface meshes (such as Marching Cubes) [S2, unofficial]. It distinguishes itself from sibling methods like [Neubauer Iso-surface Ray Casting](7024-neubauer-iso-surface-ray-casting.md) by computing the exact intersection point analytically within each voxel rather than extracting line segments and testing for occlusion, and from [Bézier Clipping for Metaball Ray Casting](9481-b-zier-clipping-for-metaball-ray-casting.md) by targeting rectilinear grid data rather than implicit metaball fields [S2, unofficial].

## How it works
**Inputs:** A rectilinear scalar field $\rho$ with even grid point spacing, an isovalue $\rho_{\text{iso}}$, and a set of camera rays defined by origin $\vec{a}$ and direction $\vec{b}$ [S2, unofficial].
**Outputs:** The color of the first isosurface intersection for each pixel [S2, unofficial].

**Data Structures:**
1. **Volume Data:** Rectilinear array of scalar values [S2, unofficial].
2. **Bricks:** The volume is partitioned into 3D tiles ("bricks") to improve cache locality [S2, unofficial]. Brick dimensions are independent of the hierarchy cell sizes [S2, unofficial]. Neither the number of atomic voxels nor the number of bricks needs to be a power of two [S2, unofficial].
3. **Spatial Hierarchy:** A tri-level hierarchy is used to accelerate traversal of empty cells [S2, unofficial].
    * Level 0: Top-level cell covering the entire volume [S2, unofficial].
    * Level 1 & 2: Intermediate macrocells [S2, unofficial].
    * Level 3: Data cells (voxels) [S2, unofficial].
    * Each macrocell stores the minimum and maximum data values of its children [S2, unofficial]. The storage overhead is negligible (< 0.5% of data size) [S2, unofficial].
4. **Work Queue:** A queue of screen-space tiles for dynamic load balancing [S2, unofficial].

**Algorithm Steps:**

1. **Initialization:** Split the screen into tiles of 32 pixels width by 4 pixels height [S2, unofficial]. Add all tiles to a work queue [S2, unofficial].
2. **Tile Processing:** For each tile assigned to a processor:
    a. For each pixel in the tile, construct the ray $\vec{r}(t) = \vec{a} + t\vec{b}$ [S2, unofficial].
    b. **Traversal:** Use the Amanatides and Woo incremental method to traverse the ray through the volume cells [S2, unofficial].
        i. At each step, check the current macrocell's min/max values [S2, unofficial].
        ii. If $\rho_{\text{iso}} \notin [\min, \max]$, skip the macrocell and advance to the next cell in the traversal order [S2, unofficial].
        iii. If $\rho_{\text{iso}} \in [\min, \max]$, descend into the hierarchy or proceed to the specific voxel cell [S2, unofficial].
    c. **Intersection:** When a voxel containing the isosurface is encountered, solve for the intersection parameter $t$ [S2, unofficial]. The density $\rho$ is approximated using trilinear interpolation between the 8 grid points of the voxel [S2, unofficial]. This results in a cubic polynomial in $t$:
        $$ \rho(x_a + tx_b, y_a + ty_b, z_a + tz_b) - \rho_{\text{iso}} = 0 $$
        Solve this cubic polynomial in closed form to find roots $t$ [S2, unofficial].
    d. **Root Selection:**
        i. Discard roots that are not contained within the current cell's parameter range [S2, unofficial].
        ii. If multiple valid roots exist, select the smallest $t$ (closest to the eye) [S2, unofficial].
        iii. If no valid roots exist, the ray misses the isosurface in this cell; continue traversal [S2, unofficial].
    e. **Shading:** Compute the color at the intersection point using the selected $t$ [S2, unofficial].
3. **Load Balancing:** Processors pull tiles from the queue [S2, unofficial]. Initially, large chunks are assigned to reduce contention [S2, unofficial]. As the frame completes, smaller chunks are assigned to balance the load [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def render_tile(tile_coords, volume, hierarchy, isovalue, camera):
    x_start, y_start, width, height = tile_coords
    image_buffer = [[0.0] * width for _ in range(height)]
    
    for y in range(y_start, y_start + height):
        for x in range(x_start, x_start + width):
            ray_origin, ray_direction = camera.get_ray(x, y)
            intersection_t = None
            
            traverser = AmanatidesWooTraverser(ray_origin, ray_direction, volume.grid_spacing)
            current_voxel = traverser.current_voxel
            
            while traverser.t_exit < volume.max_t:
                # Check hierarchy bounds
                cell_min, cell_max = hierarchy.get_bounds(current_voxel)
                if cell_min <= isovalue <= cell_max:
                    # Intersect with voxel
                    voxel_values = volume.get_voxel_values(current_voxel)
                    roots = solve_cubic_trilinear(ray_origin, ray_direction, voxel_values, isovalue)
                    valid_roots = [t for t in roots if traverser.t_enter <= t <= traverser.t_exit]
                    if valid_roots:
                        intersection_t = min(valid_roots)
                        break
                
                traverser.advance()
                current_voxel = traverser.current_voxel
            
            if intersection_t is not None:
                point = [ray_origin[i] + intersection_t * ray_direction[i] for i in range(3)]
                color = shade_intersection(point, ray_direction, volume)
                image_buffer[y - y_start][x - x_start] = color
            else:
                image_buffer[y - y_start][x - x_start] = 0.0
                
    return image_buffer

class AmanatidesWooTraverser:
    def __init__(self, origin, direction, grid_spacing):
        self.origin = origin
        self.direction = direction
        self.grid_spacing = grid_spacing
        self.current_voxel = [int(math.floor(o / grid_spacing)) for o in origin]
        self.step = [1 if d > 0 else -1 for d in direction]
        self.t_delta = [grid_spacing / abs(d) if abs(d) > 1e-9 else float('inf') for d in direction]
        # Distance to the first voxel boundary along each axis
        self.t_max = [
            (self.current_voxel[i] * grid_spacing + (grid_spacing if self.step[i] > 0 else 0) - origin[i]) / direction[i]
            if abs(direction[i]) > 1e-9 else float('inf')
            for i in range(3)
        ]
        self.t_enter = 0.0
        self.t_exit = min(self.t_max)

    def advance(self):
        # Find axis with smallest t_max
        axis = 0
        if self.t_max[1] < self.t_max[axis]: axis = 1
        if self.t_max[2] < self.t_max[axis]: axis = 2
        
        self.t_enter = self.t_exit
        self.current_voxel[axis] += self.step[axis]
        self.t_max[axis] += self.t_delta[axis]
        self.t_exit = min(self.t_max)

def compute_trilinear_coeffs(origin, direction, voxel_values):
    # Standard expansion of trilinear interpolation along a line [G]
    # Returns coefficients [c0, c1, c2, c3] for c3*t^3 + c2*t^2 + c1*t + c0
    dx, dy, dz = direction
    c0 = voxel_values[0]
    c1 = dx*(voxel_values[1]-voxel_values[0]) + dy*(voxel_values[2]-voxel_values[0]) + dz*(voxel_values[4]-voxel_values[0])
    c2 = dx*dy*(voxel_values[0]-voxel_values[1]-voxel_values[2]+voxel_values[3]) + \
         dx*dz*(voxel_values[0]-voxel_values[1]-voxel_values[4]+voxel_values[5]) + \
         dy*dz*(voxel_values[0]-voxel_values[2]-voxel_values[4]+voxel_values[6])
    c3 = dx*dy*dz*(voxel_values[0]-voxel_values[1]-voxel_values[2]+voxel_values[3]-voxel_values[4]+voxel_values[5]+voxel_values[6]-voxel_values[7])
    return [c0, c1, c2, c3]

def solve_cubic_trilinear(origin, direction, voxel_values, isovalue):
    coeffs = compute_trilinear_coeffs(origin, direction, voxel_values)
    return solve_cubic(coeffs[3], coeffs[2], coeffs[1], coeffs[0] - isovalue)

def solve_cubic(a, b, c, d):
    # Cardano's method for real roots [G]
    if abs(a) < 1e-12:
        return solve_quadratic(b, c, d)
    b /= a; c /= a; d /= a
    p = c - b*b/3.0
    q = 2.0*b*b*b/27.0 - b*c/3.0 + d
    D = q*q/4.0 + p*p*p/27.0
    roots = []
    if D > 0:
        u = math.cbrt(-q/2.0 + math.sqrt(D))
        v = math.cbrt(-q/2.0 - math.sqrt(D))
        roots.append(u + v - b/3.0)
    elif D == 0:
        u = math.cbrt(-q/2.0)
        roots.append(2*u - b/3.0)
        roots.append(-u - b/3.0)
    else:
        r = math.sqrt(-p*p*p/27.0)
        theta = math.acos(-q/(2*r))
        roots.append(2*math.sqrt(-p/3.0)*math.cos(theta/3.0) - b/3.0)
        roots.append(2*math.sqrt(-p/3.0)*math.cos((theta+2*math.pi)/3.0) - b/3.0)
        roots.append(2*math.sqrt(-p/3.0)*math.cos((theta+4*math.pi)/3.0) - b/3.0)
    # Return unique real roots sorted ascending
    unique_roots = sorted(list(set([round(r, 9) for r in roots])))
    return [t for t in unique_roots if t >= 0]

def solve_quadratic(a, b, c):
    if abs(a) < 1e-12:
        return [-c/b] if abs(b) > 1e-9 else []
    D = b*b - 4*a*c
    if D < 0: return []
    sqrtD = math.sqrt(D)
    return [(-b + sqrtD)/(2*a), (-b - sqrtD)/(2*a)]

def shade_intersection(point, direction, volume):
    # Compute color at the intersection point [S2, unofficial].
    # Standard practice estimates the surface normal via the gradient of the trilinear interpolation [G].
    # A basic Phong shading model is then applied [G].
    return [0.0, 0.0, 0.0]
```

**Edge Cases and Pitfalls:**
* **Precision:** Solving the cubic polynomial requires careful handling of numerical precision to avoid missing intersections or finding false ones near cell boundaries [S2, unofficial].
* **Multiple Roots:** A ray may intersect the same isosurface multiple times within a single voxel (e.g., a thin structure passing through) [S2, unofficial]. The algorithm must select the smallest $t$ [S2, unofficial].
* **Worst Case Complexity:** If the isosurface is highly complex and fills the volume, the hierarchy provides little benefit, and complexity approaches $O(n)$ [S2, unofficial].

## Operating characteristics
* **Time Complexity:** Average complexity with a three-level hierarchy is $O(\sqrt[3]{n})$, where $n$ is the number of voxels [S2, unofficial]. Worst case is $O(n)$ [S2, unofficial].
* **Memory Complexity:** The hierarchy overhead is negligible (< 0.5% of data size) [S2, unofficial].
* **Performance:** On an SGI Reality Monster (64 CPUs), the Visible Woman dataset (910 MB, 1734 slices, 512x512, 16-bit) achieves 7-15 FPS for skin isosurface ($\rho=600.5$) and 6-15 FPS for bone isosurface ($\rho=1224.5$) [S2, unofficial].
* **Time Distribution:** For skin, traversal takes 55%, intersection 22%, shading 23% [S2, unofficial]. For bone, traversal takes 66%, intersection 21%, shading 13% [S2, unofficial].
* **Scalability:** On 128 processors, efficiency is 91% for View 1 and 80% for View 2 [S2, unofficial]. Efficiency drops for >64 processors due to load imbalance and synchronization overhead [S2, unofficial].
* **Strengths:** Simplicity, scalability on distributed/shared-memory multiprocessors, no need for explicit mesh generation, correct front-to-back compositing order for transparency [S2, unofficial].
* **Limitations:** High intrinsic computational cost compared to optimized ray-tracing methods (e.g., Wald's approach is ~5x faster on similar datasets) [S1, unofficial]. Performance is sensitive to load imbalance in complex views [S2, unofficial].

## Background
The method was introduced by DeMarle et al. in "Interactive Ray Tracing for Isosurface Rendering" [S2, unofficial]. It was designed to render the Visible Woman dataset (CT data from the National Library of Medicine Visible Human Project) interactively on high-end systems [S2, unofficial]. The approach leverages the scalability of brute-force ray tracing when combined with optimizations like bricking and spatial hierarchies [S2, unofficial].

## Sources
[S1] Interactive Volume Rendering Techniques, https://www.scribd.com/document/479714183/Interactive-Volume-Rendering-with-Ray-Tracing, fetched 2026-10-25 (unofficial)
[S2] Interactive Ray Tracing for Isosurface Rendering To appear ..., https://www.ppsloan.org/publications/iso98.pdf, fetched 2026-10-27 (unofficial)
