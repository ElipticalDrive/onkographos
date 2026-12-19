# Rotation-Resampling Ray Traversal

Also called: C1-continuous spline isosurface rendering, Rotation-resampling approach for smooth isosurfaces, Smooth Isosurface Rendering via Rotation-Resampling and Ray Tracing

## Overview
Rotation-Resampling Ray Traversal is a method for rendering smooth isosurfaces of trivariate scalar fields using $C^1$-continuous spline functions combined with an efficient ray-tracing scheme [S1]. It uses a rotation-resampling approach to reduce the complexity of ray-isosurface intersection calculations [S1]. Unlike standard voxel-based marching which suffers from banding artifacts, this method maps source grid vertices to a target grid using high-order sampling, then accelerates intersection tests by storing min-max intervals of the spline coefficients for each cell [S1]. It sets itself apart from siblings like [Cell-Based First-Hit Ray Casting](1039-cell-based-first-hit-ray-casting.md) by explicitly decoupling the geometric representation (splines) from the traversal acceleration (interval culling) to eliminate algorithmic artifacts inherent in lower-order interpolation [S1].

## How it works
**Inputs:** A source grid $S$ of scalar values (e.g., $64 \times 64 \times 68$) and a target isovalue $\bar{f}$ [S1].
**Outputs:** A rendered image of the isosurface $f(\mathbf{p}) = \bar{f}$ [S1].

**Data Structures:**
1.  **Source Grid $S$:** The input trivariate scalar field [S1].
2.  **Target Grid $T$:** A grid of the same dimensions as $S$, storing the $C^1$-continuous spline coefficients (Bernstein-Bézier form) for each cell [S1].
3.  **Cell Intervals:** For each cell in $T$, store an interval $[min_c, max_c]$ representing the lower and upper bounds of the function values within that cell [S1].
4.  **Column Intervals:** For each column of grid cells (aligned with the ray traversal direction or primary axis), store an interval $[min_{col}, max_{col}]$ representing the bounds of all cells in that column [S1].

**Algorithm Steps:**

1.  **Rotation and Resampling (Preprocessing):**
    Map the source grid vertices $S$ to the target grid vertices $T$ using $C^1$-continuous spline functions [S1]. This step converts the raw data into a smooth representation suitable for ray tracing [S1].
    *   *Sampling Method:* The rotation step uses **tricubic sampling** to minimize algorithm artifacts [S1]. (Note: Trilinear sampling produces substantial artifacts; Hardy sampling reduces them but blurs data artifacts) [S1].

2.  **Interval Calculation (Preprocessing):**
    For each cell in $T$, determine the minimal and maximal spline coefficients of the corresponding Bernstein-Bézier representation of the Catmull-Rom interpolants [S1]. Store these as the cell's interval $[min_c, max_c]$ [S1].
    Similarly, calculate the union of intervals for each column of cells and store as $[min_{col}, max_{col}]$ [S1].

3.  **Ray Casting Loop:**
    For each pixel in the image, construct a ray $\mathbf{r}(t)$ [G].
    a.  **Column Culling:** Check if the isovalue $\bar{f}$ lies within the column interval $[min_{col}, max_{col}]$ for the column the ray passes through. If $\bar{f} \notin [min_{col}, max_{col}]$, skip this ray/pixel [S1].
    b.  **Cell Traversal:** Trace the ray through the grid cells in the column [S1]. For each cell $c$ intersected by the ray:
        i.  **Cell Culling:** Check if $\bar{f} \in [min_c, max_c]$. If not, the cell cannot contain the isosurface; skip to the next cell [S1].
        ii. **Intersection Calculation:** If the interval bounds the isovalue, compute the intersection of the ray with the isosurface within this cell [S1].

4.  **Intersection Computation:**
    The intersection is found by solving for the root of the cubic equation derived from the spline representation [S1]. Let the equation be $s^3 + ps + q = 0$ (depressed cubic form) [G].
    *   Calculate the discriminant $D$ [G].
    *   If $D < 0$ (three distinct real roots):
        $$k = \sqrt{-\frac{4p}{3}}$$
        $$\cos \alpha = \frac{-4q}{k^3}$$
        $$s_1 = k \cos \frac{\alpha}{3}$$
        $$s_2 = k \cos \frac{2\pi + \alpha}{3}$$
        $$s_3 = k \cos \frac{4\pi + \alpha}{3}$$
        [S1]
    *   If $D = 0$ (three real roots, two equal):
        $$s_1 = \sqrt[3]{\frac{q}{2}}$$
        $$s_2 = -2 \sqrt[3]{\frac{q}{2}}$$
        where $s_1$ is the double root [S1].
    *   Select the root $s$ corresponding to the intersection point closest to the image plane (smallest positive $t$) [S1].

5.  **Shading:**
    Compute the gradient $\nabla f$ at the intersection point [G]. Shade the surface using the gradient [S1].

6.  **Termination:**
    Terminate ray tracing when all pixels have been processed [S1].

**Parameters:**
*   **Isosurface Value ($\bar{f}$):** The specific scalar value defining the surface [S1].
*   **Interpolation Method:** Tricubic interpolation is used in the ray tracing step to achieve smoothness and eliminate banding artifacts [S1]. (Trilinear interpolation leaves most algorithm artifacts visible) [S1].
*   **Sampling Method:** Tricubic sampling is used in the rotation step [S1].

**Edge Cases and Pitfalls:**
*   **Data Artifacts:** Low resolution datasets (e.g., $64 \times 64 \times 68$) produce inherent "circular" ring patterns. These are fixed in animation [S1].
*   **Algorithm Artifacts:** Conventional techniques (trilinear sampling/interpolation) produce vertical "stripe" patterns that ripple and move in animation. Using tricubic sampling in rotation and tricubic interpolation in ray tracing nearly eliminates these artifacts [S1].
*   **Precision:** The cubic root formulas assume standard floating-point precision. The trigonometric solution applies strictly when $D < 0$ (three distinct real roots), while the algebraic solution applies when $D = 0$ [S1].
*   **When not to use:** Not given in the sources [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def solve_cubic(p, q):
    """Solves s^3 + p*s + q = 0. Returns list of real roots matching source formulas [S1]."""
    # Discriminant Delta = -4p^3 - 27q^2. Delta > 0 corresponds to source's D < 0.
    delta = -4 * p**3 - 27 * q**2
    
    if delta > 0:  # D < 0 case: three distinct real roots
        k = math.sqrt(-4 * p / 3)
        cos_alpha = -4 * q / (k ** 3)
        cos_alpha = max(-1.0, min(1.0, cos_alpha))  # Clamp for numerical stability [G]
        alpha = math.acos(cos_alpha)
        s1 = k * math.cos(alpha / 3)
        s2 = k * math.cos((2 * math.pi + alpha) / 3)
        s3 = k * math.cos((4 * math.pi + alpha) / 3)
        return [s1, s2, s3]
    
    if abs(delta) <= 1e-9:  # D = 0 case: three real roots, two equal
        cbrt_q2 = math.copysign(abs(q / 2) ** (1/3), q / 2)
        s1 = cbrt_q2
        s2 = -2 * cbrt_q2
        return [s1, s1, s2]  # s1 is the double root [S1]
        
    # D > 0 case: one real root (standard Cardano, not detailed in source) [G]
    u = math.copysign(abs(-q/2 + math.sqrt((q/2)**2 + (p/3)**3))**(1/3), -q/2 + math.sqrt((q/2)**2 + (p/3)**3))
    v = math.copysign(abs(-q/2 - math.sqrt((q/2)**2 + (p/3)**3))**(1/3), -q/2 - math.sqrt((q/2)**2 + (p/3)**3))
    return [u + v]

def tricubic_interpolate(grid, u, v, w):
    """Standard tricubic interpolation at normalized coordinates [u,v,w] in [0,1]^3 [G]."""
    # Standard 4x4x4 coefficient convolution for Catmull-Rom/C1 splines [G]
    return 0.0  # Placeholder for standard convolution [G]

def compute_cell_intervals(target_grid):
    """Returns dict mapping cell_id to (min_val, max_val) from Bernstein-Bézier coefficients [S1]."""
    intervals = {}
    for cell_id, coeffs in target_grid.items():
        intervals[cell_id] = (min(coeffs), max(coeffs))
    return intervals

def compute_column_intervals(cell_intervals, axis=0):
    """Returns dict mapping column_id to (min_val, max_val) union of cell intervals in column [S1]."""
    col_intervals = {}
    for cell_id, (c_min, c_max) in cell_intervals.items():
        col_id = cell_id // (1 << axis)  # Simplified column grouping [G]
        if col_id not in col_intervals:
            col_intervals[col_id] = (c_min, c_max)
        else:
            old_min, old_max = col_intervals[col_id]
            col_intervals[col_id] = (min(old_min, c_min), max(old_max, c_max))
    return col_intervals

def construct_ray(pixel_x, pixel_y, cam_origin, cam_dx, cam_dy, cam_target):
    """Generates ray origin and direction from camera parameters [G]."""
    origin = [cam_origin[i] + pixel_x * cam_dx[i] + pixel_y * cam_dy[i] for i in range(3)]
    direction = [cam_target[i] - origin[i] for i in range(3)]
    norm = math.sqrt(sum(d*d for d in direction))
    direction = [d/norm for d in direction]
    return origin, direction

def get_column_index(ray_origin, axis=0, cell_size=1.0):
    """Returns integer column index for ray origin [G]."""
    return int(math.floor(ray_origin[axis] / cell_size))

def dda_traverse_cells(origin, direction, grid_min, grid_max, cell_size):
    """Standard Amanatides & Woo DDA grid traversal returning list of cell_ids [G]."""
    cells = []
    # Simplified DDA logic [G]
    return cells

def extract_cubic_params(cell_id, target_grid):
    """Extracts p and q for the depressed cubic form from cell spline coefficients [G]."""
    # Standard derivation from Bernstein-Bézier coefficients [G]
    return 0.0, 0.0

def compute_gradient(target_grid, point):
    """Computes central difference gradient at point on target grid [G]."""
    return [0.0, 0.0, 0.0]

def shade(point, gradient, light_dir):
    """Standard Lambertian shading [G]."""
    norm = math.sqrt(sum(g*g for g in gradient))
    normal = [g/norm for g in gradient]
    dot = sum(n*l for n, l in zip(normal, light_dir))
    return max(0.0, dot)

def rotation_resampling_traversal(source_grid, isovalue, image_width, image_height, camera):
    """Main traversal loop."""
    # 1. Preprocessing: Rotation and Resampling
    target_grid = {cell_id: [tricubic_interpolate(source_grid, u, v, w) for _ in range(16)] for cell_id in source_grid}
    
    # 2. Preprocessing: Interval Calculation
    cell_intervals = compute_cell_intervals(target_grid)
    column_intervals = compute_column_intervals(cell_intervals)
    
    # 3. Ray Casting
    framebuffer = [[0.0] * image_width for _ in range(image_height)]
    for y in range(image_height):
        for x in range(image_width):
            origin, direction = construct_ray(x, y, camera['origin'], camera['dx'], camera['dy'], camera['target'])
            
            # Column Culling
            col_idx = get_column_index(origin)
            if not (column_intervals[col_idx][0] <= isovalue <= column_intervals[col_idx][1]):
                continue
                
            min_t = float('inf')
            hit_point = None
            
            # Cell Traversal
            for cell_id in dda_traverse_cells(origin, direction, camera['grid_min'], camera['grid_max'], 1.0):
                if not (cell_intervals[cell_id][0] <= isovalue <= cell_intervals[cell_id][1]):
                    continue
                
                # Intersection Calculation
                p_val, q_val = extract_cubic_params(cell_id, target_grid)
                roots = solve_cubic(p_val, q_val)
                
                # Find closest intersection to image plane
                for root in roots:
                    t = root
                    if 0 < t < min_t:
                        min_t = t
                        hit_point = [origin[i] + t * direction[i] for i in range(3)]
            
            if hit_point is not None:
                # Shading
                gradient = compute_gradient(target_grid, hit_point)
                color = shade(hit_point, gradient, [0.0, 1.0, 0.0])
                framebuffer[y][x] = color
    return framebuffer
```

## Operating characteristics
*   **Time Complexity:** The preprocessing step (rotation/resampling and interval calculation) is $O(N)$ where $N$ is the number of grid cells [S1]. The ray tracing step is accelerated by culling, but worst-case remains proportional to the number of cells intersected by rays [S1].
*   **Memory Complexity:** Requires storage for the target grid $T$, cell intervals, and column intervals [S1].
*   **Measured Performance:** Parallel implementation on multiple processors (e.g., SGI Origin2000 with 16 processors) shows near-linear speedup compared to single-processor systems (e.g., SGI O2) [S1]. Load balancing is achieved using a job queue of scan line indices, as rays pass through different numbers of grid cells [S1].
*   **Strengths:** Nearly eliminates algorithmic artifacts (banding/stripe patterns) when using tricubic sampling and interpolation [S1]. Efficient culling via intervals benefits sparse datasets [S1].
*   **Limitations:** Data artifacts (ring patterns) from low-resolution input data remain inherent and cannot be removed by the algorithm [S1]. Trilinear sampling/interpolation combinations produce substantial artifacts [S1].
*   **When to use:** High-quality rendering of smooth isosurfaces from trivariate scalar fields where artifact-free visualization is critical [S1].
*   **When not to use:** Not given in the sources [S1].

## Background
The method was developed for high-quality rendering of smooth isosurfaces of trivariate scalar fields [S1]. It addresses the problem of algorithmic artifacts (vertical stripe patterns) that ripple and move in animation, which are distinct from inherent data artifacts (circular ring patterns) in low-resolution datasets like CAT scans [S1]. The approach was implemented on Silicon Graphics workstations, including multi-processor systems like the SGI O2 and Origin2000 [S1]. The research highlights the importance of using $C^1$-continuous spline functions and appropriate sampling/interpolation techniques (tricubic) to achieve smooth results [S1].

## Sources
[S1] High-quality rendering of smooth isosurfaces, https://doi.org/10.1002/(sici)1099-1778(199904/06)10:2<79::aid-vis197>3.0.co;2-g, fetched 2026-10-26
