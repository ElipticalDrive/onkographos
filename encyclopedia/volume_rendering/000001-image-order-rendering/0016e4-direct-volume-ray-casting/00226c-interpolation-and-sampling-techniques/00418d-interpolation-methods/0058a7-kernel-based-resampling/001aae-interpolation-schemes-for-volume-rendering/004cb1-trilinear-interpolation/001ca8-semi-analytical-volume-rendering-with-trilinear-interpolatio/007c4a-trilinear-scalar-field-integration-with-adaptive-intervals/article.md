# Trilinear Scalar Field Integration with Adaptive Intervals

Also called: Accurate hexahedral volume rendering, Hexaours

## Overview
Trilinear Scalar Field Integration with Adaptive Intervals (Hexaours) is a volume rendering method for unstructured hexahedral meshes that accurately evaluates the ray integral by solving for roots of the trilinear scalar field function along the ray [S1]. It sets itself apart from subdivision-based methods (like TetraHARC) by avoiding geometric tessellation, instead using the analytical properties of the trilinear polynomial to define adaptive integration intervals bounded by extrema and isovalue crossings [S1]. This approach offers higher visual fidelity (PSNR/SSIM) and significantly lower memory consumption, at the cost of requiring double-precision arithmetic for numerical stability [S1].

## How it works
**Inputs:** Ray origin $\mathbf{o}$ and direction $\mathbf{d}$; Hexahedral mesh data (cell coefficients, adjacency, face planes); Transfer function [S1].
**Outputs:** Accumulated color and opacity for the pixel [S1].

**Data Structures:**
Each hexahedral cell stores 62 values (248 bytes at 4 bytes/value) in 1D textures [S1]:
1. **8 Trilinear Coefficients ($c_0 \dots c_7$):** Define the scalar field $f(x,y,z)$ within the cell [S1].
2. **6 Adjacency Values ($adj_0 \dots adj_5$):** Neighbor cell IDs for traversal [S1].
3. **12 Plane Equations:** Representing the 2 triangles per face (4 faces $\times$ 2 triangles $\times$ 3 coefficients per plane). Used for ray-cell intersection [S1].

**Method Steps:**

1. **Ray Traversal Initialization:** Render the external volume boundary to a texture storing cell IDs [S1]. Fetch this texture to start mesh traversal [S1]. Traverse the mesh until the ray exits [S1]. In models with holes, re-enter at the boundary on each peel, accumulating color/opacity from previous peels [S1].
2. **Cell Intersection:** For the current cell, compute the entry point $t_{front}$ and exit point $t_{back}$ of the ray [S1]. Subdivide each quadrilateral face into two triangles [S1]. Compute the distance between the eye and each triangle plane [S1]. Use a simple ray-plane intersection algorithm to find the intersection with the 12 planes [S1]. More accurate methods (ray-bilinear patch, Plücker space) were tested but discarded due to poor performance in implementation [S1].
3. **Extrema Calculation:** The scalar field variation along the ray is a cubic polynomial $f(t)$ (derived from trilinear interpolation) [S1]. Calculate the derivative $f'(t)$, a quadratic polynomial [S1]. Solve $f'(t) = 0$ to find two extrema values $t_{min}$ and $t_{max}$ [S1]. Define $t_{near} = \min(t_{min}, t_{max})$ and $t_{far} = \max(t_{min}, t_{max})$ [S1]. Clamp $t_{near}$ and $t_{far}$ to the interval $[t_{front}, t_{back}]$ [S1].
4. **Interval Definition:** Define monotonic integration intervals within the cell: $[t_{front}, t_{near}]$, $[t_{near}, t_{far}]$, and $[t_{far}, t_{back}]$ [S1]. Each interval is monotonic and contains at most one root of $f(t)$ [S1].
5. **Isovalue Crossing Detection (Control Points):** For each interval $[t_i, t_{i+1}]$ with scalar values $s_i = f(t_i)$ and $s_{i+1} = f(t_{i+1})$: Use a 2D texture (proposed by Rottger et al. [4]) to determine if an isovalue (control point) exists between $s_i$ and $s_{i+1}$ [S1]. The texture returns the first control point scalar $s_{cp}$ such that $s_i < s_{cp} < s_{i+1}$ or $s_{i+1} < s_{cp} < s_i$ [S1]. If no control point exists, the integration interval remains $[t_i, t_{i+1}]$ [S1].
6. **Root Finding:** If a control point $s_{cp}$ exists: Solve $f(t_{cp}) = s_{cp}$ for $t_{cp}$ using the Newton-Raphson method [S1]. Use the average ray length between interval limits $\frac{t_i + t_{i+1}}{2}$ as the initial guess [S1]. Double precision is required for this computation to avoid numerical inaccuracy; single precision yields inaccurate results [S1].
7. **Integration:** Accumulate color and opacity by integrating over each identified sub-interval $[t_i, t_{cp}]$ or $[t_i, t_{i+1}]$ using the transfer function [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_ray(ray_origin, ray_direction, mesh_data, boundary_texture):
    color = (0.0, 0.0, 0.0, 0.0)
    cell_id = boundary_texture.fetch(ray_origin, ray_direction)

    while color[3] < 1.0 and cell_id is not None:
        cell = mesh_data[cell_id]
        
        # Intersect ray with current cell faces (12 planes)
        t_back, next_cell_id = intersect_ray_faces(ray_origin, ray_direction, cell.planes)
        
        # Scalar field f(t) along ray is a cubic polynomial derived from trilinear interpolation
        def f(t):
            x, y, z = ray_origin[0] + t * ray_direction[0], ray_origin[1] + t * ray_direction[1], ray_origin[2] + t * ray_direction[2]
            return (cell.c0 + cell.c1*x + cell.c2*y + cell.c3*z +
                    cell.c4*x*y + cell.c5*x*z + cell.c6*y*z + cell.c7*x*y*z)

        # Derivative f'(t) is quadratic: A*t^2 + B*t + C = 0
        A = (cell.c4*ray_direction[0]*ray_direction[1] + cell.c5*ray_direction[0]*ray_direction[2] +
             cell.c6*ray_direction[1]*ray_direction[2] + cell.c7*ray_direction[0]*ray_direction[1]*ray_direction[2])
        B = (cell.c1*ray_direction[0] + cell.c2*ray_direction[1] + cell.c3*ray_direction[2] +
             cell.c4*(ray_origin[1]*ray_direction[0] + ray_origin[0]*ray_direction[1]) +
             cell.c5*(ray_origin[2]*ray_direction[0] + ray_origin[0]*ray_direction[2]) +
             cell.c6*(ray_origin[2]*ray_direction[1] + ray_origin[1]*ray_direction[2]) +
             cell.c7*(ray_origin[1]*ray_origin[2]*ray_direction[0] + ray_origin[0]*ray_origin[2]*ray_direction[1] + ray_origin[0]*ray_origin[1]*ray_direction[2]))
        C = (cell.c1*ray_origin[0] + cell.c2*ray_origin[1] + cell.c3*ray_origin[2] +
             cell.c4*ray_origin[0]*ray_origin[1] + cell.c5*ray_origin[0]*ray_origin[2] +
             cell.c6*ray_origin[1]*ray_origin[2] + cell.c7*ray_origin[0]*ray_origin[1]*ray_origin[2])

        # Solve quadratic for extrema
        discriminant = B*B - 4*A*C
        if discriminant < 0:
            t_min, t_max = float('inf'), float('-inf')
        else:
            sqrt_d = math.sqrt(discriminant)
            t_min = (-B - sqrt_d) / (2*A)
            t_max = (-B + sqrt_d) / (2*A)

        t_front = 0.0
        t_min = max(t_front, min(t_min, t_back))
        t_max = max(t_front, min(t_max, t_back))

        t_near = min(t_min, t_max)
        t_far = max(t_min, t_max)

        # Monotonic intervals
        t_intervals = [t_front, t_near, t_far, t_back]
        i = 0
        while i < 3:
            t_start = t_intervals[i]
            t_end = t_intervals[i+1]
            s_start = f(t_start)
            s_end = f(t_end)

            # Check for isovalue crossing using 2D texture lookup
            s_cp = check_isovalue_texture(s_start, s_end)

            if s_cp is not None:
                # Newton-Raphson to find t_cp where f(t_cp) = s_cp
                t_guess = (t_start + t_end) / 2.0
                t_cp = newton_raphson(f, s_cp, t_guess)
                color = integrate_interval(color, t_start, s_start, t_cp, s_cp)
                t_intervals[i] = t_cp
                s_start = s_cp
            else:
                t_cp = t_end
                color = integrate_interval(color, t_start, s_start, t_cp, s_end)
                t_intervals[i] = t_end

            if t_intervals[i] >= t_intervals[i+1]:
                i += 1

        cell_id = next_cell_id
        ray_origin = ray_origin + t_back * ray_direction

    return color

# Helper definitions (standard operations)
def intersect_ray_faces(origin, direction, planes):
    # Returns (t_back, next_cell_id) using simple ray-plane intersection on 12 planes
    pass

def check_isovalue_texture(s0, s1):
    # Returns scalar s_cp if an isovalue exists between s0 and s1, else None
    pass

def newton_raphson(f, target, guess):
    # Iteratively solves f(t) = target using guess as initial value
    pass

def integrate_interval(color, t0, s0, t1, s1):
    # Accumulates color/opacity over [t0, t1] using transfer function
    pass
```

**Isosurface Normals (Extension):**
If rendering isosurfaces, the surface normal $\vec{n}$ is the gradient of the scalar field $\nabla f(x,y,z)$ [S1]:
$$ \vec{n} = \begin{bmatrix} c_1 + c_4 y + c_6 z + c_7 y z \\ c_2 + c_4 x + c_5 z + c_7 x z \\ c_3 + c_5 x + c_6 y + c_7 x y \end{bmatrix} $$
where $(x,y,z)$ is the intersection point given by the ray equation at $t_{cp}$ [S1].

## Operating characteristics
*   **Memory:** 248 bytes per cell (62 values $\times$ 4 bytes). This is 2.2x smaller than subdivision schemes (e.g., Weiler et al. requires 380-456 bytes per cell) [S1].
*   **Performance:** On Intel Core 2 Duo 2.8 GHz, GeForce 460 GTX, 800x800 resolution, Hexaours is ~15% slower than TetraHARC (subdivision) [S1].
*   **Precision:** Double precision is required for part of the integration computation (specifically root finding) to avoid numerical inaccuracy [S1]. If single precision were used, performance would improve by 15–20% over the subdivision scheme, but it introduces numerical inaccuracy [S1].
*   **Quality:** 
    *   **Fuel Model:** PSNR 55.65, SSIM 99.9% (vs. TetraHARC PSNR 42.51, SSIM 98.8%) [S1].
    *   **Bucky Model:** PSNR 58.79, SSIM 99.9% (vs. TetraHARC PSNR 42.10, SSIM 97.9%) [S1].
    *   Reference: Hexaconst (constant steps) [S1].
*   **Strengths:** High accuracy for polynomial-approximable fields; low memory footprint; handles unstructured hexahedral meshes without tessellation [S1].
*   **Limitations:** Requires double precision for stability; ray-plane intersection for cell entry/exit is an approximation (more accurate methods tested but rejected for performance) [S1].

## Background
*   **Origin:** Proposed by F. Miranda et al. in "Accurate volume rendering of unstructured hexahedral meshes" [S1].
*   **Development:** Builds on the semi-analytical integration of trilinear fields. It extends the work of Rottger et al. [4] (tetrahedral cell-projection) and Weiler et al. [16] (ray-casting with depth-peeling for holes) [S1].
*   **Usage:** Used for accurate visualization of unstructured hexahedral meshes, particularly where geometric subdivision is too memory-intensive or where high fidelity is required [S1].

## Sources
[S1] Accurate volume rendering of unstructured hexahedral meshes, https://fmiranda.me/publications/pdfs/vv-accurate.pdf, fetched 2026-11-02
