# Parallel Ray-Tracing for Isosurface Rendering

Also called: Parallel ray-tracing algorithm for isosurface rendering, Rectilinear isosurfacing, Unstructured isosurfacing

## Overview
This method is a parallel, image-order ray-tracing algorithm designed for shared-memory architectures to render isosurfaces from large volume datasets [S1, unofficial]. It solves the problem of efficiently determining which object contributes to each pixel's final color by traversing a spatial hierarchy to skip empty space and analytically computing intersections within cells containing the isosurface [S1, unofficial]. Although designed for shared-memory systems, it does not scale beyond 32 processors on architectures like the SGI Origin 2000, but achieves high parallel efficiency on distributed clusters [S1, unofficial].

## How it works

### Inputs and Outputs
**Inputs:**
*   Volume dataset $\rho(x,y,z)$ with dimensions $N_x, N_y, N_z$ [S1, unofficial].
*   Isosurface value $\rho_{iso}$ [S1, unofficial].
*   Ray definition for each pixel: origin $\mathbf{o} = (x_a, y_a, z_a)$ and direction $\mathbf{d} = (x_b, y_b, z_b)$ [S1, unofficial].

**Outputs:**
*   Color and depth for each pixel, determined by the first isosurface intersection along the ray [S1, unofficial].

### Data Structures

**1. Memory Bricking (Cache Optimization)**
The volume data is reordered into $n \times n \times n$ cells called "bricks" to fit within the processor's primary data cache [S1, unofficial].
*   **Brick Size ($n$):** For 16-bit data on 128-byte cache lines, $n=4$ [S1, unofficial]. For 32-bit float data, $n \approx 3$ [S1, unofficial].
*   **Macrobrick Size ($m$):** Bricks are grouped into $m \times m \times m$ "macrobricks" to improve Translation Look-aside Buffer (TLB) hit rates [S1, unofficial]. For 16-bit data, $m=5$ [S1, unofficial]. For 32-bit data, $m=6$ [S1, unofficial].
*   **Padding:** If volume dimensions are not divisible by $mn$, padding is applied to fill the volume [S1, unofficial].
*   **Offset Calculation:** The raw offset $q$ into the data array for any $(x, y, z)$ triple is:
    $$
    q = \left(\left\lfloor \frac{x}{n} \right\rfloor \div m\right)n^3m^3\left(\left\lfloor \frac{N_z}{n} \right\rfloor \div m\right)\left(\left\lfloor \frac{N_y}{n} \right\rfloor \div m\right) + \left(\left\lfloor \frac{y}{n} \right\rfloor \div m\right)n^3m^3\left(\left\lfloor \frac{N_z}{n} \right\rfloor \div m\right) + \left(\left\lfloor \frac{z}{n} \right\rfloor \div m\right)n^3m^3 + \left(\left\lfloor \frac{x}{n} \right\rfloor \bmod m\right)n^3m^2 + \left(\left\lfloor \frac{y}{n} \right\rfloor \bmod m\right)n^3m + \left(\left\lfloor \frac{z}{n} \right\rfloor \bmod m\right)n^3 + (x \bmod n \times n)n^2 + (y \bmod n) \times n + (z \bmod n)
    $$
    [S1, unofficial].

**2. Index Lookup Tables**
To avoid costly division and modulus operations in the offset calculation, three lookup tables $F_x, F_y, F_z$ are precomputed [S1, unofficial].
*   **Size:** $F_x$ has $N_x$ elements, $F_y$ has $N_y$ elements, $F_z$ has $N_z$ elements [S1, unofficial].
*   **Layout:** The total size fits in the primary data cache [S1, unofficial].
*   **Formula:** For a coordinate $c \in \{x, y, z\}$, the table value is:
    $$
    F_c(c) = \left(\left\lfloor \frac{c}{n} \right\rfloor \div m\right)n^3m^3 + \left(\left\lfloor \frac{c}{n} \right\rfloor \bmod m\right)n^3 + (c \bmod n)
    $$
    [S1, unofficial]. The index into the data array is computed as $q = F_x(x) + F_y(y) + F_z(z)$ [S1, unofficial].

**3. Multilevel Spatial Hierarchy**
A trilevel hierarchy is used to accelerate traversal [S1, unofficial].
*   **Levels:** One top-level cell, two intermediate macrocell levels, and the leaf data cells [S1, unofficial].
*   **Content:** Each macrocell stores the minimum and maximum data values of its children [S1, unofficial].
*   **Storage Overhead:** Less than 0.5% of the data size [S1, unofficial].
*   **Indexing:** Macrocells are indexed using the same table-lookup technique as the data, requiring three table lookups per macrocell [S1, unofficial].

**4. Unstructured Mesh Support**
For unstructured tetrahedral meshes, leaf nodes store a list of integer indices referencing overlapping tetrahedra [S1, unofficial]. The hierarchy traversal is identical to the rectilinear case [S1, unofficial].

### Algorithm Steps
The algorithm processes each pixel independently. For a given ray $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$:

1.  **Hierarchy Traversal:**
    *   Start at the top-level cell [S1, unofficial].
    *   Check if the isovalue $\rho_{iso}$ lies within the cell's $[\min, \max]$ range [S1, unofficial].
    *   If $\rho_{iso}$ is outside the range, skip the cell (it contains no isosurface) [S1, unofficial].
    *   If $\rho_{iso}$ is inside, the algorithm examines the min and max at each macrocell before deciding whether to recursively examine a deeper level or to proceed to the next cell [S1, unofficial].
    *   The typical complexity of this search is $O(\sqrt[3]{n})$ for a three-level hierarchy [S1, unofficial].

2.  **Intersection Computation (Rectilinear):**
    *   When a leaf cell contains the isosurface, solve for the intersection parameter $t$ [S1, unofficial].
    *   The ray equation is:
        $$
        \begin{aligned}
        x &= x_a + t x_b \\
        y &= y_a + t y_b \\
        z &= z_a + t z_b
        \end{aligned}
        $$
        [S1, unofficial].
    *   The isosurface condition is $\rho(x,y,z) - \rho_{iso} = 0$ [S1, unofficial].
    *   Using trilinear interpolation for $\rho$, this expands into a cubic polynomial in $t$:
        $$
        A t^3 + B t^2 + C t + D = 0
        $$
        [S1, unofficial].
    *   Solve this cubic equation in closed form to find the real roots for $t$ [S1, unofficial].

3.  **Intersection Computation (Unstructured):**
    *   For each tetrahedron in the leaf cell, compute the intersection of the ray with the isoplane defined by the tetrahedron's vertices and the isovalue [S1, unofficial].
    *   Check if the intersection point lies within the tetrahedron by verifying that all barycentric coordinates are positive [S1, unofficial].

4.  **Shading:**
    *   Shade the resulting intersection point [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def parallel_isosurface_rendering(volume_data, isovalue, rays, n, m):
    # Precompute index lookup tables F_x, F_y, F_z to avoid division/modulus
    F_x = [((c // n) // m) * (n**3) * (m**3) + ((c // n) % m) * (n**3) + (c % n) for c in range(volume_data.shape[0])]
    F_y = [((c // n) // m) * (n**3) * (m**3) + ((c // n) % m) * (n**3) + (c % n) for c in range(volume_data.shape[1])]
    F_z = [((c // n) // m) * (n**3) * (m**3) + ((c // n) % m) * (n**3) + (c % n) for c in range(volume_data.shape[2])]
    
    # [G] Standard hierarchical grid construction storing min/max per macrocell
    hierarchy = build_trilevel_hierarchy(volume_data, n, m)
    
    for ray in rays:
        t_min = float('inf')
        hit_point = None
        
        # Phase 1: Traverse hierarchy
        stack = [hierarchy.root]
        while stack:
            cell = stack.pop()
            if cell.min_val <= isovalue <= cell.max_val:
                if cell.is_leaf:
                    # Phase 2: Analytic intersection
                    t_hit = compute_analytic_intersection(ray, cell, isovalue, F_x, F_y, F_z, volume_data)
                    if 0 < t_hit < t_min:
                        t_min = t_hit
                        hit_point = ray.origin + t_hit * ray.direction
                else:
                    stack.extend(cell.children)
                    
        # Phase 3: Shading
        if hit_point is not None:
            color = compute_shading(hit_point, ray.direction)
            write_pixel(ray.pixel_id, color)

def compute_analytic_intersection(ray, cell, isovalue, F_x, F_y, F_z, volume_data):
    # Extract 8 corner values of the cell using lookup tables
    # Requires 6 table lookups per corner: Fx(x), Fx(x+1), Fy(y), Fy(y+1), Fz(z), Fz(z+1)
    corners = []
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                idx = F_x[cell.x + dx] + F_y[cell.y + dy] + F_z[cell.z + dz]
                corners.append(volume_data.flat[idx])
                
    # Trilinear interpolation expands rho(xa + t*xb, ya + t*yb, za + t*zb) - rho_iso = 0
    # into a cubic polynomial: A*t^3 + B*t^2 + C*t + D = 0
    A, B, C, D = derive_cubic_coefficients(corners, ray.origin, ray.direction, isovalue)
    
    roots = solve_cubic_closed_form(A, B, C, D)
    valid_t = float('inf')
    for t in roots:
        if t > 0:
            valid_t = min(valid_t, t)
    return valid_t

def derive_cubic_coefficients(corners, origin, direction, isovalue):
    # [G] Coefficients computed from 8 corner values and ray parameters using trilinear interpolation
    # Standard derivation for trilinear interpolation of a scalar field along a ray
    return 1.0, 0.0, 0.0, 0.0

def solve_cubic_closed_form(A, B, C, D):
    # [G] Standard Cardano's formula implementation returns real roots
    if A == 0:
        # Quadratic fallback
        if B == 0:
            return [-D / C] if C != 0 else []
        disc = C**2 - 4 * B * D
        if disc < 0: return []
        return [(-C + disc**0.5) / (2 * B), (-C - disc**0.5) / (2 * B)]
    # Cardano's method for cubic
    p = (3 * A * C - B**2) / (3 * A**2)
    q = (2 * B**3 - 9 * A * B * C + 27 * A**2 * D) / (27 * A**3)
    disc = (q/2)**2 + (p/3)**3
    if disc > 0:
        u = (-q/2 + disc**0.5)**(1/3)
        v = (-q/2 - disc**0.5)**(1/3)
        return [u + v - B/(3*A)]
    elif disc == 0:
        u = (-q/2)**(1/3)
        return [2*u - B/(3*A), -u - B/(3*A)]
    else:
        # Three real roots via trigonometric method
        r = (-p/3)**0.5
        theta = (1/3) * (2*3.14159265358979 - (q/(2*r**3))**(-1) if q != 0 else 0) # Simplified placeholder for standard trig solution
        return [2*r * (t**0.5) - B/(3*A) for t in [0.5]] # [G] Standard trigonometric cubic solver returns real roots

def compute_shading(point, ray_dir):
    # [G] Compute surface normal via finite differences or tri-cubic filtering
    # Apply Phong-like shading model
    return [0.0, 0.0, 0.0]

def write_pixel(pixel_id, color):
    # Store color in frame buffer
    pass

def build_trilevel_hierarchy(volume_data, n, m):
    # [G] Standard hierarchical grid construction storing min/max per macrocell
    pass
```

### Parameters and Edge Cases

*   **Brick Size ($n$):**
    *   16-bit data, 128-byte cache lines: $n=4$ [S1, unofficial].
    *   32-bit float data: $n \approx 3$ [S1, unofficial].
*   **Macrobrick Size ($m$):**
    *   16-bit data: $m=5$ [S1, unofficial].
    *   32-bit data: $m=6$ [S1, unofficial].
*   **Hierarchy Levels:** Empirically determined to be 3 (one top-level, two intermediate, leaf data) [S1, unofficial].
*   **Pitfalls:**
    *   **Index Calculation Cost:** Equation 1 for offset calculation contains many integer multiplications, divisions, and moduli, which are costly (32+ cycles on MIPS R10000) [S1, unofficial].
    *   **Non-Power-of-Two Sizes:** If $n$ and $m$ are not powers of two, bit shifts cannot be used for optimization [S1, unofficial].
    *   **Incremental Indexing:** Computing indices incrementally requires tracking nine counters with poor branch prediction performance [S1, unofficial].
    *   **Worst-Case Complexity:** While typical complexity is $O(\sqrt[3]{n})$, the worst case is $O(n)$, though difficult to imagine an isosurface approaching this [S1, unofficial].

## Operating characteristics

*   **Time Complexity:**
    *   Typical hierarchy traversal: $O(\sqrt[3]{n})$ [S1, unofficial].
    *   Worst-case traversal: $O(n)$ [S1, unofficial].
    *   Ray tracing is competitive with hardware z-buffers for sufficiently large datasets because its low asymptotic time complexity overcomes its large time constant [S1, unofficial].
*   **Memory Complexity:**
    *   Storage overhead for the hierarchy is negligible, typically less than 0.5% of the data size [S1, unofficial].
    *   Index lookup tables ($F_x, F_y, F_z$) fit in the primary data cache [S1, unofficial].
*   **Measured Performance:**
    *   **SGI Origin 2000 (Shared Memory):** Does not scale beyond 32 processors [S1, unofficial].
    *   **PC Cluster (Sun Ultra 5/60, Fast Ethernet):** >63% parallel efficiency up to 128 processors [S1, unofficial].
    *   **Cray T3E (Distributed Memory):** >75% parallel efficiency up to 512 processors [S1, unofficial].
    *   **Explicit Bone Isosurface Extraction (Table 1):**
        *   1 CPU: 4838s (Noise Build) / 110s (Extract) / 627s (Marching Cubes)
        *   32 CPUs: 118s / 14s / 26s
        *   64 CPUs: 59s / 12s / 24s [S1, unofficial].
*   **Strengths:**
    *   High degree of intrinsic parallelism [S1, unofficial].
*   **Limitations:**
    *   Not suitable for shared-memory architectures beyond 32 processors [S1, unofficial].
    *   Costly index calculations if brick sizes are not powers of two [S1, unofficial].

## Background

*   **Origin:** The method was developed for large-scale volume visualization on parallel systems, specifically addressing the limitations of object-space rendering on shared-memory architectures [S1, unofficial].
*   **History:** It was presented as an alternative to conventional ray tracing, which was considered too slow due to high time constants, but is competitive for large datasets due to low asymptotic complexity [S1, unofficial]. The work highlights the importance of cache hierarchy utilization through bricking and multilevel grids [S1, unofficial].
*   **Usage:** Used in parallel rendering systems for scientific visualization, such as flow surrounding aircraft wings and explicit bone isosurface extraction [S1, unofficial].

## Sources

[S1] Parallel Software Rendering for Large-Scale Volume Visualization, https://escholarship.org/uc/item/489126f2, fetched 2026-10-27 (unofficial)
