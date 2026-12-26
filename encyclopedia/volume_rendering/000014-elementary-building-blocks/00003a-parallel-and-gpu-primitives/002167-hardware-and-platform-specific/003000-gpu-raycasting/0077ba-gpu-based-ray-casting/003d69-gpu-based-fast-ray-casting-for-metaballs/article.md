# GPU-based Fast Ray Casting for Metaballs

Also called: Metaball Rendering, Metaball Surface Rendering, Metaballs / Blobby Rendering, Nishita and Nakamae's Algorithm, Ray-Metaball Intersection, Real-Time Metaball Ray Casting, メタボール／ブロッビレンダリング

## Overview
A GPU-based ray casting method that renders metaballs by directly evaluating the isosurface in a per-pixel manner, avoiding polygonization and expensive precomputation or acceleration structures [S1]. It differs from [Iso-Surface Ray-Casting](7855-iso-surface-ray-casting.md) and [GPU Isosurface Raycasting of FCC Datasets](4085-gpu-isosurface-raycasting-of-fcc-datasets.md) by handling particle-based density fields with finite support using depth peeling to extract contributing metaballs and Bézier Clipping to solve the resulting polynomial equations [S1].

## How it works
**Inputs:**
- $N$ metaballs, each defined by center $\mathbf{p}_i$, density coefficient $q_i$, and effective radius $R_i$ [S1].
- Threshold $T$ [S1].
- Viewing rays for each pixel [S1].

**Outputs:**
- Color and normal for the isosurface closest to the viewpoint at each pixel [S1].

**Data Structures:**
- **ID List:** A fixed-size list storing metaball IDs and their corresponding ray parameters $t$ (distance from viewpoint) [S1]. The list is sorted by $t$ [S1]. The maximum capacity is $K = 4 \times N_{buf} - 2$, where $N_{buf}$ is the number of depth peeling buffers [S1]. In experiments, $K=14$ was used [S1].
- **Depth Peeling Buffers:** Textures storing ray parameters $t$ and metaball IDs for parallel extraction of intersections from front to back [S1].

**Density Function:**
The density function $f_i$ for metaball $i$ is a function of $r = \|\mathbf{x} - \mathbf{p}_i\|$ and monotonically decreases as $r$ increases [S1]. It has finite support $R_i$, such that $f_i(r) = 0$ for $r \ge R_i$ [S1]. The method handles quartic and degree-six polynomials [S1].

The isosurface is defined by:
$$ f(\mathbf{x}) = \sum_{i=0}^{N-1} q_i f_i(\|\mathbf{x} - \mathbf{p}_i\|) - T = 0 $$
The normal vector at $\mathbf{x}$ is derived from $-\nabla f(\mathbf{x})$ [S1].

**Algorithm Steps:**

1.  **Render Effective Spheres (Depth Peeling):**
    Render the effective spheres (spheres centered at $\mathbf{p}_i$ with radius $R_i$) using depth peeling to find ray-sphere intersections from front to back [S1].
    -   In the vertex shader, specify the rectangular region tightly fitting the perspective-projected sphere [S1].
    -   In the fragment shader, perform a ray-sphere intersection test [S1]. Discard fragments with no intersection [S1].
    -   Store the intersection parameter $t$ and metaball ID in the depth peeling buffers [S1]. Discard fragments if their $t$ is less than previously stored values for that pixel [S1].
    -   Repeat for $k$ iterations to find the $k$-th intersection [S1].

2.  **Maintain ID List:**
    For each pixel, maintain the ID list [S1]. When a new intersection $(t_k, B_k)$ arrives from depth peeling:
    -   Insert $B_k$ into the ID list [S1].
    -   The interval for the isosurface test is $[t_{k-1}, t_k]$ (where $t_0$ is the viewpoint or previous intersection) [S1].
    -   If the ID list exceeds capacity $K$, treat the ray-sphere intersection as a ray-isosurface intersection to avoid holes [S1].
    -   When multiple spheres intersect at the same point, compare ray parameters and return only one ID [S1]. Checking for duplicate IDs in the list drastically increases depth peeling cost [S1]. In 32-bit floating point computations, omitting this check produces no visible artifacts [S1].

3.  **Ray-Isosurface Test (Bézier Clipping):**
    For the interval $[t_{k-1}, t_k]$, perform a ray-isosurface test using Bézier Clipping [S1].
    -   **Single Case:** If only one effective sphere intersects the ray in the interval, perform a ray-sphere intersection test [S1]. The radius can be precomputed [S1].
    -   **Multiple Case:** If two or more effective spheres intersect, construct an equation in Bézier form and solve using Bézier Clipping [S1].
        -   A degree-$M$ Bézier curve is $\mathbf{D}(u) = (u, d(u)) = \sum_{i=0}^M \mathbf{D}_i \mathbf{B}_i^M(u)$, where $\mathbf{B}_i^M(u) = \binom{M}{i} u^i (1-u)^{M-i}$ and $\mathbf{D}_i = (i/M, d_i)$ [S1].
        -   Iteratively clip the curve in $[u_{min}, u_{max}]$ using de Casteljau's algorithm, where $u_{min}$ and $u_{max}$ are where the convex hull intersects the $u$-axis [S1].
        -   Converge to the root of $d(u)=0$ [S1]. If the range does not converge past a threshold, split the curve and recurse [S1].
        -   Mitigate root misdetection when the convex hull barely intersects the axis by slightly increasing the clipping range [S1].

4.  **Repeat:**
    Repeat steps 2 and 3 until the isosurface is found or no intersection is available [S1].

5.  **Shade:**
    Evaluate and shade the isosurface closest to the viewpoint at every pixel [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def render_metaballs(metaballs, camera, width, height, max_peel_iters):
    # Per-pixel state: stores (t, id) pairs sorted by t [S1]
    id_lists = [[[] for _ in range(width)] for _ in range(height)]
    found = [[False] * width for _ in range(height)]
    colors = [[None] * width for _ in range(height)]

    for k in range(1, max_peel_iters + 1):
        # Depth peeling pass: extract k-th closest ray-sphere intersection per pixel [S1]
        intersections = depth_peeling_pass(metaballs, camera, width, height, k)

        for y in range(height):
            for x in range(width):
                if found[y][x]:
                    continue

                t_curr, id_curr = intersections[y][x]
                if t_curr is None:
                    continue

                # Update ID list [S1]
                id_lists[y][x].append((t_curr, id_curr))

                # Handle capacity limit K = 4*Nbuf - 2 [S1]
                K = 14 # Experimentally determined value [S1]
                if len(id_lists[y][x]) > K:
                    # Fallback: treat ray-sphere intersection as ray-isosurface intersection [S1]
                    pass

                # Ray-isosurface test in interval [t_prev, t_curr] [S1]
                t_prev = 0.0 if k == 1 else id_lists[y][x][-2][0]
                if len(id_lists[y][x]) == 1:
                    # Single Case: ray-sphere intersection test [S1]
                    t_intersect = ray_sphere_intersection(camera.ray(x, y), metaballs[id_curr])
                    if t_prev < t_intersect < t_curr:
                        found[y][x] = True
                        colors[y][x] = shade_surface(camera.ray(x, y), t_intersect)
                else:
                    # Multiple Case: Bézier Clipping [S1]
                    bezier_curve = construct_bezier_form(id_lists[y][x], camera.ray(x, y), t_prev, t_curr)
                    t_root = bezier_clipping(bezier_curve)
                    if t_root is not None and t_prev < t_root < t_curr:
                        found[y][x] = True
                        colors[y][x] = shade_surface(camera.ray(x, y), t_root)

    return colors

def ray_sphere_intersection(ray_origin, ray_dir, sphere_center, sphere_radius):
    # Standard analytical ray-sphere intersection [G]
    oc = [ray_origin[i] - sphere_center[i] for i in range(3)]
    a = sum(d*d for d in ray_dir)
    b = 2.0 * sum(oc[i]*ray_dir[i] for i in range(3))
    c = sum(oc[i]*oc[i] for i in range(3)) - sphere_radius*sphere_radius
    disc = b*b - 4*a*c
    if disc < 0: return None
    t = (-b - math.sqrt(disc)) / (2*a)
    return t if t > 1e-6 else None

def construct_bezier_form(id_list, ray_origin, ray_dir, t_start, t_end):
    # Converts the polynomial density sum f(t) = sum q_i f_i(||ray_origin + t*ray_dir - p_i||) - T
    # into Bernstein control points D_i for degree M [S1]
    # Returns list of control points D_i = (i/M, d_i)
    return [(i/len(id_list), 0.0) for i in range(len(id_list)+1)] # Polynomial-to-Bernstein conversion [G]

def bezier_clipping(bezier_curve):
    # Iteratively clips the Bézier curve in [u_min, u_max] using de Casteljau's algorithm [S1]
    # Splits curve if range does not converge past threshold [S1]
    # Slightly increases clipping range to mitigate root misdetection [S1]
    # Returns root u, or None
    return None # Standard root-finding via de Casteljau subdivision [G]

def shade_surface(ray_origin, ray_dir, t):
    # Evaluates normal n = -∇f(x) at x = ray_origin + t*ray_dir [S1]
    # Computes color using standard lighting model [G]
    return (0.5, 0.5, 0.5) # Placeholder for shading computation [G]
```

## Subtopics

### [Real-Time Metaball Ray Casting with Fragment Lists](9945-real-time-metaball-ray-casting-with-fragment-lists.md)
A real-time ray casting method for rendering particle-based medium representations (metaballs) that builds per-pixel lists of relevant metaballs, incrementally constructs a piecewise polynomial approximation of summed densities along rays, and finds intersections with the isosurface. It replaces the multipass depth peeling used in [GPU-based Fast Ray Casting for Metaballs](9502-gpu-based-fast-ray-casting-for-metaballs.md) with single-pass fragment list gathering, allowing robust handling of local extremities of depth complexity and scaling to millions of particles.

### Metaball Culling via Occlusion Queries
Reduces the number of rendered metaballs by culling effective spheres hidden from the viewpoint by 'kernel spheres' (spheres making up the isosurface) [S1]. Render the kernel spheres and save the ray parameters to a texture [S1]. Disable writes to the depth buffer [S1]. Render the effective spheres, using the occlusion query to determine which effective spheres were drawn [S1]. Cull the effective spheres that were not rendered in the above test [S1]. This culling can reduce the number of metaballs to be rendered to 10-20% in dense groups [S1].

### Ray-Isosurface Test Special Case Handling
Procedural rules for handling degenerate or dense ray-metaball intersections during depth peeling to prevent duplicate IDs, holes, or occlusion errors [S1]. When multiple effective spheres intersect the viewing ray at the same point, compare ray parameters and return only one metaball ID [S1]. Check if the ID is already stored in the list; discard fragments containing that ID if present [S1]. When dense groups exceed the ID list upper limit $K = 4 \times N_{buf} - 2$, the standard intersection test fails and causes holes [S1]. Fallback: treat the ray-sphere intersection as a ray-isosurface intersection [S1]. When the viewing ray intersects the isosurface only after crossing other metaballs, repeat depth peeling until termination to keep the isosurface visible, provided $K$ is not exceeded [S1]. $K=14$ was used in experiments with no visual artifacts [S1]. Checking for duplicate IDs in the list drastically increases depth peeling cost [S1]. In 32-bit floating point computations, omitting this check produces no visible artifacts [S1].

### Depth Peeling for Ray-Sphere Intersection
A technique to obtain ray-sphere intersections in parallel from front to back by drawing effective spheres and storing IDs and ray parameters into a texture, discarding fragments whose parameters are less than previous ones [S1].

### Real-Time Metaball Ray Casting
A rendering method that treats particles as metaballs, producing realistic results with sufficient particle counts [S2]. Low particle counts cause bumpy artifacts; using a big metaball radius reduces bumps but results in very thick surfaces [S2]. The support radius of metaballs must be chosen carefully; otherwise, bumpy artifacts appear [S2]. Employing a big support radius alleviates bumpy problems but may result in too thick fluid volume [S2]. Does not require space subdivision, unlike the Marching Cubes algorithm whose quality depends on subdivision grid size [S2]. Has a performance advantage over Marching Cubes because its complexity depends only on fluid surface area, not fluid volume [S2]. Produces better results than point-based rendering (2D splats) because point-based methods require unstable normal vector estimation for each splat [S2].

## Operating characteristics
- **Time Complexity:** Depends primarily on screen resolution [S1]. Bézier Clipping converges quickly without requiring an initial value [S1].
- **Memory Complexity:** Limited by GPU memory for storing ID lists and depth peeling buffers [S1].
- **Performance:** An animation with 1,000 moving metaballs was rendered in 640×480 at 23.1 fps [S1].
- **Strengths:** Can display small objects because it is based on ray casting, whereas methods using repulsion buffers suffer from limited resolution [S1]. No expensive precomputation or acceleration structures required [S1]. Handles quartic and degree-six polynomials accurately [S1].
- **Limitations:** Computational cost increases with the degree of the polynomial [S1]. Roots may be misdetected when the convex hull barely intersects the axis [S1]. Dense groups may exceed ID list capacity, causing holes if not handled [S1].
- **When to Use:** Interactive visualization of particle-based simulations (fluid dynamics, molecular dynamics) with a large number of moving metaballs [S1].
- **When Not to Use:** Scenes with extremely dense metaball groups that exceed ID list capacity and cannot be optimized [S1].

## Background
The shape of the curved surface is defined by points satisfying the isosurface equation of a density field defined by a set of points [S1]. The first particle-based implicit surface proposed in computer graphics was Blinn's blob, proposed by Jim Blinn in the 1980s, originally intended for molecular structure visualization [S3, unofficial][S1]. Blinn defined the density function as a Gaussian function, but its infinite support made isosurface calculation expensive [S1]. Several functions with finite supports were proposed, such as piecewise quadratic, quartic, and degree-six polynomials [S1]. Nishita and Nakamae used Bézier Clipping to solve equations with quartic and degree-six polynomials quickly [S1]. This method builds on Nishita and Nakamae's algorithm, optimizing it for the GPU by using depth peeling and efficient ID list management [S1].

## Sources
[S1] GPU‐based Fast Ray Casting for a Large Number of Metaballs, https://doi.org/10.1111/j.1467-8659.2008.01132.x, fetched 2026-11-01
[S2] Adaptive Sampling and Rendering of Fluids on the GPU, https://doi.org/10.2312/vg/vg-pbg08/137-146, fetched 2026-10-26
[S3] 3Dレンダリング方式についてchatGPTに聞いてみた｜ほねぷー, https://note.com/honepoo/n/nc610518091f7, fetched 2026-10-30 (unofficial)
