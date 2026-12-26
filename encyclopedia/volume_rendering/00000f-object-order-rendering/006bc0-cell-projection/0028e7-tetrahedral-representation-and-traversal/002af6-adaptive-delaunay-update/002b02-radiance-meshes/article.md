# Radiance Meshes

Also called: Delaunay Tetrahedralization for Radiance Fields

## Overview
Radiance Meshes represent radiance fields using constant density tetrahedral cells produced via Delaunay tetrahedralization [S1]. Unlike Voronoi-based methods (e.g., RadFoam) that require complex polyhedral tessellation, or splatting methods (e.g., 3DGS) that rely on approximate sorting, Radiance Meshes use tetrahedra whose triangular faces are natively supported by hardware rasterizers to enable exact, fast volume rendering [S1]. It solves the trade-off between optimization dynamics and rendering speed by decoupling topology (Delaunay mesh) from attribute parameterization (Instant-NGP) [S1].

## How it works
**Inputs:**
- Set of posed images.
- Sparse initial point cloud $\{v_i\}$ from COLMAP Structure-from-Motion (SfM) [S1].
- Instant-NGP data structure $G_\theta$ [S1].

**Outputs:**
- A set of non-overlapping tetrahedra $\{T_k\}$.
- For each tetrahedron $T_k$: constant density $\sigma_k$, base color $\mathbf{c}_k^0$ (spherical harmonics), and linear color gradient $\nabla \mathbf{c}_k$ [S1].

**Data Structures:**
- **Points:** $\{v_i\}$, 3D coordinates.
- **Tetrahedra:** $\{T_k\}$, defined by 4 vertex indices.
- **Attributes:** Stored per tetrahedron, queried from $G_\theta$.

**Parameters:**
- **Optimization Frequency:** Delaunay triangulation is recomputed every 10 optimization iterations [S1].
- **Reference Point:** $\mathbb{O}_k$ for color interpolation is either the circumcenter or centroid of $T_k$ [S1].

**Steps:**

1. **Initialization:** Initialize Instant-NGP data structure $G_\theta$ [S1]. Initialize points $\{v_i\}$ from COLMAP SfM [S1].

2. **Optimization Loop:**
   a. Perform optimization steps on $G_\theta$ and vertex positions $\{v_i\}$ [S1].
   b. Every 10 iterations, compute the Delaunay triangulation of points $\{v_i\}$ to yield tetrahedra $\{T_k\}$ [S1].
   c. For each $T_k$, query $G_\theta$ to obtain $\sigma_k$, $\mathbf{c}_k^0$, and $\nabla \mathbf{c}_k$ [S1].

3. **Sorting:** Sort tetrahedra $\{T_k\}$ front-to-back using power sorting [S1].

4. **Rendering (Rasterization):**
   a. For each pixel/ray, iterate over sorted tetrahedra.
   b. Compute entry $t_k^{\text{in}}$ and exit $t_k^{\text{out}}$ distances using the Cyrus-Beck algorithm [S1].
   c. Compute color contribution $\Delta \mathbf{C}_k$ and opacity $\alpha_k$ [S1].
   d. Blend results using hardware blending operations to compute the product of opacities $w_k$ [S1].

**Formulas:**

**Power Sorting:**
Tetrahedra are sorted by the power of their circumsphere with respect to the camera origin $\mathbf{o}$ [S1]:
$$P(T) = \|\mathbb{O}(T) - \mathbf{o}\|_2^2 - \mathbb{R}(T)^2$$
where $\mathbb{O}(T)$ is the center and $\mathbb{R}(T)$ is the radius of the circumsphere of tetrahedron $T$ [S1].

**Color at Interior Point:**
The color at any interior point $\mathbf{p} \in T_k$ is linearly interpolated [S1]:
$$\mathbf{c}_k(\mathbf{p}) = \mathbf{c}_k^0 + \nabla \mathbf{c}_k \cdot (\mathbf{p} - \mathbb{O}_k)$$
where $\mathbb{O}_k$ is the circumcenter or centroid of $T_k$ [S1].

**Ray-Tetrahedron Intersection:**
$t_k^{\text{in}}$ and $t_k^{\text{out}}$ are computed using the Cyrus-Beck algorithm [S1].

**Color Contribution:**
The color contribution of tetrahedron $k$, premultiplied by alpha, is [S1]:
$$\Delta \mathbf{C}_k = \left(1 - \frac{\alpha_k}{d_k}\right) \mathbf{c}_k^{\text{in}} + \left(\frac{\alpha_k}{d_k} - e^{-d_k}\right) \mathbf{c}_k^{\text{out}}$$
where [S1]:
$$d_k = (t_k^{\text{out}} - t_k^{\text{in}}) \sigma_k$$
$$\alpha_k = 1 - e^{-d_k}$$
$$\mathbf{c}_k^{\text{in}} = \mathbf{c}_k(\mathbf{r}(t_k^{\text{in}}))$$
$$\mathbf{c}_k^{\text{out}} = \mathbf{c}_k(\mathbf{r}(t_k^{\text{out}}))$$

**Final Pixel Color:**
$$C = \sum_k w_k \Delta C_k$$
where $w_k = \prod_{l=1}^{k-1} (1 - \alpha_l)$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def radiance_mesh_render(points, camera_origin, ngp_model, tetrahedra, pixel_count, ray_directions):
    """
    Render a radiance mesh.
    
    Args:
        points: List of 3D points {v_i}.
        camera_origin: 3D vector o.
        ngp_model: Instant-NGP model G_theta.
        tetrahedra: List of tetrahedra {T_k}, each defined by 4 vertex indices.
        pixel_count: Number of pixels.
        ray_directions: List of 3D ray direction vectors for each pixel.
        
    Returns:
        List of pixel colors.
    """
    # Step 1: Query attributes for each tetrahedron
    tetra_attrs = []
    for t in tetrahedra:
        vertices = [points[v_idx] for v_idx in t]
        sigma, c0, grad_c = ngp_model.query(vertices)
        # Reference point O_k is circumcenter or centroid [S1]
        O_k = [(vertices[j][i] for j in range(4)) for i in range(3)]
        O_k = [sum(O_k[i])/4.0 for i in range(3)]
        tetra_attrs.append({'vertices': vertices, 'sigma': sigma, 'c0': c0, 'grad_c': grad_c, 'O_k': O_k})

    # Step 2: Power Sort
    def power_sort_key(attr):
        O_T, R_T = compute_circumsphere(attr['vertices'])
        return math.dist(O_T, camera_origin)**2 - R_T**2

    sorted_attrs = sorted(tetra_attrs, key=power_sort_key)

    # Step 3: Rasterization / Ray Casting
    image = []
    for i in range(pixel_count):
        ray_origin = camera_origin
        ray_direction = ray_directions[i]
        accumulated_color = [0.0, 0.0, 0.0]
        transmission = 1.0

        for attr in sorted_attrs:
            t_in, t_out = cyrus_beck_intersect(ray_origin, ray_direction, attr['vertices'])
            if t_in is None or t_out is None or t_out <= t_in:
                continue

            d_k = (t_out - t_in) * attr['sigma']
            alpha_k = 1.0 - math.exp(-d_k)

            p_in = [ray_origin[j] + ray_direction[j] * t_in for j in range(3)]
            p_out = [ray_origin[j] + ray_direction[j] * t_out for j in range(3)]

            c_in = compute_color(p_in, attr)
            c_out = compute_color(p_out, attr)

            if d_k == 0:
                delta_C_k = [0.0, 0.0, 0.0]
            else:
                term1 = [(1.0 - alpha_k / d_k) * c_in[j] for j in range(3)]
                term2 = [(alpha_k / d_k - math.exp(-d_k)) * c_out[j] for j in range(3)]
                delta_C_k = [term1[j] + term2[j] for j in range(3)]

            accumulated_color = [accumulated_color[j] + transmission * delta_C_k[j] for j in range(3)]
            transmission *= (1.0 - alpha_k)

        image.append(accumulated_color)
    return image

def compute_color(p, attr):
    """Compute color at point p inside tetrahedron attr."""
    return [attr['c0'][i] + sum(attr['grad_c'][i][j] * (p[j] - attr['O_k'][j]) for j in range(3)) for i in range(3)]

def compute_circumsphere(vertices):
    """Compute circumcenter and radius of a tetrahedron [G]."""
    v1, v2, v3, v4 = vertices
    a = [v2[i] - v1[i] for i in range(3)]
    b = [v3[i] - v1[i] for i in range(3)]
    c = [v4[i] - v1[i] for i in range(3)]
    ab = [a[1]*c[2] - a[2]*c[1], a[2]*c[0] - a[0]*c[2], a[0]*c[1] - a[1]*c[0]]
    bc = [b[1]*c[2] - b[2]*c[1], b[2]*c[0] - b[0]*c[2], b[0]*c[1] - b[1]*c[0]]
    ca = [a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]]
    a_dot = sum(x*x for x in a)
    b_dot = sum(x*x for x in b)
    c_dot = sum(x*x for x in c)
    denom = 2.0 * (a[0]*(b[1]*c[2] - b[2]*c[1]) + a[1]*(b[2]*c[0] - b[0]*c[2]) + a[2]*(b[0]*c[1] - b[1]*c[0]))
    if abs(denom) < 1e-9:
        center = [(v1[i]+v2[i]+v3[i]+v4[i])/4.0 for i in range(3)]
        return center, 0.0
    cx = (c_dot * (b[1]*c[2] - b[2]*c[1]) + b_dot * (c[1]*a[2] - c[2]*a[1]) + a_dot * (b[2]*c[1] - b[1]*c[2])) / denom
    cy = (c_dot * (b[2]*c[0] - b[0]*c[2]) + b_dot * (c[2]*a[0] - c[0]*a[2]) + a_dot * (b[0]*c[2] - b[2]*c[0])) / denom
    cz = (c_dot * (b[0]*c[1] - b[1]*c[0]) + b_dot * (c[0]*a[1] - c[1]*a[0]) + a_dot * (b[1]*c[0] - b[0]*c[1])) / denom
    center = [v1[i] + [cx, cy, cz][i] for i in range(3)]
    radius = math.sqrt(sum((center[i] - v1[i])**2 for i in range(3)))
    return center, radius

def cyrus_beck_intersect(origin, direction, vertices):
    """Cyrus-Beck line clipping against tetrahedron planes [G]."""
    faces = [
        (vertices[0], vertices[1], vertices[2]),
        (vertices[0], vertices[2], vertices[3]),
        (vertices[0], vertices[3], vertices[1]),
        (vertices[1], vertices[3], vertices[2])
    ]
    tet_centroid = [(sum(vertices[j][i] for j in range(4))/4.0) for i in range(3)]
    t_min = -math.inf
    t_max = math.inf
    for f in faces:
        p0, p1, p2 = f
        v1 = [p1[i] - p0[i] for i in range(3)]
        v2 = [p2[i] - p0[i] for i in range(3)]
        normal = [v1[1]*v2[2] - v1[2]*v2[1], v1[2]*v2[0] - v1[0]*v2[2], v1[0]*v2[1] - v1[1]*v2[0]]
        to_centroid = [tet_centroid[i] - p0[i] for i in range(3)]
        if sum(normal[i]*to_centroid[i] for i in range(3)) > 0:
            normal = [-n for n in normal]
        dot_nd = sum(normal[i]*direction[i] for i in range(3))
        dot_np = sum(normal[i]*(origin[i] - p0[i]) for i in range(3))
        if abs(dot_nd) > 1e-9:
            t = dot_np / dot_nd
            if dot_nd < 0:
                if t > t_max: t_max = t
            else:
                if t < t_min: t_min = t
        else:
            if dot_np < 0: return None, None
    if t_min < t_max:
        return t_min, t_max
    return None, None
```

**Edge Cases and Pitfalls:**
- **Topological Discontinuities:** Vertex optimization causes edge flips, changing tetrahedron topology. This is mitigated by using a Zip-NeRF-style backbone (Instant-NGP) which expresses a smoothly varying field even when topology changes [S1].
- **Sorting Validity:** Power sorting is valid with respect to the ray origin, making it suitable for fisheye and distorted projections [S1].

## Operating characteristics
- **Speed:** 32% faster than original 3DGS at 1440p+ resolutions [S1]. 17% speed increase compared to RadFoam on MipNeRF360 indoor scenes for ray tracing [S1].
- **Quality:** Higher quality than RadFoam [S1].
- **Exact Visibility:** Unlike 3DGS, Radiance Meshes use exact visibility, guaranteeing freedom from temporal popping and photometric inconsistencies caused by sorting errors in splatting [S1].
- **Hardware Compatibility:** Natively compatible with hardware triangle rasterizers and intersector [S1].
- **Memory:** Not given in the sources.
- **Scaling:** Not given in the sources.
- **Strengths:** Fast rasterization, exact visibility, compatibility with real-time graphics ecosystem (physics simulation, editing, mesh extraction) [S1].
- **Limitations:** Requires Delaunay triangulation recomputation every 10 iterations [S1].

## Background
Radiance Meshes were introduced in "Radiance Meshes for Volumetric Reconstruction" (2025) [S1]. The method builds on the trade-off between optimization dynamics and rendering speed, leveraging Delaunay tetrahedralization for simple triangles and Instant-NGP for attribute parameterization [S1]. It addresses the limitations of Voronoi-based methods (RadFoam) which require expensive tessellation and neighbor iteration [S1].

## Sources
[S1] Radiance Meshes for Volumetric Reconstruction, https://arxiv.org/abs/2512.04076v1, fetched 2026-10-26
