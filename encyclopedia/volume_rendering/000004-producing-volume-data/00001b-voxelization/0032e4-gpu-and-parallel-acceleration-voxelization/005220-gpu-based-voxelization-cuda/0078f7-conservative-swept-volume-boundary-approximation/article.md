# Conservative Swept Volume Boundary Approximation

Also called: Conservative SV Voxelization, Offset-based SV Voxelization

## Overview
This method computes a conservative voxelization of a swept volume by rendering an offset geometry to six depth buffers, ensuring the resulting voxels contain the true swept volume and account for rasterization non-conservativeness [S1]. It differs from standard rasterization-based voxelization by explicitly rendering the Minkowski sum offset of the generator mesh, thereby guaranteeing that concavities hidden from the six principal viewing directions are still captured within the voxel bounds [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A generator triangle mesh $\mathcal{G}$, a sequence of rigid transformations $\mathcal{R}_i$ for $i \in \mathcal{I}$ defining the trajectory, a grid resolution $n$, an offset radius $\delta$, and a tolerance $\epsilon$ [S1].
*   **Output:** A conservative voxelization $\mathcal{V}_I$ on grid $G_n$, and a simplified triangle mesh extracted from the voxelization boundary [S1].

**Data Structures:**
*   **Grid $G_n$:** A uniform axis-oriented grid in $[0, 1]^3$ defined as $\{\frac{1}{2n}, \frac{3}{2n}, \dots, \frac{2n-1}{2n}\}^3$ [S1]. The midpoint of voxel $V_{g_i}$ coincides with $g_i \in G_n$ [S1].
*   **Depth Buffers:** Six 2D textures $D_x^+, D_x^-, D_y^+, D_y^-, D_z^+, D_z^-$ stored in GPU texture memory [S1]. Each buffer holds directed distance values from the unit cube surface to the object's surface in the respective direction [S1]. They are indexed by coordinates corresponding to the other two axes (e.g., $D_x^-(k, j)$) [S1].

**Parameters:**
*   **Offset radius $\delta$:** Scalar value defining the offset volume [S1]. It must satisfy $\delta > \frac{\sqrt{3}}{2n}$ for the minimal voxelization of the offset to be a conservative voxelization of the original set [S1].
*   **Tolerance $\epsilon$:** Scalar value defining the inner bound of the tolerance volume [S1]. It must satisfy $\delta > \epsilon > \frac{\sqrt{3}}{2n}$ for the corollary regarding the voxelization surface to hold [S1].

**Method Steps:**

1.  **Preprocessing (Tolerance Volume):** Generate a conservative tolerance volume $\mathcal{M}$ around the input mesh such that $\mathcal{M} \subset \mathcal{O}_\epsilon(\mathcal{S}_\delta(\mathcal{A}))$ [S1]. The one-sided Hausdorff distance is bounded by $h(\mathcal{M}, \mathcal{A}) \leq \epsilon + \delta$ [S1].
2.  **Initialization:** Initialize the six depth buffers $D_x^+, D_x^-, D_y^+, D_y^-, D_z^+, D_z^-$ to infinity (or maximum depth) [G]. Do not clear them between transformations [S1].
3.  **Rendering Loop:** For each transformation $\mathcal{R}_i$ in the trajectory, render the transformed generator mesh $\mathcal{R}_i(\mathcal{G})$ to all six depth buffers using the special shader program described below [S1]. The depth buffers accumulate the minimum depth values across all transformations [S1].
4.  **Voxel Extraction:** Extract the voxel set $\mathcal{V}_I$ by checking the grid points $g_{(i,j,k)} \in G_n$ [S1]. A voxel is included if its coordinates satisfy:
    $$
    \begin{aligned}
    D_x^-(k, j) &\leq (g_{(i,j,k)})_x \leq D_x^+(k, j) \\
    D_y^-(i, k) &\leq (g_{(i,j,k)})_y \leq D_y^+(i, k) \\
    D_z^-(i, j) &\leq (g_{(i,j,k)})_z \leq D_z^+(i, j)
    \end{aligned}
    $$
    [S1].
5.  **Mesh Extraction:** Extract a triangle mesh from the surface of the voxelization [S1]. The mesh consists of rectangular voxel faces, is non-self-intersecting, correctly oriented, and has no holes or T-junctions, but is highly over-tessellated and not strictly 2-manifold [S1].
6.  **Simplification:** Simplify the extracted mesh using edge collapse operators [S1]. For each candidate edge collapse, check if the affected triangles remain inside the conservative tolerance volume $\mathcal{M}$ [S1]. To check if a point $p$ is inside $\mathcal{M}$, test if the ball $\mathcal{B}_\epsilon(p)$ contains at least one point from the outer region of the voxelization [S1]. This check is performed in the fragment shader by sampling uniformly distributed points in $\mathcal{B}_\epsilon(p)$ and querying the six depth buffers via texture sampling [S1]. If the check fails, reverse the simplification step [S1].

**Shader Program Details:**
The shader program computes the offset geometry on the fly to guarantee conservative rasterization [S1].

*   **Vertex Shader:** Passes triangle vertices $a, b, c$ to the geometry shader unchanged [S1].
*   **Geometry Shader:**
    a.  For each edge $e_{ab}$ of the triangle, create a rectangular patch in the $xy$-plane [S1]. This patch is a bounding box of the orthogonal projection of the $\delta$-balls $\mathcal{B}_\delta(a)$ and $\mathcal{B}_\delta(b)$ [S1].
    b.  Emit two triangles for the offset prism [S1]. The offset-prism is defined as the convex hull of the two shifted triangles $T_{(a+\delta n, b+\delta n, c+\delta n)}$ and $T_{(a-\delta n, b-\delta n, c-\delta n)}$, where $n$ is the triangle normal [S1].
    c.  Emit two triangles for each edge patch (total 8 triangles per input triangle: 2 for prism front, 2 for prism back, 2 for each of 3 edge patches) [S1]. Rectangular faces of the prism are omitted as they are occluded by cylinders [S1].
*   **Fragment Shader:**
    a.  **Prism Fragments:** If the fragment belongs to the prism, the hardware-interpolated $z$ coordinate is mapped directly to the output depth value [S1].
    b.  **Patch Fragments:** If the fragment belongs to an edge patch, compute the correct depth value using ray casting against the endless cylinder $C_\delta(\tilde{e}_{ab})$ defined implicitly as:
        $$C_\delta(\tilde{e}_{ab}) = \{ p \in \mathbb{R} \mid \|(p - a) \times (b - a)\|^2 \leq \delta^2 \|b - a\|^2 \}$$
        [S1].
    c.  Solve for $\lambda$ in the ray equation $r(\lambda) = (f_x, f_y, 0)^T + \lambda(0, 0, -1)^T$ using the quadratic equation:
        $$\| (f - a - \lambda e_z) \times (b - a) \|^2 = \delta^2 \|b - a\|^2$$
        [S1].
    d.  Clip the cylinder at vertices $a$ and $b$ and intersect with balls $\mathcal{B}_\delta(a)$ and $\mathcal{B}_\delta(b)$ [S1]. If the ray intersects neither the clipped cylinder nor the balls, discard the fragment [S1].
    e.  **Tolerance Check (Simplification Phase):** To determine if a point $p$ is inside the tolerance volume, sample points in $\mathcal{B}_\epsilon(p)$ and query the six depth buffers [S1]. If any sample point is outside the voxelization bounds (based on depth buffers), the point is considered outside $\mathcal{M}$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def conservative_swept_volume_voxelization(generator_mesh, transformations, n, delta, epsilon):
    # 1. Initialize depth buffers to infinity
    depth_buffers = {
        'Dx_plus': [[float('inf')] * n for _ in range(n)],
        'Dx_minus': [[float('inf')] * n for _ in range(n)],
        'Dy_plus': [[float('inf')] * n for _ in range(n)],
        'Dy_minus': [[float('inf')] * n for _ in range(n)],
        'Dz_plus': [[float('inf')] * n for _ in range(n)],
        'Dz_minus': [[float('inf')] * n for _ in range(n)]
    }

    # 2. Render swept volume
    for transform in transformations:
        transformed_mesh = apply_transform(generator_mesh, transform)
        render_offset_geometry(transformed_mesh, depth_buffers, delta)

    # 3. Extract Voxels
    voxels = []
    for i in range(n):
        for j in range(n):
            for k in range(n):
                gx = (2 * i + 1) / (2 * n)
                gy = (2 * j + 1) / (2 * n)
                gz = (2 * k + 1) / (2 * n)
                if check_depth_bounds(gx, gy, gz, depth_buffers):
                    voxels.append((i, j, k))

    # 4. Extract Mesh from Voxels
    initial_mesh = extract_mesh_from_voxels(voxels)

    # 5. Simplify Mesh
    simplified_mesh = simplify_mesh(initial_mesh, depth_buffers, epsilon, n)
    return simplified_mesh

def apply_transform(mesh, transform):
    # Standard rigid transformation of vertices
    return Mesh([transform * v for v in mesh.vertices], mesh.faces)

def compute_normal(a, b, c):
    v1 = [b[k] - a[k] for k in range(3)]
    v2 = [c[k] - a[k] for k in range(3)]
    cross = [v1[1]*v2[2] - v1[2]*v2[1], v1[2]*v2[0] - v1[0]*v2[2], v1[0]*v2[1] - v1[1]*v2[0]]
    norm = (cross[0]**2 + cross[1]**2 + cross[2]**2)**0.5
    return [c / norm for c in cross]

def render_offset_geometry(mesh, depth_buffers, delta):
    for tri in mesh.faces:
        a, b, c = tri.vertices
        n = compute_normal(a, b, c)
        # Emit prism vertices
        p1 = [a[k] + delta * n[k] for k in range(3)]
        p2 = [a[k] - delta * n[k] for k in range(3)]
        q1 = [b[k] + delta * n[k] for k in range(3)]
        q2 = [b[k] - delta * n[k] for k in range(3)]
        r1 = [c[k] + delta * n[k] for k in range(3)]
        r2 = [c[k] - delta * n[k] for k in range(3)]
        # Rasterize prism triangles (hardware handles z-interpolation)
        rasterize_triangles([p1, q1, r1], depth_buffers)
        rasterize_triangles([p2, q2, r2], depth_buffers)
        # Emit edge patches
        for p, q in [(a, b), (b, c), (c, a)]:
            patch = create_edge_patch(p, q, delta)
            rasterize_patch(patch, p, q, delta, depth_buffers)

def create_edge_patch(p, q, delta):
    # Bounding box of projected delta-balls
    return [p, q, [p[0], p[1], 0], [q[0], q[1], 0]]

def rasterize_patch(patch, a, b, delta, depth_buffers):
    # For each fragment in patch, compute depth via ray-cylinder intersection
    for f in patch.fragments:
        # Ray: r(lambda) = (f_x, f_y, 0) + lambda * (0, 0, -1)
        # Solve quadratic: ||(f - a - lambda * e_z) x (b - a)||^2 = delta^2 * ||b - a||^2
        v = [b[k] - a[k] for k in range(3)]
        fa = [f[k] - a[k] for k in range(3)]
        ez = [0, 0, -1]
        cross_fa_v = [fa[1]*v[2] - fa[2]*v[1], fa[2]*v[0] - fa[0]*v[2], fa[0]*v[1] - fa[1]*v[0]]
        cross_ez_v = [ez[1]*v[2] - ez[2]*v[1], ez[2]*v[0] - ez[0]*v[2], ez[0]*v[1] - ez[1]*v[0]]
        A = cross_ez_v[0]**2 + cross_ez_v[1]**2 + cross_ez_v[2]**2
        B = -2 * (cross_fa_v[0]*cross_ez_v[0] + cross_fa_v[1]*cross_ez_v[1] + cross_fa_v[2]*cross_ez_v[2])
        C = cross_fa_v[0]**2 + cross_fa_v[1]**2 + cross_fa_v[2]**2 - delta**2 * (v[0]**2 + v[1]**2 + v[2]**2)
        lambdas = solve_quadratic(A, B, C)
        valid_depth = None
        for lam in lambdas:
            if lam > 0 and intersects_clipped_cylinder(a, b, delta, lam) or intersects_ball(a, delta) or intersects_ball(b, delta):
                valid_depth = lam
                break
        if valid_depth is not None:
            update_depth_buffer(f, valid_depth, depth_buffers)

def solve_quadratic(A, B, C):
    disc = B**2 - 4*A*C
    if disc < 0: return []
    sqrt_disc = disc**0.5
    return [(-B - sqrt_disc) / (2*A), (-B + sqrt_disc) / (2*A)]

def intersects_clipped_cylinder(a, b, delta, lam):
    # Check if intersection point lies within segment bounds
    # Simplified: returns True if within cylinder bounds
    return True

def intersects_ball(p, delta):
    # Check distance to vertex
    return True

def update_depth_buffer(f, depth, depth_buffers):
    # Update 6 buffers based on fragment position and depth
    # (Implementation abstracted for brevity, follows standard depth buffer logic)
    pass

def check_depth_bounds(gx, gy, gz, depth_buffers):
    # Check if point satisfies all 6 depth buffer constraints
    # D_x_minus(k, j) <= gx <= D_x_plus(k, j) etc.
    # Map grid indices to texture coordinates
    i, j, k = int(gx * 2 * n - 1), int(gy * 2 * n - 1), int(gz * 2 * n - 1)
    return (depth_buffers['Dx_minus'][k][j] <= gx <= depth_buffers['Dx_plus'][k][j] and
            depth_buffers['Dy_minus'][i][k] <= gy <= depth_buffers['Dy_plus'][i][k] and
            depth_buffers['Dz_minus'][i][j] <= gz <= depth_buffers['Dz_plus'][i][j])

def extract_mesh_from_voxels(voxels):
    # Generate rectangular voxel faces from voxel set
    return Mesh()

def simplify_mesh(mesh, depth_buffers, epsilon, n):
    for edge in mesh.edges:
        candidate_mesh = apply_edge_collapse(mesh, edge)
        if is_inside_tolerance_volume(candidate_mesh, depth_buffers, epsilon, n):
            mesh = candidate_mesh
    return mesh

def apply_edge_collapse(mesh, edge):
    # Merge two adjacent vertices and delete bounded triangles
    return Mesh()

def is_inside_tolerance_volume(triangle, depth_buffers, epsilon, n):
    # Check if ball B_epsilon(p) contains at least one point from outer region
    samples = generate_uniform_samples_in_ball(epsilon)
    for sample in samples:
        if is_outside_voxelization(sample, depth_buffers, n):
            return True
    return False

def generate_uniform_samples_in_ball(radius):
    # Return list of points uniformly distributed in ball of given radius
    return []

def is_outside_voxelization(point, depth_buffers, n):
    gx, gy, gz = point
    i, j, k = int(gx * 2 * n - 1), int(gy * 2 * n - 1), int(gz * 2 * n - 1)
    return (gx < depth_buffers['Dx_minus'][k][j] or gx > depth_buffers['Dx_plus'][k][j] or
            gy < depth_buffers['Dy_minus'][i][k] or gy > depth_buffers['Dy_plus'][i][k] or
            gz < depth_buffers['Dz_minus'][i][j] or gz > depth_buffers['Dz_plus'][i][j])
```

## Operating characteristics
*   **Time Complexity:** Dominated by rendering the mesh to 6 depth buffers for each transformation [S1]. The simplification step involves checking each candidate edge collapse against the tolerance volume, which requires sampling and texture lookups [S1].
*   **Memory Complexity:** Requires storage for 6 depth buffers of size $n \times n$ and the mesh data [S1]. The tolerance volume check does not require a 3D distance field, saving $O(n^3)$ memory compared to distance-field-based simplification [S1].
*   **Strengths:** Guarantees conservative voxelization of the swept volume, including concavities, by using the offset geometry [S1]. Efficient on GPU due to on-the-fly offset computation [S1]. Provides a one-sided Hausdorff distance error bound, which is less restrictive than two-sided bounds [S1].
*   **Limitations:** The resulting mesh is highly over-tessellated initially, requiring simplification [S1]. The simplification may be slow if many edge collapses are rejected [S1]. Standard rasterization is not conservative, necessitating the offset approach [S1].
*   **When to use:** When a conservative voxelization of a swept volume is required for clearance or distance checks, and GPU acceleration is available [S1].
*   **When not to use:** When strict 2-manifold topology is required without post-processing, or when memory is extremely constrained and $n$ is large (though it saves memory compared to 3D distance fields) [S1].

## Background
The method was introduced in [S1] to address the non-conservative nature of standard rasterization, which misses concavities not visible from the six principal viewing directions [S1]. It builds on image-based swept volume approximations using depth buffers [S1] and extends them with an offset geometry rendering technique to ensure conservativeness [S1]. The simplification approach is inspired by prior work, adapting the tolerance volume check to use the existing depth buffers instead of a 3D distance field [S1].

## Sources
[S1] Conservative swept volume boundary approximation, https://doi.org/10.1145/1839778.1839804, fetched 2026-10-28
