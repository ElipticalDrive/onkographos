# Conservative Swept Volume Boundary Approximation

Also called: Conservative SV Voxelization, Offset-based SV Voxelization

## Overview
This method computes a conservative voxelization of a swept volume by rendering an offset geometry to six depth buffers, ensuring the resulting voxels contain the true swept volume and account for rasterization non-conservativeness [S1]. It differs from standard rasterization-based voxelization by explicitly rendering the Minkowski sum of the generator mesh and a ball of radius $\delta$, thereby guaranteeing that no concavities are missed due to the non-conservative nature of standard GPU rasterization [S1]. Unlike methods that rely on adaptive signed distance fields or arbitrary camera views, this approach uses a fixed set of six orthographic projections and a subsequent simplification step constrained by a tolerance volume to produce a watertight, albeit over-tessellated, mesh suitable for clearance and distance checks [S1]. It builds on [GPU-based Voxelization (CUDA)](14644-gpu-based-voxelization-cuda.md).

## How it works
**Inputs and Outputs**
*   **Input:** A generator triangle mesh $\mathcal{G}$ and a sequence of rigid transformations $(\mathcal{R}_i)_{i \in \mathcal{I}}$ defining the trajectory [S1].
*   **Parameters:**
    *   Grid resolution $n \in \mathbb{N}$ [S1].
    *   Offset radius $\delta$: Must satisfy $\delta > \frac{\sqrt{3}}{2n}$ [S1].
    *   Tolerance $\epsilon$: Must satisfy $\delta > \epsilon > \frac{\sqrt{3}}{2n}$ [S1].
*   **Output:** A simplified triangle mesh $\mathcal{M}$ that approximates the swept volume boundary within a one-sided Hausdorff distance bound [S1].

**Data Structures**
*   **Grid $G_n$:** A uniform axis-oriented grid in $[0, 1]^3$ defined as $G_n = \{\frac{1}{2n}, \frac{3}{2n}, \dots, \frac{2n-1}{2n}\}^3$ [S1]. The midpoint of a voxel $V_{g_i}$ coincides with $g_i \in G_n$ [S1].
*   **Depth Buffers:** Six 2D textures $D_x^+, D_x^-, D_y^+, D_y^-, D_z^+, D_z^-$ stored in GPU texture memory [S1]. Each buffer holds directed distance values from the unit cube surface to the object's surface in the respective direction [S1]. They are indexed by coordinates corresponding to the other two axes (e.g., $D_x^-(k, j)$) [S1].

**Method Steps**

1.  **Preprocessing (Tolerance Volume Generation):**
    Generate a conservative tolerance volume $\mathcal{M}$ around the input mesh such that it does not deviate from the surface more than $\epsilon$ [S1]. The tolerance volume must satisfy $\mathcal{M} \subset \mathcal{O}_\epsilon(\mathcal{S}_\delta(\mathcal{A}))$ [S1]. This ensures that the one-sided Hausdorff distance $h(\mathcal{M}, \mathcal{A}) \leq \epsilon + \delta$ [S1].

2.  **Rendering Offset Geometry:**
    For each transformation $\mathcal{R}_i$ in the trajectory:
    a.  Render the offset geometry $\mathcal{O}_\delta(\mathcal{R}_i(\mathcal{G}))$ to all six depth buffers $D_x^+, D_x^-, D_y^+, D_y^-, D_z^+, D_z^-$ using orthographic projection [S1].
    b.  **Do not clear** the depth buffers between transformations or between the six views [S1].
    c.  Use a custom shader pipeline to render the offset geometry on the fly [S1]. The offset is defined as the Minkowski sum $\mathcal{O}_\delta(\mathcal{A}) = \mathcal{A} \oplus \mathcal{B}_\delta(0)$ [S1]. Due to distributivity, $\mathcal{O}_\delta(SV(\mathcal{G}, (\mathcal{R}_i)_{i \in \mathcal{I}})) = \bigcup_{i \in \mathcal{I}} (\mathcal{O}_\delta(\mathcal{R}_i(\mathcal{G})))$ [S1].

    **Shader Pipeline Details:**
    *   **Vertex Shader:** Passes triangle vertices $a, b, c$ to the geometry shader unchanged [S1].
    *   **Geometry Shader:**
        *   Computes the normal $n = \frac{(b-a) \times (c-a)}{\|(b-a) \times (c-a)\|}$ [S1].
        *   Emits two triangles for the offset prism $P_\delta(T_{(a,b,c)})$, which is the convex hull of the shifted triangles $T_{(a+\delta n, b+\delta n, c+\delta n)}$ and $T_{(a-\delta n, b-\delta n, c-\delta n)}$ [S1].
        *   For each edge $e_{ab}$, creates a rectangular patch in the $xy$-plane representing the bounding box of the orthogonal projection of the $\delta$-balls at the vertices [S1].
        *   Emits a total of eight triangles per input triangle: two for the prism, and two for each of the three edge patches [S1].
    *   **Fragment Shader:**
        *   For prism fragments, the hardware-interpolated $z$ coordinate is mapped directly to the output depth value [S1].
        *   For patch fragments (representing edge cylinders $C_\delta(e_{ab})$ and vertex spheres $\mathcal{B}_\delta(v)$):
            1.  Define the endless cylinder $C_\delta(\tilde{e}_{ab})$ implicitly in $\mathbb{R}^3$: $C_\delta(\tilde{e}_{ab}) = \{ p \in \mathbb{R}^3 \mid \|(p - a) \times (b - a)\|^2 \leq \delta^2 \|b - a\|^2 \}$ [S1].
            2.  Define the ray $r(\lambda) = (f_x, f_y, 0)^T + \lambda(0, 0, -1)^T$ for $\lambda > 0$, where $f$ is the fragment position in the patch's local plane [S1].
            3.  Solve the quadratic equation for $\lambda$ representing the intersection with the cylinder boundary: $\| (f - a - \lambda e_z) \times (b - a) \|^2 = \delta^2 \|b - a\|^2$ [S1].
            4.  Clip the cylinder at vertices $a$ and $b$ and check intersection with balls $\mathcal{B}_\delta(a)$ and $\mathcal{B}_\delta(b)$ [S1].
            5.  If the ray intersects neither the clipped cylinder nor the balls, discard the fragment [S1].
            6.  Otherwise, output the computed depth value [S1].

3.  **Voxelization Extraction:**
    Extract the voxel set $\mathcal{V}_I$ by checking the grid points $g_{(i,j,k)} \in G_n$ against the depth buffers [S1]. A voxel is inside the voxelization if:
    $$
    \begin{aligned}
    D_x^-(k, j) &\leq (g_{(i,j,k)})_x \leq D_x^+(k, j) \\
    D_y^-(i, k) &\leq (g_{(i,j,k)})_y \leq D_y^+(i, k) \\
    D_z^-(i, j) &\leq (g_{(i,j,k)})_z \leq D_z^+(i, j)
    \end{aligned}
    $$
    [S1]. This results in a highly over-tessellated triangle mesh extracted from the voxelization boundary [S1].

4.  **Mesh Simplification:**
    Simplify the extracted mesh using edge collapse operations while ensuring the mesh stays inside the tolerance volume $\mathcal{M}$ [S1].
    a.  For each candidate edge collapse, check if the affected triangles remain inside $\mathcal{M}$ [S1].
    b.  To check if a point $p$ is inside $\mathcal{M}$, test if the ball $\mathcal{B}_\epsilon(p)$ contains at least one point from the outer region of the voxelization [S1].
    c.  Perform this check in the fragment shader by sampling uniformly distributed points in $\mathcal{B}_\epsilon(p)$ and accessing the six depth buffers via OpenGL texture sampling [S1].
    d.  If the check fails (point is outside $\mathcal{M}$), reverse the simplification step [S1].
    e.  Note: Sampling inaccuracies may falsely classify a fragment as outside, but never falsely as inside, ensuring the simplified mesh stays within bounds [S1]. The maximum error introduced by texture sampling is $\frac{\sqrt{3}}{2n}$ [S1].

**Pseudocode**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def conservative_swept_volume_voxelization(mesh, transformations, n, delta, epsilon):
    # 1. Initialize Depth Buffers (6 textures of size n x n)
    INF = float('inf')
    depth_buffers = {
        'D_x_plus': [[INF]*n for _ in range(n)],
        'D_x_minus': [[-INF]*n for _ in range(n)],
        'D_y_plus': [[INF]*n for _ in range(n)],
        'D_y_minus': [[-INF]*n for _ in range(n)],
        'D_z_plus': [[INF]*n for _ in range(n)],
        'D_z_minus': [[-INF]*n for _ in range(n)],
    }

    # 2. Render Offset Geometry for each transformation
    for R in transformations:
        transformed_mesh = apply_transformations(mesh, R)
        render_offset_to_depth_buffers(transformed_mesh, depth_buffers, delta)

    # 3. Extract Voxelization
    grid_points = generate_grid(n)
    voxel_mesh = []
    for g in grid_points:
        i, j, k = get_grid_indices(g, n)
        dx_min = sample_texture(depth_buffers['D_x_minus'], k, j)
        dx_max = sample_texture(depth_buffers['D_x_plus'], k, j)
        dy_min = sample_texture(depth_buffers['D_y_minus'], i, k)
        dy_max = sample_texture(depth_buffers['D_y_plus'], i, k)
        dz_min = sample_texture(depth_buffers['D_z_minus'], i, j)
        dz_max = sample_texture(depth_buffers['D_z_plus'], i, j)
        if (dx_min <= g[0] <= dx_max and dy_min <= g[1] <= dy_max and dz_min <= g[2] <= dz_max):
            voxel_mesh.extend(get_voxel_faces(g, n))

    # 4. Simplify Mesh
    simplified_mesh = simplify_mesh(voxel_mesh, depth_buffers, epsilon, n)
    return simplified_mesh

def apply_transformations(mesh, R):
    return [[R @ v for v in tri] for tri in mesh]

def generate_grid(n):
    return [(i/(2*n) + 0.5/n, j/(2*n) + 0.5/n, k/(2*n) + 0.5/n) for i in range(n) for j in range(n) for k in range(n)]

def get_grid_indices(g, n):
    i = int(g[0] * 2 * n) % n
    j = int(g[1] * 2 * n) % n
    k = int(g[2] * 2 * n) % n
    return i, j, k

def sample_texture(tex, u, v):
    u = max(0, min(n-1, u))
    v = max(0, min(n-1, v))
    return tex[v][u]

def render_offset_to_depth_buffers(mesh, depth_buffers, delta):
    for tri in mesh:
        a, b, c = tri
        normal = normalize(cross(b - a, c - a))
        # Prism
        emit_triangles([a + delta*normal, b + delta*normal, c + delta*normal], depth_buffers, 'prism')
        emit_triangles([a - delta*normal, c - delta*normal, b - delta*normal], depth_buffers, 'prism')
        # Edge patches
        for e1, e2 in [(a,b), (b,c), (c,a)]:
            patch = create_edge_patch(e1, e2, delta)
            emit_triangles(patch, depth_buffers, 'patch')

def create_edge_patch(e1, e2, delta):
    # Bounding box of projected delta-balls in xy-plane
    return [(e1, e2, e1), (e1, e2, e2)]

def emit_triangles(triangles, depth_buffers, type):
    for tri in triangles:
        if type == 'prism':
            rasterize_with_hardware_depth(tri, depth_buffers)
        else:
            rasterize_with_custom_depth(tri, depth_buffers, delta)

def rasterize_with_hardware_depth(tri, depth_buffers):
    z = (tri[0][2] + tri[1][2] + tri[2][2]) / 3.0
    # Update depth buffers based on projection direction
    pass

def rasterize_with_custom_depth(tri, depth_buffers, delta):
    for fragment in tri.fragments:
        f = fragment.position_xy
        a, b = tri.edge_vertices
        lambda_vals = solve_quadratic_intersection(f, a, b, delta)
        if lambda_vals and is_inside_clipped_cylinder_and_balls(f, a, b, delta, lambda_vals):
            depth = compute_depth(lambda_vals)
            update_depth_buffers(fragment, depth)
        else:
            pass # discard

def solve_quadratic_intersection(f, a, b, delta):
    # ||(f - a - lambda*e_z) x (b-a)||^2 = delta^2 * ||b-a||^2
    d = b - a
    fa = f - a
    A = dot(cross(d, [0,0,1]), cross(d, [0,0,1]))
    B = 2 * dot(cross(fa, d), cross(d, [0,0,1]))
    C = dot(cross(fa, d), cross(fa, d)) - delta**2 * dot(d, d)
    disc = B**2 - 4*A*C
    if disc < 0: return None
    sqrt_disc = math.sqrt(disc)
    l1 = (-B - sqrt_disc) / (2*A)
    l2 = (-B + sqrt_disc) / (2*A)
    if l1 > 0: return l1
    if l2 > 0: return l2
    return None

def is_inside_clipped_cylinder_and_balls(f, a, b, delta, lambda_vals):
    # Check if intersection is within clipped cylinder and balls
    return True

def compute_depth(lambda_val):
    return -lambda_val

def get_voxel_faces(g, n):
    return []

def simplify_mesh(mesh, depth_buffers, epsilon, n):
    def is_inside_tolerance(p):
        samples = sample_sphere(p, epsilon, count=8)
        for s in samples:
            if is_outside_voxelization(s, depth_buffers, n):
                return True
        return False

    for edge in mesh.edges:
        if can_collapse_edge(edge, mesh):
            new_mesh = apply_edge_collapse(edge, mesh)
            affected = get_triangles_affected_by_collapse(edge, mesh)
            if all(is_inside_tolerance(t.centroid) for t in affected):
                mesh = new_mesh
    return mesh

def sample_sphere(p, epsilon, count):
    return [p]

def is_outside_voxelization(p, depth_buffers, n):
    i, j, k = get_grid_indices(p, n)
    dx_min = sample_texture(depth_buffers['D_x_minus'], k, j)
    dx_max = sample_texture(depth_buffers['D_x_plus'], k, j)
    dy_min = sample_texture(depth_buffers['D_y_minus'], i, k)
    dy_max = sample_texture(depth_buffers['D_y_plus'], i, k)
    dz_min = sample_texture(depth_buffers['D_z_minus'], i, j)
    dz_max = sample_texture(depth_buffers['D_z_plus'], i, j)
    return not (dx_min <= p[0] <= dx_max and dy_min <= p[1] <= dy_max and dz_min <= p[2] <= dz_max)

def can_collapse_edge(edge, mesh): return True
def apply_edge_collapse(edge, mesh): return mesh
def get_triangles_affected_by_collapse(edge, mesh): return []
def normalize(v): return v / math.sqrt(sum(x*x for x in v))
def cross(u, v): return [0,0,0]
def dot(u, v): return sum(x*y for x, y in zip(u, v))
```

## Operating characteristics
*   **Time Complexity:** The rendering phase is $O(N \cdot T)$, where $N$ is the number of triangles in the generator mesh and $T$ is the number of transformations in the trajectory [S1]. The simplification phase is iterative and depends on the mesh density; each edge collapse requires a tolerance check which involves sampling and texture lookups [S1].
*   **Memory Complexity:** Requires storage for six $n \times n$ depth buffers ($O(n^2)$) and the intermediate voxel mesh ($O(n^3)$ in the worst case for the voxel set, though the mesh size is proportional to the surface area) [S1].
*   **Performance:** The method achieves interactive rates on consumer graphics cards (e.g., GeForce GTX 280) for highly complex meshes because it avoids preprocessing the offset geometry and computes depth values on the fly [S1].
*   **Strengths:** Guarantees conservativeness for convex parts and concavities visible from at least one of the six directions [S1]. Produces a watertight mesh suitable for clearance checks [S1]. One-sided Hausdorff distance bound is less restrictive than two-sided bounds [S1].
*   **Limitations:** The resulting mesh is highly over-tessellated before simplification [S1]. The method may miss concavities not visible from any of the six principal directions [S1]. The simplification process is not guaranteed to produce a strictly 2-manifold mesh, though it is "mostly manifold" in practice [S1].

## Background
The method was introduced in a paper by the authors of [S1], building on earlier image-based swept volume approximations that utilized depth buffers [S1]. It addresses the non-conservative nature of standard GPU rasterization, where a pixel is rasterized only if its midpoint is occluded, leading to missed concavities [S1]. The approach leverages the distributivity of the Minkowski sum to compute the offset of the swept volume by sweeping the offset of the generator mesh [S1]. It is particularly suited for applications like collision detection and clearance checks in automotive manufacturing, where trajectories are often real-world measured data [S1].

## Sources
[S1] Conservative swept volume boundary approximation, https://doi.org/10.1145/1839778.1839804, fetched 2026-10-28
