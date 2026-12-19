# Dual Contouring with Distance and Hermite Energy Optimization

Also called: Iterative Dual Contouring, Local SDF Reconstruction

## Overview
This method reconstructs a quad mesh from Signed Distance Function (SDF) data on a regular grid by locally updating vertex positions within each cell to minimize a combined energy of distance to SDF samples and Hermite consistency [S1]. It avoids global geometric flow by using local updates, which removes the complexity of signed energy treatment required by methods like Sellán et al. [2023] that rely on global optimization [S1]. Unlike global approaches, it iteratively corrects initial Hermite data to recover sharp features without requiring exact Hermite data or access to SDF function derivatives [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A uniform regular grid with SDF values $s_i$ at vertices $u_i \in \mathbb{R}^3$ [S1].
*   **Output:** A quad mesh $M = (V, Q)$ approximating the zero level set $\Omega$ [S1].

**Data Structures:**
*   **Interesting Edges:** Edges of the grid whose endpoints have SDF values with different signs, known to intersect the true surface $\Omega$ [S1].
*   **Interesting Cells ($C$):** The set of cells containing any interesting edge, denoted $C = \bigcup c_i$ [S1].
*   **Hermite Data:** For each interesting edge $j$, a point $\mathbf{h}_j$ and a normal $\mathbf{n}_j$ [S1].
*   **Cell Vertices:** For each interesting cell $i$, a single vertex position $\mathbf{x}_i$ [S1].

**Algorithm Steps:**
1.  Identify all interesting edges where $s_{u_a} \cdot s_{u_b} < 0$ and tag all cells containing these edges as interesting cells $C$ [S1].
2.  Initialize each cell's vertex to its centroid: $\mathbf{x}_i^0 = \mathbf{c}_i$ [S1].
3.  Initialize Hermite data for each interesting edge $j$ (initialization formula not given in the sources) [S1].
4.  **Outer Iterative Loop:** Repeat for $k = 0, 1, \dots, K_{\text{max}}$ (default $K_{\text{max}}=100$):
    4.1. Construct global mesh $M^k$ by connecting the four cell vertices $\{\mathbf{x}_i\}$ of cells sharing each interesting edge $j$ [S1].
    4.2. **Inner Iterative Loop:** For each interesting cell $i$, solve for the optimal vertex position $\mathbf{x}_i$ in parallel using OpenMP [S1]. Initialize inner iteration $r=0$ with $\mathbf{x}_i^{k,0} = \mathbf{x}_i^k$. Repeat for $r = 0, 1, \dots, R_{\text{max}}$ (default $R_{\text{max}}=100$):
        *   For each SDF sample $j$ associated with cell $i$, interpret $(u_j, s_j)$ as a sphere centered at $u_j$ with radius $|s_j|$ [S1].
        *   Find $\mathbf{t}_j$, the closest point on $M^k$ to $u_j$, and $\mathbf{q}_j$, the closest point on the sphere to $\mathbf{t}_j$ [S1].
        *   Compute $\mathbf{d}_j$, the normalized vector from $u_j$ to $\mathbf{q}_j$: $\mathbf{d}_j = \frac{\mathbf{q}_j - u_j}{\|\mathbf{q}_j - u_j\|}$ [S1].
        *   Minimize the total energy $E(\mathbf{x}_i) = \tilde{E}_d^{k,r}(\mathbf{x}_i) + w_H^2 E_H^k(\mathbf{x}_i) + \mu \|\mathbf{x}_i - \mathbf{x}_i^{k,r}\|^2$ to obtain $\mathbf{x}_i^{k,r+1}$ [S1].
        *   Terminate inner loop when $\|\mathbf{x}_i^{k,r+1} - \mathbf{x}_i^{k,r}\| < \theta$ (threshold) or $r$ reaches $R_{\text{max}}$ [S1].
    4.3. Update Hermite data for each interesting edge $j$ shared by four cells: perform Principal Component Analysis (PCA) on the four vertices to obtain best-fit plane normal $\mathbf{n}$ and intersection $\mathbf{y}$, then update $\mathbf{h}_j^{k+1} = \mathbf{h}_j^k + w_u(\mathbf{y} - \mathbf{h}_j^k)$ and $\mathbf{n}_j^{k+1} = \frac{\mathbf{n} + w_u\mathbf{n}_j^k}{\|\mathbf{n} + w_u\mathbf{n}_j^k\|}$ [S1].
5.  **Final Mesh Construction:** Join together the final cell vertices $V = \{\mathbf{x}_i\}$ and the connectivity defined by the interesting cells to form the output mesh $M$ [S1].

**Formulas:**
*   **Hermite Update:** $\mathbf{h}_j^{k+1} = \mathbf{h}_j^k + w_u(\mathbf{y} - \mathbf{h}_j^k)$ and $\mathbf{n}_j^{k+1} = \frac{\mathbf{n} + w_u\mathbf{n}_j^k}{\|\mathbf{n} + w_u\mathbf{n}_j^k\|}$, where $\mathbf{y}$ is the PCA intersection point and $\mathbf{n}$ is the PCA normal [S1].
*   **Linearized Distance Energy:** $((\mathbf{t}_j - \mathbf{q}_j) \cdot \mathbf{d}_j)^2$, where $\mathbf{t}_j$ is the closest point on the mesh to $u_j$, $\mathbf{q}_j$ is the closest point on the sphere to $\mathbf{t}_j$, and $\mathbf{d}_j$ is the normalized vector from $u_j$ to $\mathbf{q}_j$ [S1].
*   **Total Energy to Minimize:** $\mathbf{x}^{k,r+1} = \arg \min_{\mathbf{x}} \tilde{E}_d^{k,r}(\mathbf{x}) + w_H^2 E_H^k(\mathbf{x}) + \mu \|\mathbf{x} - \mathbf{x}^{k,r}\|^2$, where $\tilde{E}_d^{k,r}$ is the linearized distance energy, $E_H^k(\mathbf{x}) = \sum_{j \in \text{edges}(i)} ((\mathbf{x} - \mathbf{h}_j^k) \cdot \mathbf{n}_j^k)^2$ is the Hermite consistency energy, and $\mathbf{x}^{k,r}$ is the previous position [S1].

**Parameters:**
*   $w_H$: Weight balancing distance and Hermite energy terms. Default: $0.02$ [S1].
*   $\mu$: Regularization parameter to compensate for linearization aggressiveness. Default: $0.1$. Recommended range: $[10^{-2}, 10^{-1}]$ [S1].
*   $w_u$: Update weight for Hermite data interpolation. Default: $0.2$ [S1].
*   $R_{\text{max}}$: Maximum inner iterations. Default: $100$ [S1].
*   $K_{\text{max}}$: Maximum outer iterations. Default: $100$ [S1].
*   Batch Size: Maximum size for randomly batched SDF data when processing high-resolution inputs. Default: $200,000$ [S1].

**Edge Cases and Pitfalls:**
*   **Vertex Movement:** Vertices are allowed to move outside their corresponding grid cells, which is crucial for reconstructing sharp features [S1]. Constraining vertices inside the cell degrades sharp feature recovery [S1].
*   **Linearization:** The distance energy is linearized by measuring distance only in the direction towards the sphere center $\mathbf{d}_j$, not tangentially, to prevent the vertex from sliding tangentially to satisfy other spheres' distances [S1].
*   **Sign Ignorance:** The method ignores the sign of the SDF distance locally. This is valid because the local updates and Hermite consistency ensure topological separation of positive and negative SDF data by construction [S1].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def vec_sub(a, b): return tuple(a[i] - b[i] for i in range(3))
def vec_add(a, b): return tuple(a[i] + b[i] for i in range(3))
def vec_scale(a, s): return tuple(a[i] * s for i in range(3))
def vec_dot(a, b): return sum(a[i] * b[i] for i in range(3))
def vec_norm(a): return math.sqrt(vec_dot(a, a))
def vec_normalize(a):
    n = vec_norm(a)
    return tuple(a[i] / n for i in range(3)) if n > 1e-8 else (0.0, 0.0, 0.0)

def dual_contouring_sdf(grid, sdf_values, K_max=100, R_max=100, w_H=0.02, mu=0.1, w_u=0.2, theta=1e-4):
    # 1. Identify interesting edges and cells
    interesting_edges = []
    for edge in grid.edges:
        if sdf_values[edge.u] * sdf_values[edge.v] < 0:
            interesting_edges.append(edge)
    interesting_cells = set()
    for edge in interesting_edges:
        interesting_cells.update(edge.cells)
    
    # 2. Initialize cell vertices to centroids
    x = {c: c.centroid() for c in interesting_cells}
    
    # 3. Initialize Hermite data (Not given in the sources)
    h = {e: e.midpoint() for e in interesting_edges}
    n = {e: e.direction() for e in interesting_edges}
    
    for k in range(K_max):
        # 4.1 Construct global mesh M^k (implementation details not provided in sources)
        M_k = build_global_mesh(x, interesting_edges)
        
        # 4.2 Inner iterative loop (parallelized)
        x_new = {}
        for c in interesting_cells:
            x_curr = x[c]
            for r in range(R_max):
                # Compute distance energy term
                E_d = 0.0
                for sample in get_sdf_samples_for_cell(c):
                    u_j, s_j = sample.location, sample.value
                    t_j = M_k.closest_point(u_j)
                    q_j = sphere_closest_point(u_j, math.fabs(s_j), t_j)
                    d_j = vec_normalize(vec_sub(q_j, u_j))
                    E_d += vec_dot(vec_sub(t_j, q_j), d_j) ** 2
                
                # Compute Hermite energy term
                E_H = 0.0
                for edge in c.edges:
                    if edge in interesting_edges:
                        E_H += vec_dot(vec_sub(x_curr, h[edge]), n[edge]) ** 2
                
                # Minimize total energy (QEF) via least squares
                # E(x) = E_d + w_H^2 * E_H + mu * ||x - x_curr||^2
                x_next = solve_quadratic_system(E_d, E_H, x_curr, w_H, mu)
                
                if vec_norm(vec_sub(x_next, x_curr)) < theta:
                    break
                x_curr = x_next
            x_new[c] = x_curr
        x = x_new
        
        # 4.3 Update Hermite data
        for edge in interesting_edges:
            vertices = [x[c] for c in edge.cells]
            n_pca, y = pca_plane(vertices)
            h[edge] = vec_add(h[edge], vec_scale(vec_sub(y, h[edge]), w_u))
            n[edge] = vec_normalize(vec_add(n_pca, vec_scale(n[edge], w_u)))
    
    # 5. Final mesh construction
    return build_final_mesh(x, interesting_cells)

# Helper stubs for geometric operations (implementation details not provided in sources)
def build_global_mesh(x, edges): pass
def get_sdf_samples_for_cell(c): pass
def sphere_closest_point(center, radius, point): pass
def solve_quadratic_system(E_d, E_H, x_curr, w_H, mu): pass
def pca_plane(vertices): pass
def build_final_mesh(x, cells): pass
```

## Subtopics

### [Dual Contouring with SDF constraints](23503-dual-contouring-with-sdf-constraints.md)
Dual Contouring with SDF constraints is a surface extraction method that reconstructs a quad mesh from Signed Distance Function (SDF) data by minimizing a combined energy function that enforces consistency with both Hermite data (normals and positions) and direct SDF values at sample points. It builds on [Dual Contouring with Distance and Hermite Energy Optimization](23404-dual-contouring-with-distance-and-hermite-energy-optimizatio.md) by replacing the global geometric flow with a local quadratic programming approach that explicitly incorporates SDF constraints into the vertex optimization per cell, yielding higher fidelity to the underlying distance field.

### Iterative Dual Contouring with Discrete SDF
An iterative algorithm that reconstructs surfaces from discrete SDF samples by progressively correcting an initial estimate of Hermite data to optimize vertex placement in each cell [S1]. It identifies interesting edges (vertices with different sign SDF values) and tags cells containing them as interesting cells [S1]. It solves energy minimization to update vertex position $x_i^{k+1}$, repeating until convergence [S1]. This variant emphasizes the use of purely discrete SDF samples without requiring continuous SDF function access or derivatives [S1].

## Operating characteristics
*   **Time Complexity:** Runtime scales linearly with input data size, number of inner iterations, and number of outer iterations [S1].
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** The method is parallelized using OpenMP for vertex optimizations per cell [S1].
*   **Scaling:** The method is agnostic to input structure; at low resolutions, all grid information can be used, while at higher resolutions a narrow band around the zero level set can be used to reduce redundancy [S1]. If all data is used at high resolution, the input data considered in each outer iteration can be randomly batched to a maximum size of 200,000 [S1].
*   **Strengths:** Recovers sharp features nearly as well as Ju et al. [2002] without requiring exact Hermite data or SDF function access, and removes the complexity of signed energy treatment compared to global methods like Sellán et al. [2023] [S1].
*   **Limitations:** Requires iterative optimization which can be computationally expensive if many iterations are needed [S1].
*   **When to Use:** When reconstructing surfaces from discrete SDF data with sharp features, and when global optimization is too expensive or complex [S1].
*   **When Not to Use:** When real-time performance is critical and iterative convergence is too slow, or when the input SDF is smooth and does not require sharp feature recovery [S1].

## Background
Proposed in [S1], this method builds on the contouring strategy proposed by Ju et al. [2002], which optimizes vertex placements using a quadratic error function (QEF) [S1]. However, Ju et al. [2002] requires exact Hermite data, whereas this method exploits information in discrete SDF samples to iteratively correct initial Hermite data, allowing it to recover sharp features without restrictive assumptions on the input [S1]. It contrasts with global geometric flow methods like Sellán et al. [2023], which require sign agreement metrics and global optimization [S1].

## Sources
[S1] Dual Contouring of Signed Distance Data, https://arxiv.org/pdf/2604.00157, fetched 2026-10-26
