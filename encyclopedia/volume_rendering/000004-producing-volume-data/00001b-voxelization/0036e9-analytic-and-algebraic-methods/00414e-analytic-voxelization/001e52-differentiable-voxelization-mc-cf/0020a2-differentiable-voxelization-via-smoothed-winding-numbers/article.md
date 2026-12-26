# Differentiable Voxelization via Smoothed Winding Numbers

Also called: Differentiable Voxelization via Winding Number, Smoothed Winding Number Voxelization

## Overview
This method computes the gradient of a voxelized representation of a triangle mesh with respect to the mesh's vertex positions by smoothing the piecewise-constant winding number field with a filter kernel, thereby enabling non-zero derivatives for gradient-based optimization [S1, S2]. It sets itself apart from [Backward Differentiable Closed-form Voxelization](1998-backward-differentiable-closed-form-voxelization.md) and [Differentiable Voxelization from Radiative Gaussians](2380-differentiable-voxelization-from-radiative-gaussians.md) by using a box filter that exploits the regular grid structure to provide a closed-form, highly efficient algorithm without acceleration structures, yielding broader gradient patterns that match finite-difference references more closely than methods using automatic differentiation on non-smoothed fields [S1, S2].

## How it works
**Inputs and Outputs:**
*   **Input:** Mesh vertices $V \in \mathbb{R}^{n \times d}$, simplices $S$, grid resolution $\mathbf{r} = (r_1, \dots, r_d)$ [S1].
*   **Output:** Occupancy grid $O \in [0, 1]^{r_1 \times \dots \times r_d}$ [S1].
*   **Parameters:** Filter kernel $k$ (typically a box filter; Gaussian is an alternative but less efficient for this specific closed-form derivation) [S1]. Grid spans $[-1, 1]^d$ [S1].

**Data Structures:**
*   **Polytope in Barycentric Coordinates:** $\mathbf{P}^{(l)} \in \mathbb{R}^{k \times d}$, representing the clipped simplex after processing dimensions $1$ to $l$ [S1].
*   **Simplex Vertex Matrix:** $\mathbf{V}_\sigma \in \mathbb{R}^{d \times d}$, formed by stacking the $d$ vertices of a simplex $\sigma$ [S1].
*   **Cartesian Vertex Matrix:** $\mathbf{V}^{(d)} \in \mathbb{R}^{k \times d}$, the Cartesian coordinates of the fully clipped polytope vertices [S1].

**Mathematical Foundation:**
The standard winding number $w(\mathbf{x})$ is piecewise constant, making its derivative $\partial_\theta w(\mathbf{x})$ zero almost everywhere or undefined [S1]. The method uses a pre-filtered (smoothed) winding number:
$$ \tilde{w}(\mathbf{x}) = \int_{\mathbb{R}^n} k(\mathbf{x} - \mathbf{x}') w(\mathbf{x}') dA(\mathbf{x}') \quad (4) $$
Using Reynolds' transport theorem, the derivative with respect to a surface parameter $\theta$ is derived. For a general surface partitioned into regions $D_i$ with constant winding number $w_i$, the derivative splits into interior and boundary terms. The interior term vanishes because the integrand is independent of $\theta$. The result is a boundary integral:
$$ \partial_\theta \tilde{w}(\mathbf{x}) = \sum_i \int_{\partial D_i} \partial_\theta \mathbf{x}_b^\top \mathbf{n}_i(\mathbf{x}_b) k(\mathbf{x} - \mathbf{x}_b) w_i d\ell(\mathbf{x}_b) \quad (8) $$
For self-intersecting surfaces, shared boundaries $\partial D_{i,j}$ between regions with $w_i = w_j + 1$ and opposite normals $\mathbf{n}_i = -\mathbf{n}_j$ combine such that the terms sum to a single surface integral independent of winding numbers:
$$ \partial_\theta \tilde{w}(\mathbf{x}) = \int_{\partial\Omega} \partial_\theta \mathbf{x}_b^\top \mathbf{n}(\mathbf{x}_b) k(\mathbf{x} - \mathbf{x}_b) d\ell(\mathbf{x}_b) \quad (14) $$
This holds for both intersection-free and self-intersecting surfaces [S1].

**Algorithm Steps:**
The optimization procedure involves three steps: (1) Estimate $\tilde{w}(\mathbf{x}_i)$ at voxel centers, (2) Evaluate energy $E$ to compute adjoints $\frac{\partial E}{\partial \tilde{w}(\mathbf{x}_i)}$, and (3) Estimate the gradient $\partial_\theta E = \sum_i \frac{\partial E}{\partial \tilde{w}(\mathbf{x}_i)} \partial_\theta \tilde{w}(\mathbf{x}_i)$ [S1].

For triangle meshes with voxel-aligned box filters, the voxel value is the average winding number within the voxel. The closed-form voxelization algorithm proceeds as follows:

1.  Initialize occupancy grid $O$ to zeros [S1].
2.  Compute voxel size $\mathbf{h} = (2/r_1, \dots, 2/r_d)$ and voxel volume factor $m = \prod_{l=1}^{d-1} h_l$ [S1].
3.  For each simplex $\sigma$ in $S$:
    a. Extract vertices $\mathbf{v}_0, \dots, \mathbf{v}_{d-1}$ and compute outward normal $\mathbf{n}$ [S1].
    b. Determine sign $s = \text{sign}(n_d)$ of the last component of the normal [S1].
    c. Compute bounding box in grid coordinates for the simplex [S1].
    d. Initialize clipped polytope $\mathbf{P}^{(0)}$ in barycentric coordinates and form vertex matrix $\mathbf{V}_\sigma = (\mathbf{v}_0, \dots, \mathbf{v}_{d-1})^\top$ [S1].
    e. Iterate dimensions $l$ from $1$ to $d$ [S1].
        i. For each grid index $i_l$ in the bounding box range $[b_{\min}^l, b_{\max}^l]$ [S1]:
           - Compute threshold $t_{hi}^l = -1 + (i_l + 1) \cdot h_l$ [S1].
           - Split current polytope $\mathbf{P}^{(l-1)}$ against this threshold using `SPLITPOLYTOPE`, storing the clipped part in $\mathbf{P}^{(l)}$ and the remaining part in $\mathbf{P}_{\text{above}}^{(l)}$ [S1].
           - Update $\mathbf{P}^{(l-1)} \leftarrow \mathbf{P}_{\text{above}}^{(l)}$ for the next iteration [S1].
    f. When $l=d$:
        i. Compute Cartesian coordinates of the fully clipped polytope $\mathbf{V}^{(d)} = \mathbf{P}^{(d)} \mathbf{V}_\sigma$ [S1].
        ii. Compute projected area $a$ onto the first $d-1$ axes [S1].
        iii. For all voxels $k$ from $i_d - 1$ down to $0$:
             - Let $\mathbf{i}_k = (i_1, \dots, i_{d-1}, k)$ [S1].
             - Update $O[\mathbf{i}_k] \leftarrow O[\mathbf{i}_k] + s \cdot a \cdot h_d / m$ [S1].
        iv. Compute average height $v_d^{\text{avg}}$ in the $d$-th direction [S1].
        v. Update occupancy for the current voxel $\mathbf{i} = (i_1, \dots, i_d)$:
             $O[\mathbf{i}] \leftarrow O[\mathbf{i}] + s \cdot a \cdot (v_d^{\text{avg}} - (t_{hi}^d - h_d)) / m$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def voxelize(mesh_vertices, simplices, resolution):
    d = mesh_vertices.shape[1]
    r = resolution
    h = tuple(2.0 / ri for ri in r)
    m = 1.0
    for i in range(d - 1):
        m *= h[i]
        
    occupancy_grid = np.zeros(r)
    
    for simplex_indices in simplices:
        v = mesh_vertices[simplex_indices]
        n = compute_normal(v)
        s = 1.0 if n[-1] >= 0 else -1.0
        
        min_coords = np.min(v, axis=0)
        max_coords = np.max(v, axis=0)
        b_min = np.floor((min_coords + 1) / h).astype(int)
        b_max = np.ceil((max_coords + 1) / h).astype(int)
        
        P = np.eye(d)
        V_sigma = v.T
        
        current_indices = [0] * d
        
        for l in range(1, d + 1):
            for i_l in range(b_min[l-1], b_max[l-1] + 1):
                current_indices[l-1] = i_l
                t_hi = -1.0 + (i_l + 1) * h[l-1]
                
                P_clipped, P_above = split_polytope(P, V_sigma, t_hi, l, d)
                P = P_above
                
                if l == d:
                    V_clipped = P_clipped @ V_sigma
                    a = compute_projected_area(P_clipped, V_clipped, d)
                    
                    for k in range(i_l - 1, -1, -1):
                        idx = list(current_indices)
                        idx[-1] = k
                        occupancy_grid[tuple(idx)] += s * a * h[-1] / m
                    
                    v_d_avg = compute_average_height(P_clipped, V_clipped, d)
                    idx = tuple(current_indices)
                    lower_bound = t_hi - h[-1]
                    occupancy_grid[idx] += s * a * (v_d_avg - lower_bound) / m
    return occupancy_grid

def compute_normal(vertices):
    if vertices.shape[0] == 3:
        return np.cross(vertices[1] - vertices[0], vertices[2] - vertices[0])
    return np.linalg.qr(np.diff(vertices, axis=0).T)[0][:, 0]

def split_polytope(P, V, t, l, d):
    below, above = [], []
    for i in range(len(P)):
        val = P[i, l-1]
        if val <= t: below.append(P[i])
        else: above.append(P[i])
    return np.array(below), np.array(above)

def compute_projected_area(P, V, d):
    if P.shape[0] < d: return 0.0
    return 0.5 * np.linalg.norm(np.linalg.det(P[:, :d-1]))

def compute_average_height(P, V, d):
    if P.shape[0] < d: return 0.0
    return np.mean(P[:, d-1])
```

**Edge Cases and Pitfalls:**
*   **Artifacts:** Estimating the gradient integral (Eq. 16 in [S1]) by sampling the boundary and splatting to voxels where $\mathbf{F}_{\mathbf{x}_i}(\mathbf{x}_b) \neq 0$ causes visible "bar"-shaped correlation artifacts in the voxel grid [S1]. The closed-form method avoids this.
*   **Self-Intersection Resolution Limits:** Self-intersection removal works at voxel resolution. Overlaps hidden by voxel averaging in partly occupied cells, or negative winding numbers from volume inversions, can escape the objective [S2].
*   **Precision:** The method uses barycentric coordinates for clipping to maintain precision [S1].

## Subtopics

### [Self-Intersection Removal via Mesh Deformation](5893-self-intersection-removal-via-mesh-deformation.md)
This method detects and resolves self-intersections in a triangle mesh by optimizing a voxelized representation of the mesh's smoothed winding number field. It minimizes an energy functional that penalizes voxels where the winding number exceeds one, using gradient descent to deform the mesh vertices. Unlike binary occupancy voxelization, this approach leverages the continuous gradient of the smoothed winding number to provide closed-form derivatives with respect to vertex positions, enabling differentiable collision resolution. It sets itself apart from sibling methods by operating directly on the volumetric winding number field rather than geometric primitives, allowing it to handle complex overlaps that are difficult to detect via standard mesh intersection tests.

### Bandsaw Cutability Optimization
An optimization process that deforms a mesh to minimize the volume difference between the object and its extruded silhouettes from three orthogonal directions [S2]. It projects the voxelized mesh along each of three orthogonal directions to obtain filled silhouettes, extrudes the silhouettes, and compares the resulting cut shape with the voxelized mesh to compute the objective [S2]. An as-rigid-as-possible (ARAP) regularizer is used to discourage unnecessary deformation [S2]. On the TOSCA cat category, the average cut-volume difference improves by 70.775%, going from $3.425 \times 10^3$ to $0.454 \times 10^3$ [S2].

### Space-Filling Tiling Optimization
Optimizing repeated shapes toward space-filling tilings [S2]. The method is approximate; the resulting shapes may not fill the whole volume or be intersection-free, and are described as 'near-tileable' [S2].

## Operating characteristics
*   **Time Complexity:** The closed-form algorithm is highly efficient, exploiting the regular grid structure without requiring acceleration data structures [S1]. On a 2,418-triangle mesh and $32^3$ grid, voxelization takes 2.2 ms with this method (DVX) compared to 418.4 ms with DOPH [S2]. The authors report sub-second CPU voxelization and backward-mode gradient computation for meshes above 100,000 faces at $1024^3$ resolution, averaged over 30 runs on an Intel i9-12900K [S2].
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Provides closed-form gradients with respect to mesh vertex positions; handles self-intersections naturally; efficient implementation for box filters; broader gradient patterns matching finite-difference references compared to methods using automatic differentiation on non-smoothed fields [S1, S2].
*   **Limitations:** The method is approximate; self-intersection removal may miss overlaps hidden by voxel averaging; tiling results may not be perfect [S2]. The reported performance is for CPU implementation; GPU implementation is left to future work [S2].
*   **When to use:** When gradient-based optimization of a surface mesh based on volumetric properties (like intersection detection or manufacturability) is required, and high efficiency is needed for large meshes or high resolutions [S1, S2].
*   **When not to use:** When exact geometric intersection detection without voxelization artifacts is required, or when GPU acceleration is strictly necessary as the method is reported as CPU-only [S2].

## Background
The method was introduced by Hendrik Meyer and Marc Alexa from Technische Universität Berlin [S1]. It addresses the problem that standard winding number fields are piecewise constant, making their derivatives with respect to surface parameters zero or undefined [S1]. The key insight is using a box filter to smooth the winding number field, allowing the exploitation of the regular grid structure for an efficient closed-form solution [S1]. It is integrated into gradient-based optimization frameworks like PyTorch [S1]. Applications include resolving self-intersections, optimizing cuts for manufacturing with bandsaws, and creating shapes close to tiling 3D space [S1, S2].

## Sources
[S1] Differentiable Voxelization of Surface Representations, https://doi.org/10.1145/3799902.3811203, fetched 2026-10-27
[S2] Differentiable Voxelization of Surface Representations, https://www.alphaxiv.org/abs/2608.15934, fetched 2026-10-29
