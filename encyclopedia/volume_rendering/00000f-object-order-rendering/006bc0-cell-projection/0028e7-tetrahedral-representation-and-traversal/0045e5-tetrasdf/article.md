# TetraSDF

Also called: Analytic Isosurface Extraction, Analytic Isosurface Extraction with Multi-resolution Tetrahedral Grid, TetraSDF extraction

## Overview
TetraSDF is an analytic isosurface extraction framework for neural Signed Distance Functions (SDFs) that represents the SDF as a ReLU Multi-Layer Perceptron (MLP) composed with a multi-resolution tetrahedral positional encoder [S1]. It solves the problem of discretization error inherent in sampling-based methods like Marching Cubes by preserving a global Continuous Piecewise Affine (CPWA) structure, enabling exact extraction of the network's zero-level set without geometric deviation [S1][S2, unofficial]. Unlike plain ReLU MLPs with analytic marching which fail to capture fine high-frequency details, TetraSDF retains the expressiveness of grid-based encoders while allowing exact mesh extraction [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A trained neural SDF model $f = \nu^{(M)} \circ \tau$, where $\nu^{(M)}$ is an $M$-layer ReLU network and $\tau$ is the multi-resolution tetrahedral positional encoder [S1]. The encoder parameters include the number of levels $L$, minimum resolution $N_{\min}$, and maximum resolution $N_{\max}$ [S1].
*   **Output:** A triangular mesh representing the zero-level set $\{x \mid f(x) = 0\}$.

**Data Structures:**
1.  **Multi-resolution Tetrahedral Grid:** Defined by $L$ levels. Level $\ell$ has resolution $N_\ell$. Each unit cube cell at level $\ell$ is decomposed into 6 congruent tetrahedra [S1].
2.  **Region Indicator $\mathbf{r}(\mathbf{x})$:** A vector of size $4L$. For each level $\ell$, it concatenates the grid anchor $\mathbf{a}^{(\ell)}(\mathbf{x}) = \lfloor N_\ell \mathbf{x} \rfloor$ (lexicographically smallest vertex of the containing cube) and the tetrahedron offset $t^{(\ell)}(\mathbf{x}) \in \{0, \dots, 5\}$ [S1].
3.  **Barycentric Mask $\mathbf{m}(\mathbf{x})$:** A binary vector of size $4L$. For each level $\ell$, entry $i$ is $1$ if barycentric weight $w_i^{(\ell)}(\mathbf{x}) > \epsilon_b$, else $0$. Zeros indicate boundaries (faces, edges, or vertices) [S1].
4.  **Sign Vector $\mathbf{s}_k^{(m)}(\mathbf{x})$:** Tracks the state of the $k$-th neuron in the $m$-th layer. Entry $\gamma_j^{(i)}(\mathbf{x})$ is $+1$ if preactivation $> \epsilon_s$, $-1$ if $< -\epsilon_s$, and $0$ if $|\text{preactivation}| \le \epsilon_s$ [S1].
5.  **Skeleton $(V, E)$:** Sets of vertices and edges representing the polyhedral complex and linear regions [S1].

**Parameters:**
*   $L$: Number of resolution levels [S1].
*   $N_{\min}, N_{\max}$: Min/Max grid resolutions [S1].
*   $\epsilon_s$: Small positive constant for decision boundary detection [S1].
*   $\epsilon_b$: Small threshold for barycentric mask [S1].
*   `grid_resolution`: Integer resolution for scaling points, typically 256 [S2, unofficial].
*   `use_A`: Boolean flag for input preconditioner, enabled by default [S2, unofficial].

**Algorithm Steps:**

1.  **Input Preconditioning:**
    Compute the Jacobian $\mathbf{J}_{\mathcal{T}}$ of the barycentric weights [S1]. Calculate the average local metric $\mathbf{M} = \frac{1}{6} \sum_{\mathcal{T}} \mathbf{J}_{\mathcal{T}}^\top \mathbf{J}_{\mathcal{T}}$ [S1]. Apply a global linear preconditioner $\mathbf{A}^*$ such that $\mathbf{x}' = \mathbf{A}^* \mathbf{x}$ isotropizes $\mathbf{M}$, reducing the condition number from 16.39 to 5.05 [S1]. If disabled, input is used as-is.

2.  **Initial Skeleton Extraction:**
    Represent the encoder-induced polyhedral cells $\mathcal{C}_{\mathbf{x}}$ as unions of parallel-plane sets [S1]. Group shared normals $\mathcal{N} = \{\mathbf{n}_0, \dots\}$ with level-dependent offsets $d^{(i)}$ [S1]. Extract vertices as intersections of 3+ planes with linearly independent normals [S1]. Extract edges as intersections of 2+ non-parallel planes [S1]. This forms the initial vertex set $V$ and edge set $E$ [S1].

3.  **Edge Subdivision (Joint Tracking):**
    Process all decision boundaries $H_k^{(m)}$ of the ReLU network in increasing order of layer $m$ and neuron index $k$ [S1].
    For each boundary $H_k^{(m)}$:
    a. Iterate through all edges $(\mathbf{x}_0, \mathbf{x}_1) \in E$ [S1].
    b. Compute sign vector entries $\gamma_k^{(m)}(\mathbf{x}_0)$ and $\gamma_k^{(m)}(\mathbf{x}_1)$ [S1].
    c. If $\gamma_k^{(m)}(\mathbf{x}_0) \gamma_k^{(m)}(\mathbf{x}_1) < 0$, the edge crosses the boundary [S1].
    d. Compute preactivation values $d_0 = \nu_k^{(m)}(\mathbf{x}_0)$ and $d_1 = \nu_k^{(m)}(\mathbf{x}_1)$ [S1].
    e. Calculate intersection weight $w = \frac{d_0}{d_0 - d_1}$ [S1].
    f. Compute intersection point $\hat{\mathbf{x}}_{0,1} = (1 - w)\mathbf{x}_0 + w\mathbf{x}_1$ [S1].
    g. Add $\hat{\mathbf{x}}_{0,1}$ to $V$.
    h. Split edge $(\mathbf{x}_0, \mathbf{x}_1)$ into $(\mathbf{x}_0, \hat{\mathbf{x}}_{0,1})$ and $(\hat{\mathbf{x}}_{0,1}, \mathbf{x}_1)$ in $E$ [S1].

4.  **Grid-Aware Subdivision (Handling Polyhedral Cells):**
    The edge subdivision above handles ReLU boundaries [S1]. To handle the encoder's polyhedral cells, use the region indicator $\mathbf{r}(\mathbf{x})$ and barycentric mask $\mathbf{m}(\mathbf{x})$ [S1]. For each resolution level $\ell$, consider the corresponding $\mathbf{r}^{(\ell)}(\mathbf{x})$ and $\mathbf{m}^{(\ell)}(\mathbf{x})$. If one or more entries of $\mathbf{m}^{(\ell)}(\mathbf{x})$ are zero, perturb the tetra index $\mathbf{r}^{(\ell)}(\mathbf{x})$ according to the zero pattern to enumerate neighboring cells [S1]. Precompute lookup tables for neighbor configurations (anchor displacements) for each level [S1].

5.  **Face Extraction:**
    Determine valid faces from the final sets $V$ and $E$. A candidate edge formed by two intersection points is valid if: a) Their sign vectors match on all non-zero entries (zeros are wildcards) [S1]. b) If a vertex pair shares at least two zero entries in their masks, they are connected [S1]. (Note: Face construction details are not provided in the sources.)

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def extract_mesh(model, points, grid_resolution=256, use_A=True):
    # 1. Input Preconditioning
    if use_A:
        # Compute Jacobian J_T of barycentric weights w(x) = J_T x + b_T
        # Calculate average local metric M = 1/6 sum_T J_T^T J_T
        # Apply global linear preconditioner A* such that x' = A* x isotropizes M
        # Reduces condition number from 16.39 to 5.05 [S1]
        points = points @ model.preconditioner_A_star.T
        
    # 2. Initial Skeleton Extraction
    # Represent cells C_x as union of parallel-plane sets. Group shared normals N with offsets d^(i).
    # Extract vertices as intersections of 3+ planes with linearly independent normals.
    # Extract edges as intersections of 2+ non-parallel planes. [S1]
    # Implementation uses tensorized operations on plane normals and offsets [S1]
    V, E = [], []
    for level in range(model.encoder.num_levels):
        N_l = model.encoder.resolutions[level]
        # Extract planes from grid boundaries at this level
        planes = get_grid_planes(N_l)
        # Intersect planes to find vertices and edges
        V_level, E_level = intersect_planes_to_skeleton(planes)
        V.extend(V_level)
        E.extend(E_level)
        
    # 3. Edge Subdivision (Joint Tracking)
    # Process all decision boundaries H_k^(m) in increasing order of (m, k) [S1]
    for m in range(model.num_layers):
        for k in range(model.num_neurons[m]):
            new_edges = []
            for (x0, x1) in E:
                d0 = model.nu.preactivation(x0, m, k)
                d1 = model.nu.preactivation(x1, m, k)
                
                if (d0 > model.epsilon_s and d1 < -model.epsilon_s) or \
                   (d0 < -model.epsilon_s and d1 > model.epsilon_s):
                    w = d0 / (d0 - d1)
                    x_hat = (1 - w) * x0 + w * x1
                    V.append(x_hat)
                    new_edges.append((x0, x_hat))
                    new_edges.append((x_hat, x1))
                else:
                    new_edges.append((x0, x1))
            E = new_edges

    # 4. Grid-Aware Subdivision (Handling Polyhedral Cells)
    # Use region indicator r(x) and barycentric mask m(x) to identify neighboring cells [S1]
    # When a point lies on a boundary (zero in m), perturb r(x) according to the zero pattern.
    # Precompute lookup tables for neighbor configurations (anchor displacements) for each level [S1]
    # Implementation iterates over edges, computes r(x) and m(x), and adds neighbor edges [S1]
    neighbor_edges = []
    for (x0, x1) in E:
        r0, m0 = compute_region_and_mask(x0, model.encoder)
        r1, m1 = compute_region_and_mask(x1, model.encoder)
        # Perturb r according to zero pattern in m to find neighbors [S1]
        neighbor_edges.extend(get_neighbor_edges(r0, m0, model.encoder.lookup_tables))
        neighbor_edges.extend(get_neighbor_edges(r1, m1, model.encoder.lookup_tables))
    E.extend(neighbor_edges)
    
    # 5. Face Extraction
    # Determine valid faces from final sets V and E [S1]
    # A candidate edge formed by two intersection points is valid if:
    # a. Their sign vectors match on all non-zero entries (zeros are wildcards).
    # b. If a vertex pair shares at least two zero entries in their masks, they are connected [S1]
    # Construct triangles from these connected vertices.
    # Not given in the sources.
    faces = []
    for (v1, v2) in E:
        if sign_vectors_match(v1, v2, model.nu) and masks_share_two_zeros(v1, v2, model.encoder):
            faces.append((v1, v2))
    # Note: Triangulation logic is not provided in the sources.
    
    return V, faces

def compute_region_and_mask(x, encoder):
    # Compute grid integer position and fractional position [S2, unofficial]
    pos_scaled = x * (encoder.grid_resolution - 1)
    pos_grid_float = torch.floor(pos_scaled)
    pos_frac = pos_scaled - pos_grid_float
    # Determine cube indices and tetrahedron index via permutation sorting [S2, unofficial]
    perm = torch.argsort(pos_frac, dim=-1, descending=True, stable=True)
    enc_key = perm[:, 0]*9 + perm[:, 1]*3 + perm[:, 2]
    tet_idx = encoder.key_lut[enc_key]
    # Compute barycentric weights [S2, unofficial]
    A_sel = encoder.A_matrix[tet_idx]
    B = encoder.B_vector[tet_idx]
    weights = torch.bmm(A_sel, pos_frac.unsqueeze(-1)).squeeze(-1) + B
    # Compute region indicator and barycentric mask [S1]
    r = torch.cat([torch.floor(encoder.resolutions * x), tet_idx], dim=-1)
    m = (weights > encoder.epsilon_b).long()
    return r, m
```

## Subtopics

### [Tensorized Edge Construction from Planes](13262-tensorized-edge-construction-from-planes.md)
Computes intersection lines between pairs of planes sharing a common vertex in a tetrahedral mesh to extract the zero-level set of a continuous piecewise affine scalar field. It distinguishes itself from voxel-based methods like marching cubes by operating directly on analytic plane intersections, enabling exact zero-level set extraction without grid resolution artifacts [G].

## Operating characteristics
*   **Time Complexity:** Depends on the number of ReLU neurons and the complexity of the polyhedral complex [S1]. The edge subdivision algorithm processes boundaries sequentially, which can be expensive for deep networks with many neurons [S1]. However, the tensorized scheme for handling polyhedral structures enables efficient GPU implementation [S1].
*   **Memory Complexity:** Scales with the number of resolution levels $L$ and the model capacity [S2, unofficial]. Model capacity 'large' uses ~8 GB GPU memory, 'medium' ~1.5 GB, 'small' less [S2, unofficial].
*   **Performance:** Matches or surpasses existing grid-based encoders in reconstruction accuracy [S1]. On the Stanford dataset, the fraction of faces with minimum angle below 5 degrees is 11.83% for TetraSDF, compared to 10.05% for AM and 10.94% for TropicalNeRF [S1].
*   **Strengths:** Exact agreement with the learned zero-level set; preserves fine geometric detail without extraction error; handles high-frequency SDFs via multi-resolution encoder [S2, unofficial].
*   **Limitations:** Triangle regularity (minimum angle) is not optimized during extraction, potentially resulting in skinny triangles (11.83% < 5 degrees on Stanford dataset) [S1]. Requires custom CUDA extensions for efficient training and extraction [S2, unofficial].
*   **When to use:** When exact geometric fidelity to the neural SDF is required, and fine detail preservation is critical [G].
*   **When not to use:** When computational efficiency of extraction is paramount and some discretization error is acceptable (use Marching Cubes); when triangle regularity is strictly required without post-processing [S1].

## Background
TetraSDF was introduced by Seonghun Oh, Youngjung Uh, and Jin-Hwa Kim from Yonsei University, NAVER AI Lab, and Seoul National University [S1]. It addresses the limitations of Marching Cubes (discretization error) and plain ReLU MLPs (lack of high-frequency detail) by combining multi-resolution tetrahedral positional encoding with analytic isosurface extraction [S1]. The method extends the edge subdivision algorithm to operate jointly on encoder-induced polyhedral cells and ReLU MLP linear regions [S1].

## Sources
[S1] TetraSDF: Analytic Isosurface Extraction with Multi-resolution Tetrahedral Grid, https://arxiv.org/abs/2511.16273v4, fetched 2026-10-26
[S2] naver-ai/TetraSDF, https://github.com/naver-ai/TetraSDF, fetched 2026-10-27 (unofficial)
