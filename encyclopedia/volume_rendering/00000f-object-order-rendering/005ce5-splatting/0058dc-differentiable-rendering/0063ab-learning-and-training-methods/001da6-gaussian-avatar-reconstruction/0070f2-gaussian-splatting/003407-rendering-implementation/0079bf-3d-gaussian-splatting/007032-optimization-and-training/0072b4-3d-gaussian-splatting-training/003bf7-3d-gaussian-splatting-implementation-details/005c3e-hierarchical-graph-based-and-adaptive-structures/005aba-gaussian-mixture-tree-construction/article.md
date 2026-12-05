# Gaussian Mixture Tree Construction

Also called: Hierarchically Merging Gaussians

## Overview
Gaussian Mixture Tree (GMT) Construction is a probabilistic method for organizing 3D Gaussian primitives into a hierarchical tree structure to identify distinct 3D plane instances within a scene [S1]. The method recursively merges leaf nodes into parent nodes using Gaussian Mixture Models, creating a hierarchy where the root's children represent coherent planar surfaces [S1]. It explicitly uses Bhattacharya distance and learnable plane descriptors to merge nodes based on geometric and semantic planarity rather than raw spatial proximity or compression ratios [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of $N_s$ leaf nodes, where each leaf node $G_i$ represents a local cluster of Gaussian primitives [S1]. Each node $G_i$ has parameters: mean $\mu_i \in \mathbb{R}^3$, covariance $\Sigma_i \in \mathbb{R}^{3 \times 3}$, normal vector $n_i \in \mathbb{R}^3$, and plane descriptor $z_i \in \mathbb{R}^k$ (typically $k=3$) [S1].
*   **Output:** A set of merged plane nodes $G_s$ forming the GMT hierarchy, and the root node representing the entire scene [S1].

**Data Structures:**
*   **Leaf Node Cluster:** Raw optimized Gaussians are not used directly as leaves due to computational expense [S1]. Primitives are first grouped into local clusters, and each cluster serves as a single node $G_i$ with aggregated or representative $\mu_i, \Sigma_i$ [S1].
*   **Plane Node:** A node in the tree where each parent node $G_p(\mu_p, \Sigma_p)$ specifies a Gaussian distribution encompassing the center points of its children [S1].

**Parameters:**
*   $\epsilon_B$: Threshold for the Bhattacharya distance used in the merging criterion [S1]. Not given in the sources.
*   $\epsilon_z$: Threshold for the difference in cosine similarity between plane descriptors, used in the condition $1 - \langle z_i \cdot z_j \rangle \le \epsilon_z$ [S1]. Not given in the sources.

**Algorithm Steps:**
1.  Initialize level counter $L = 0$ and the set of plane nodes $G_s = \emptyset$ [S1].
2.  Iterate through each leaf node $i$ from $1$ to $N_s$:
    a. Check if node $i$ is already a descendant of any existing node in $G_s$ [S1]. If yes, skip to the next $i$ [S1].
    b. Iterate through each subsequent leaf node $j$ from $i+1$ to $N_s$:
        i. Check if node $j$ is already a descendant of any existing node in $G_s$ [S1]. If yes, skip to the next $j$ [S1].
        ii. Calculate the Bhattacharya distance $D_B(G_i, G_j)$ and the cosine similarity difference $1 - \langle z_i \cdot z_j \rangle$ [S1].
        iii. If $D_B(G_i, G_j) \le \epsilon_B$ AND $1 - \langle z_i \cdot z_j \rangle \le \epsilon_z$:
            *   Merge $G_i$ and $G_j$ into a parent node $G_{ij}^p(\mu_p, \Sigma_p)$ using the Gaussian Mixture Model formulas below [S1].
            *   Update $G_i \leftarrow G_{ij}^p$ [S1].
            *   Break the inner loop (stop checking further $j$ for this $i$) [S1].
    c. Insert the final $G_i$ into $G_s$ [S1].
    d. Increment $L \leftarrow L + 1$ [S1].

**Formulas:**
The merging of two Gaussians $G_i(\mu_i, \Sigma_i)$ and $G_j(\mu_j, \Sigma_j)$ into a parent $G_p(\mu_p, \Sigma_p)$ is defined as [S1]:

$$
\mathbf{\Sigma}_p = \mathbf{\Sigma}_j \cdot (\mathbf{\Sigma}_i + \mathbf{\Sigma}_j)^{-1} \cdot \mathbf{\Sigma}_i
$$

$$
\mathbf{\mu}_p = \mathbf{\Sigma}_j \cdot (\mathbf{\Sigma}_i + \mathbf{\Sigma}_j)^{-1} \cdot \mathbf{\mu}_i + \mathbf{\Sigma}_i \cdot (\mathbf{\Sigma}_i + \mathbf{\Sigma}_j)^{-1} \cdot \mathbf{\mu}_j
$$

The Bhattacharya distance $D_B(G_i, G_j)$ used as a merging criterion is [S1]:

$$
D_B(G_i, G_j) = \frac{1}{8}(\mathbf{\mu}_i - \mathbf{\mu}_j)^{T}\mathbf{\Sigma}^{-1}(\mathbf{\mu}_i - \mathbf{\mu}_j) + \frac{1}{2}\ln \left( \frac{\det \mathbf{\Sigma}}{\sqrt{\det \mathbf{\Sigma}_i \det \mathbf{\Sigma}_j}} \right)
$$

where $\mathbf{\Sigma} = (\mathbf{\Sigma}_i + \mathbf{\Sigma}_j)/2$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def construct_gaussian_mixture_tree(leaf_nodes, epsilon_b, epsilon_z):
    """
    Constructs a Gaussian Mixture Tree from leaf nodes.
    
    Args:
        leaf_nodes: List of dicts, each containing 'mu' (3,), 'Sigma' (3,3), 
                    'z' (k,), and 'is_merged' (bool).
        epsilon_b: Float, Bhattacharya distance threshold.
        epsilon_z: Float, Cosine similarity difference threshold.
        
    Returns:
        plane_nodes: List of merged plane nodes.
    """
    plane_nodes = []
    n = len(leaf_nodes)
    merged = [False] * n
    
    for i in range(n):
        if merged[i]:
            continue
            
        current = leaf_nodes[i]
        
        for j in range(i + 1, n):
            if merged[j]:
                continue
                
            # Compute Bhattacharya distance
            sigma_avg = add_matrices(current['Sigma'], leaf_nodes[j]['Sigma'])
            sigma_avg = scale_matrix(sigma_avg, 0.5)
            diff_mu = sub_vectors(current['mu'], leaf_nodes[j]['mu'])
            inv_sigma_avg = inverse_matrix(sigma_avg)
            term1 = dot_product(diff_mu, multiply_matrix_vector(inv_sigma_avg, diff_mu))
            term1 = scale_scalar(term1, 0.125)
            det_avg = determinant(sigma_avg)
            det_i = determinant(current['Sigma'])
            det_j = determinant(leaf_nodes[j]['Sigma'])
            term2 = 0.5 * math.log(det_avg / math.sqrt(det_i * det_j))
            db_dist = term1 + term2
            
            # Compute cosine similarity difference
            z_curr = normalize_vector(current['z'])
            z_j = normalize_vector(leaf_nodes[j]['z'])
            cosine_diff = 1.0 - dot_product(z_curr, z_j)
            
            # Check merging criteria
            if db_dist <= epsilon_b and cosine_diff <= epsilon_z:
                # Merge current and leaf_nodes[j]
                sigma_sum = add_matrices(current['Sigma'], leaf_nodes[j]['Sigma'])
                inv_sigma_sum = inverse_matrix(sigma_sum)
                
                # New Sigma: Sigma_j @ inv(Sigma_i + Sigma_j) @ Sigma_i
                current['Sigma'] = multiply_matrices(leaf_nodes[j]['Sigma'], 
                                                     multiply_matrices(inv_sigma_sum, current['Sigma']))
                
                # New Mu: Sigma_j @ inv(Sigma_i + Sigma_j) @ mu_i + Sigma_i @ inv(Sigma_i + Sigma_j) @ mu_j
                current['mu'] = add_vectors(
                    multiply_matrix_vector(leaf_nodes[j]['Sigma'], multiply_matrices(inv_sigma_sum, current['mu'])),
                    multiply_matrix_vector(current['Sigma'], multiply_matrices(inv_sigma_sum, leaf_nodes[j]['mu']))
                )
                
                merged[j] = True
                break
        
        plane_nodes.append(current)
        
    return plane_nodes

# Standard linear algebra helpers (defined for self-containment)
def add_matrices(A, B): return [[A[r][c] + B[r][c] for c in range(3)] for r in range(3)]
def scale_matrix(A, s): return [[A[r][c] * s for c in range(3)] for r in range(3)]
def sub_vectors(a, b): return [a[k] - b[k] for k in range(3)]
def dot_product(a, b): return sum(a[k] * b[k] for k in range(len(a)))
def multiply_matrix_vector(M, v): return [sum(M[r][c] * v[c] for c in range(3)) for r in range(3)]
def multiply_matrices(A, B): return [[sum(A[r][k] * B[k][c] for k in range(3)) for c in range(3)] for r in range(3)]
def scale_scalar(v, s): return v * s
def normalize_vector(v): norm = math.sqrt(sum(x*x for x in v)); return [x/norm for x in v]
def determinant(M): return (M[0][0]*(M[1][1]*M[2][2]-M[1][2]*M[2][1]) - M[0][1]*(M[1][0]*M[2][2]-M[1][2]*M[2][0]) + M[0][2]*(M[1][0]*M[2][1]-M[1][1]*M[2][0]))
def inverse_matrix(M):
    det = determinant(M)
    if det == 0: raise ValueError("Singular matrix")
    inv_det = 1.0 / det
    return [[(M[1][1]*M[2][2]-M[1][2]*M[2][1])*inv_det, (M[0][2]*M[2][1]-M[0][1]*M[2][2])*inv_det, (M[0][1]*M[1][2]-M[0][2]*M[1][1])*inv_det],
            [(M[1][2]*M[2][0]-M[1][0]*M[2][2])*inv_det, (M[0][0]*M[2][2]-M[0][2]*M[2][0])*inv_det, (M[0][2]*M[1][0]-M[0][0]*M[1][2])*inv_det],
            [(M[1][0]*M[2][1]-M[1][1]*M[2][0])*inv_det, (M[0][1]*M[2][0]-M[0][0]*M[2][1])*inv_det, (M[0][0]*M[1][1]-M[0][1]*M[1][0])*inv_det]]
def add_vectors(a, b): return [a[k] + b[k] for k in range(len(a))]
```

**Edge Cases and Pitfalls:**
*   **Singular Covariance:** The inversion of $\Sigma_i + \Sigma_j$ and $\Sigma$ in the Bhattacharya distance requires non-singular matrices [S1]. If the sum is singular, the merge should be skipped or the covariance regularized [G].
*   **Descriptor Update:** The source defines $\mu_p$ and $\Sigma_p$ for the parent but does not explicitly define how the plane descriptor $z_p$ or normal $n_p$ are computed from children $z_i, z_j$ and $n_i, n_j$ [S1]. This is a gap for implementation [G].
*   **Leaf Node Definition:** Raw Gaussians are not used as leaves; they must be pre-clustered [S1]. The clustering method is not detailed in this article [S1].

## Subtopics

### TraGraph-GS
Uses graph connectivity based on spatial proximity and surface manifold intersection for deformation [S1, TraGraph-GS](14454-tragraph-gs.md). It sets itself apart by enabling Laplacian deformation and region segmentation rather than hierarchical merging [S1, TraGraph-GS](14454-tragraph-gs.md). Choose it when surface-aware deformation or segmentation is required [S1, TraGraph-GS](14454-tragraph-gs.md).

### FlexGS
Adapts Gaussian parameters dynamically based on zoom level for compression [S1, FlexGS](16110-flexgs.md). It sets itself apart by using adaptive transformation rather than probabilistic tree construction [S1, FlexGS](16110-flexgs.md). Choose it when resolution-dependent compression is the primary goal [S1, FlexGS](16110-flexgs.md).

### Mipmap-GS
Uses multi-resolution representations of Gaussians for efficient rendering [S1, Mipmap-GS](16893-mipmap-gs.md). It sets itself apart by generating mipmaps of Gaussian parameters rather than merging nodes into a tree [S1, Mipmap-GS](16893-mipmap-gs.md). Choose it when rendering performance across varying camera distances is critical [S1, Mipmap-GS](16893-mipmap-gs.md).

### Hierarchical Anchor Coupling
Couples anchors in a hierarchy for deformation [S1, Hierarchical Anchor Coupling](17260-hierarchical-anchor-coupling.md). It sets itself apart by using anchor-based coupling rather than Gaussian Mixture Model merging [S1, Hierarchical Anchor Coupling](17260-hierarchical-anchor-coupling.md). Choose it when structured deformation fields are needed [S1, Hierarchical Anchor Coupling](17260-hierarchical-anchor-coupling.md).

### Self-Organizing Gaussian Grids
Organizes Gaussians into a grid structure [S1, Self-Organizing Gaussian Grids](19022-self-organizing-gaussian-grids.md). It sets itself apart by using a fixed grid topology rather than a probabilistic tree [S1, Self-Organizing Gaussian Grids](19022-self-organizing-gaussian-grids.md). Choose it when spatial indexing via grids is preferred [S1, Self-Organizing Gaussian Grids](19022-self-organizing-gaussian-grids.md).

### Laplacian Frequency Hierarchies
Uses frequency-based hierarchies for optimization [S1, Laplacian Frequency Hierarchies](20304-laplacian-frequency-hierarchies.md). It sets itself apart by operating in the frequency domain rather than spatial/planar merging [S1, Laplacian Frequency Hierarchies](20304-laplacian-frequency-hierarchies.md). Choose it when frequency-domain optimization is required [S1, Laplacian Frequency Hierarchies](20304-laplacian-frequency-hierarchies.md).

### Surface-Aware Splat Graph Construction
Builds graphs based on surface awareness [S1, Surface-Aware Splat Graph Construction](22007-surface-aware-splat-graph-construction.md). It sets itself apart by constructing splat graphs rather than a Gaussian mixture tree [S1, Surface-Aware Splat Graph Construction](22007-surface-aware-splat-graph-construction.md). Choose it when surface-aware rendering is the priority [S1, Surface-Aware Splat Graph Construction](22007-surface-aware-splat-graph-construction.md).

### Multi-Level Gaussian Caching Pipeline
Caches Gaussians at multiple levels for performance [S1, Multi-Level Gaussian Caching Pipeline](23421-multi-level-gaussian-caching-pipeline.md). It sets itself apart by using caching for performance rather than identifying plane instances via merging [S1, Multi-Level Gaussian Caching Pipeline](23421-multi-level-gaussian-caching-pipeline.md). Choose it when rendering speed via caching is critical [S1, Multi-Level Gaussian Caching Pipeline](23421-multi-level-gaussian-caching-pipeline.md).

## Operating characteristics
*   **Time Complexity:** The algorithm involves nested loops over $N_s$ leaf nodes, resulting in a worst-case time complexity of $O(N_s^2)$ due to pairwise checking and merging [S1].
*   **Memory Complexity:** Requires storing the tree structure and parameters for each node, with the total number of nodes decreasing as merges occur [S1].
*   **Strengths:** Explicitly identifies distinct 3D plane instances, enabling semantic understanding and potentially better compression or deformation for planar surfaces [S1].
*   **Limitations:** Computationally expensive if $N_s$ is large, requires pre-clustering of Gaussians, and requires learning of plane descriptors and normals [S1].
*   **When to use:** When semantic plane identification is required for downstream tasks like deformation or segmentation [S1].
*   **When not to use:** When real-time rendering of raw Gaussians is the only goal without semantic analysis [S1].

## Background
The Gaussian Mixture Tree was proposed in "Planar Gaussian Splatting" (2025) to identify distinct 3D plane instances by modeling the 3D scene recursively from leaf nodes to the root node using Gaussian Mixture Models [S1]. It builds on the concept of 3D Gaussian Splatting but adds a probabilistic hierarchical structure to capture planar geometry [S1].

## Sources
[S1] Planar Gaussian Splatting, https://doi.org/10.1109/wacv61041.2025.00863, fetched 2026-10-26
