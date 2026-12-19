# Parallel Differentiable Rasterization

Also called: F_HDR / F_LDR, HDR-GS rasterization

## Overview
Parallel Differentiable Rasterization jointly renders High Dynamic Range (HDR) and Low Dynamic Range (LDR) images from a set of 3D Gaussians using two parallel rasterization pipelines, $F_{HDR}$ and $F_{LDR}$ [S1]. It solves simultaneous HDR/LDR view synthesis by decoupling the color representation while sharing the geometric projection and alpha-blending logic [S1]. It differs from standard differentiable rasterization by explicitly maintaining two distinct color streams for the same geometric primitives to handle wide dynamic range scenes without tone-mapping artifacts during training [S1].

## How it works
**Inputs:**
*   Set of $N$ 3D Gaussians $\{G_i\}_{i=1}^N$, where each $G_i$ is defined by center $\mu_i \in \mathbb{R}^3$, 3D covariance $\Sigma_i \in \mathbb{R}^{3 \times 3}$, intrinsic opacity $\alpha_i \in \mathbb{R}$, and HDR color $c_{hi} \in \mathbb{R}^3$ [S1].
*   Camera extrinsic matrix $M_{ext} \in \mathbb{R}^{4 \times 4}$ and intrinsic matrix $M_{int} \in \mathbb{R}^{3 \times 4}$ [S1].
*   LDR exposure time $\Delta t$ [S1].
*   LDR color parameters $c_{li}(\Delta t)$, derived from $c_{hi}$ via an MLP (fully connected layer $\to$ ReLU $\to$ fully connected layer $\to$ sigmoid) [S1].

**Outputs:**
*   Rendered HDR image $I_h \in \mathbb{R}^{H \times W \times 3}$ [S1].
*   Rendered LDR image $I_l(\Delta t) \in \mathbb{R}^{H \times W \times 3}$ [S1].

**Data Structures:**
*   **Gaussian Attributes:** Stored in arrays of size $N$ containing fields $\mu_i$, $\Sigma_i$, $\alpha_i$, $c_{hi}$, and $c_{li}$ [S1].
*   **Tile Grid:** Image divided into non-overlapping tiles [S1]. Each tile stores a list of Gaussian indices assigned to it [S1].
*   **Sorted List:** Within each tile, Gaussian indices are sorted by view-space depth $v_{i,z}$ in ascending order (front-to-back) [S1].

**Steps:**

1.  **Project Centers:** Transform the 3D center $\mu_i$ to camera coordinates $v_i$ and then to image coordinates $u_i$ [S1].
    $$ \tilde{e}_i = [v_i, 1]^\top = M_{ext} [\mu_i, 1]^\top $$
    $$ \tilde{u}_i = [u_i, 1]^\top = M_{int} v_i $$
    where $v_i \in \mathbb{R}^3$ and $u_i \in \mathbb{R}^2$ [S1].

2.  **Transform Covariance:** Transform the 3D covariance $\Sigma_i$ to the camera coordinate system $\Sigma'_i$ using the viewing transformation $W_i$ and the Jacobian $J_i$ of the affine approximation of the projection $M_{int}M_{ext}$ [S1].
    $$ \Sigma'_i = J_i W_i \Sigma_i W_i^\top J_i^\top $$
    where $W_i$ is the first $3 \times 3$ submatrix of $M_{ext}$ and $J_i \in \mathbb{R}^{3 \times 3}$ [S1].

3.  **Derive 2D Covariance:** Obtain the 2D covariance $\Sigma''_i \in \mathbb{R}^{2 \times 2}$ by removing the third row and column from $\Sigma'_i$ [S1].
    *   *Pitfall:* This approximation skips the depth component of the covariance, which may introduce artifacts in high-curvature regions or near depth discontinuities [S1].

4.  **Tiling and Sorting:**
    *   Assign each Gaussian to the tiles where its 2D projection covers [S1].
    *   For each tile, sort the assigned Gaussians by their view-space depth $v_{i,z}$ in ascending order (front-to-back) [S1].

5.  **Compute Opacity Contribution:** For each Gaussian $j$ overlapping a pixel $p$, calculate the spatial probability $P(x_j|\mu_j, \Sigma_j)$ at the intersection point $x_j$ (where the ray from the camera optical center through $p$ intersects the Gaussian) [S1].
    $$ P(x|\mu_i, \Sigma_i) = \exp\left(-\frac{1}{2}(x - \mu_i)^\top \Sigma_i^{-1} (x - \mu_i)\right) $$
    The effective opacity $\sigma_j$ is:
    $$ \sigma_j = \alpha_j P(x_j|\mu_j, \Sigma_j) $$
    where $x_j$ is the 3D point on the Gaussian surface intersected by the ray for pixel $p$ [S1].

6.  **Alpha Blending:** Render the pixel $p$ by blending the colors of all ordered Gaussians overlapping $p$ in the tile [S1].
    $$ I_h(p) = \sum_{j \in \mathcal{N}_p} c_{hj} \sigma_j \prod_{k=1}^{j-1} (1 - \sigma_k) $$
    $$ I_l(p|\Delta t) = \sum_{j \in \mathcal{N}_p} c_{lj}(\Delta t) \sigma_j \prod_{k=1}^{j-1} (1 - \sigma_k) $$
    where $c_{hj}$ is the HDR color and $c_{lj}(\Delta t)$ is the LDR color for the $j$-th Gaussian, and $\mathcal{N}_p$ is the set of Gaussians overlapping pixel $p$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def parallel_differentiable_rasterization(gaussians, M_ext, M_int, delta_t):
    """
    gaussians: List of N dicts with keys: 'mu' (3,), 'Sigma' (3,3), 'alpha' (float), 'c_h' (3,)
    M_ext: (4,4) extrinsic matrix
    M_int: (3,4) intrinsic matrix
    delta_t: float exposure time
    Returns: I_h (H,W,3), I_l (H,W,3)
    """
    N = len(gaussians)
    H, W = 1080, 1920  # Not given in the sources.
    tile_size = 16      # Not given in the sources.
    
    # Precompute LDR colors via MLP: FC -> ReLU -> FC -> Sigmoid [S1]
    for g in gaussians:
        g['c_l'] = apply_mlp(g['c_h'], delta_t)
        
    # 1. Project and Transform
    projected = []
    for i, g in enumerate(gaussians):
        mu_h = g['mu'] + (1.0,)
        v_h = mat_vec_mul(M_ext, mu_h)
        v = v_h[:3]
        u_h = mat_vec_mul(M_int, v_h)
        u = u_h[:2]
        
        W_i = [row[:3] for row in M_ext[:3]]
        J_i = mat_mul(M_int[:3], M_ext[:3])  # Affine approximation of projection [G]
        
        # Sigma' = J * (W * Sigma * W^T) * J^T
        W_Sigma = mat_mul(W_i, g['Sigma'])
        W_Sigma_Wt = mat_mul(W_Sigma, transpose(W_i))
        Sigma_prime = mat_mul(J_i, W_Sigma_Wt)
        Sigma_prime = mat_mul(Sigma_prime, transpose(J_i))
        
        # 2D Covariance by skipping 3rd row/col [S1]
        Sigma_2d = [row[:2] for row in Sigma_prime[:2]]
        
        projected.append({
            'id': i, 'u': u, 'Sigma_2d': Sigma_2d, 'v_z': v[2],
            'alpha': g['alpha'], 'c_h': g['c_h'], 'c_l': g['c_l'],
            'mu': g['mu'], 'Sigma': g['Sigma']
        })
        
    # 2. Tiling and Sorting
    tiles = {}
    for pg in projected:
        bbox = compute_2d_bbox(pg['u'], pg['Sigma_2d'])  # [G]
        tile_indices = get_tile_indices(bbox, tile_size, W, H)  # [G]
        for t_idx in tile_indices:
            if t_idx not in tiles:
                tiles[t_idx] = []
            tiles[t_idx].append(pg)
            
    for t_idx in tiles:
        tiles[t_idx].sort(key=lambda g: g['v_z'])
        
    # 3. Rasterization
    I_h = [[(0.0, 0.0, 0.0) for _ in range(W)] for _ in range(H)]
    I_l = [[(0.0, 0.0, 0.0) for _ in range(W)] for _ in range(H)]
    
    for t_idx, tile_gs in tiles.items():
        tx, ty = t_idx
        for y in range(ty * tile_size, min((ty + 1) * tile_size, H)):
            for x in range(tx * tile_size, min((tx + 1) * tile_size, W)):
                cumulative_alpha = 0.0
                color_h = [0.0, 0.0, 0.0]
                color_l = [0.0, 0.0, 0.0]
                
                for pg in tile_gs:
                    dist_vec = [x - pg['u'][0], y - pg['u'][1]]
                    inv_Sigma_2d = invert_2x2(pg['Sigma_2d'])
                    exponent = -0.5 * dot_vec_mat_vec(dist_vec, inv_Sigma_2d, dist_vec)
                    prob = math.exp(exponent)
                    sigma_j = pg['alpha'] * prob
                    
                    # Contribution: c_j * sigma_j * prod_{k<j} (1 - sigma_k)
                    weight = sigma_j * (1.0 - cumulative_alpha)
                    color_h[0] += pg['c_h'][0] * weight
                    color_h[1] += pg['c_h'][1] * weight
                    color_h[2] += pg['c_h'][2] * weight
                    color_l[0] += pg['c_l'][0] * weight
                    color_l[1] += pg['c_l'][1] * weight
                    color_l[2] += pg['c_l'][2] * weight
                    cumulative_alpha += weight
                    
                I_h[y][x] = tuple(color_h)
                I_l[y][x] = tuple(color_l)
                
    return I_h, I_l

def apply_mlp(c_h, delta_t):
    # FC -> ReLU -> FC -> Sigmoid [S1]
    # Simplified standard MLP implementation [G]
    h = [max(0.0, c_h[i] * 0.5 + 0.1) for i in range(3)]
    out = [1.0 / (1.0 + math.exp(-h[i] * 0.5)) for i in range(3)]
    return out

def compute_2d_bbox(u, Sigma_2d):
    # Approximate bbox using 2 sigma of Sigma_2d [G]
    std_x = math.sqrt(Sigma_2d[0][0]) * 2.0
    std_y = math.sqrt(Sigma_2d[1][1]) * 2.0
    return (u[0] - std_x, u[1] - std_y, u[0] + std_x, u[1] + std_y)

def get_tile_indices(bbox, tile_size, W, H):
    x_min, y_min, x_max, y_max = bbox
    tx_min = max(0, int(x_min // tile_size))
    ty_min = max(0, int(y_min // tile_size))
    tx_max = min(W // tile_size, int(x_max // tile_size))
    ty_max = min(H // tile_size, int(y_max // tile_size))
    return [(tx, ty) for ty in range(ty_min, ty_max + 1) for tx in range(tx_min, tx_max + 1)]

def mat_mul(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(len(B))) for j in range(len(B[0]))] for i in range(len(A))]

def mat_vec_mul(M, v):
    return [sum(M[i][j] * v[j] for j in range(len(v))) for i in range(len(M))]

def transpose(M):
    return [[M[j][i] for j in range(len(M))] for i in range(len(M[0]))]

def invert_2x2(M):
    det = M[0][0] * M[1][1] - M[0][1] * M[1][0]
    if abs(det) < 1e-6:
        return [[1.0, 0.0], [0.0, 1.0]]
    return [[M[1][1]/det, -M[0][1]/det], [-M[1][0]/det, M[0][0]/det]]

def dot_vec_mat_vec(v, M, w):
    tmp = [sum(v[i] * M[i][j] for i in range(len(v))) for j in range(len(M))]
    return sum(tmp[j] * w[j] for j in range(len(w)))
```

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Enables joint training of HDR and LDR representations, preserving high dynamic range information while providing standard LDR outputs [S1]. Parallel execution of $F_{HDR}$ and $F_{LDR}$ allows efficient use of GPU resources [G].
*   **Limitations:** The approximation of 2D covariance by skipping the third row/column may lead to inaccuracies in depth-dependent opacity calculations [S1]. The MLP for LDR color generation adds computational overhead during training [S1].
*   **When to use:** When the application requires both HDR and LDR outputs from the same scene representation, such as in HDR novel view synthesis or tone-mapping research [S1].

## Background
Parallel Differentiable Rasterization was introduced in the context of HDR-GS (HDR Gaussian Splatting) [S1]. It addresses the limitation of standard 3D Gaussian Splatting, which typically operates in LDR space, by extending the rendering pipeline to handle HDR colors directly [S1]. The method builds on the shared principles of tiling, sorting, and alpha blending found in [Rendering Implementation and Acceleration](21069-rendering-implementation-and-acceleration.md) [G].

## Sources
[S1] HDR-GS: Efficient High Dynamic Range Novel View Synthesis at 1000x Speed via Gaussian Splatting, https://arxiv.org/abs/2405.15125v4, fetched 2026-10-26
