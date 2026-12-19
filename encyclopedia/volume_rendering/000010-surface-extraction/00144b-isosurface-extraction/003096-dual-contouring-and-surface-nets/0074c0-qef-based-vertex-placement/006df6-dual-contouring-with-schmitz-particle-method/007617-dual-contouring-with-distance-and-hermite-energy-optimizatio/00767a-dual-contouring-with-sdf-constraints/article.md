# Dual Contouring with SDF constraints


## Overview
Dual Contouring with SDF constraints is a surface extraction method that reconstructs a quad mesh from Signed Distance Function (SDF) data by minimizing a combined energy function that enforces consistency with both Hermite data (normals and positions) and direct SDF values at sample points [S1]. It builds on [Dual Contouring with Distance and Hermite Energy Optimization](23404-dual-contouring-with-distance-and-hermite-energy-optimizatio.md) by replacing the global geometric flow with a local quadratic programming approach that explicitly incorporates SDF constraints into the vertex optimization per cell, yielding higher fidelity to the underlying distance field [S1].

## How it works
**Inputs:**
- A regular grid of Signed Distance Function (SDF) values [S1].
- Hermite data for each cell $c_i$, consisting of $N_H$ Hermite samples, where each sample $j$ provides a normal $\mathbf{n}_j$, a position $\mathbf{h}_j$, and a target value $q_j$ [S1].
- SDF data points assigned to cell $c_i$, with count $N_d$ [S1]. Each SDF sample $j$ provides a position $\mathbf{d}_j$ (the location of the sample) and a value $q_j$ [S1].
- A regularization weight $\mu$ [S1].
- A Hermite consistency weight $w_H$ [S1].
- An initial vertex position $\mathbf{x}^r$ for the cell [S1].

**Outputs:**
- A single vertex position $\mathbf{x}$ for each cell $c_i$ [S1].
- The connectivity of the quad mesh is determined by the standard dual contouring topology [G].

**Data Structures:**
For each cell $c_i$, the method constructs a linear system $Q \mathbf{x} = c$ of size $(N_H + N_d + 3) \times 3$ [S1]. The matrix $Q$ and vector $c$ are built by vertically stacking components for Hermite data, SDF data, and regularization [S1].

1.  **Hermite Component:**
    -   $Q_{dc} \in \mathbb{R}^{N_H \times 3}$: Each row $j$ is $w_H \mathbf{n}_j^T$ [S1].
    -   $c_{dc} \in \mathbb{R}^{N_H}$: Each element $j$ is $w_H \mathbf{n}_j^T \mathbf{h}_j$ [S1].

2.  **SDF Component:**
    -   $Q_d \in \mathbb{R}^{N_d \times 3}$: Denoted as $A_d^r$ in the source. Each row $j$ is $\alpha \cdot \mathbf{d}_j^T$, where $\alpha$ is the barycentric coordinate of $\mathbf{t}_j^r$ with respect to the current vertex position $\mathbf{x}^r$ [S1].
    -   $c_d \in \mathbb{R}^{N_d}$: Denoted as $b_d^r$ in the source. Each element $j$ is $q_j \cdot \mathbf{d}_j - \beta \mathbf{h}_j \cdot \mathbf{d}_j - \gamma \mathbf{p}_j \cdot \mathbf{d}_j$, where $\beta$ and $\gamma$ are the barycentric coordinates of $\mathbf{t}_j^r$ corresponding to $\mathbf{h}_j$ and $\mathbf{p}_j$ respectively [S1].

3.  **Regularization Component:**
    -   $Q_\mu \in \mathbb{R}^{3 \times 3}$: $\sqrt{\mu} I_3$ [S1].
    -   $c_\mu \in \mathbb{R}^3$: $\sqrt{\mu} \mathbf{x}^r$ [S1].

**Step-by-Step Procedure:**

1.  For each cell $c_i$:
    a. Initialize the current vertex position $\mathbf{x}^r$ (e.g., from a previous iteration or initial guess like the cell center) [G].
    b. Construct the matrix $Q$ by vertically stacking $Q_{dc}$, $Q_d$, and $Q_\mu$ [S1].
    c. Construct the vector $c$ by vertically stacking $c_{dc}$, $c_d$, and $c_\mu$ [S1].
    d. Solve the linear system $Q \mathbf{x} = c$ for $\mathbf{x}$ using the least-squares approach described in Ju et al. [2002] Sec. 2.3 [S1].
    e. Update $\mathbf{x}^r \leftarrow \mathbf{x}$ [S1].

2.  Output the final $\mathbf{x}$ for each cell [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def solve_dual_contouring_sdf_constraints(cell_hermite_data, cell_sdf_data, mu, w_H, initial_vertex):
    """
    Solves for the vertex position in a single cell using SDF constraints.
    
    Args:
        cell_hermite_data: List of dicts for N_H Hermite samples.
                           Each dict: {'n': normal (3,), 'h': position (3,), 'q': value (float)}
        cell_sdf_data: List of dicts for N_d SDF samples.
                       Each dict: {'d': position vector (3,), 'q': SDF value (float), 
                                   'alpha': weight (float), 'beta': weight (float), 'gamma': weight (float),
                                   'h_ref': reference Hermite position (3,), 'p_ref': reference position (3,)}
        mu: Regularization weight.
        w_H: Hermite consistency weight.
        initial_vertex: Initial guess for vertex position (3,).
        
    Returns:
        vertex: Optimized vertex position (3,).
    """
    N_H = len(cell_hermite_data)
    N_d = len(cell_sdf_data)
    
    # Build Q_dc and c_dc
    Q_dc = np.zeros((N_H, 3))
    c_dc = np.zeros(N_H)
    
    for j in range(N_H):
        n_j = cell_hermite_data[j]['n']
        h_j = cell_hermite_data[j]['h']
        Q_dc[j] = w_H * n_j
        c_dc[j] = w_H * np.dot(n_j, h_j)
        
    # Build Q_d and c_d
    Q_d = np.zeros((N_d, 3))
    c_d = np.zeros(N_d)
    
    for j in range(N_d):
        d_j = cell_sdf_data[j]['d']
        q_j = cell_sdf_data[j]['q']
        alpha = cell_sdf_data[j]['alpha']
        beta = cell_sdf_data[j]['beta']
        gamma = cell_sdf_data[j]['gamma']
        h_j_ref = cell_sdf_data[j]['h_ref']
        p_j_ref = cell_sdf_data[j]['p_ref']
        
        # Pitfall: When alpha = 0, set alpha = 1, beta = 0, gamma = 0
        if alpha == 0.0:
            alpha = 1.0
            beta = 0.0
            gamma = 0.0
            
        Q_d[j] = alpha * d_j
        
        # c_d formula per source: q_j * d_j - beta * h_j . d_j - gamma * p_j . d_j
        c_d[j] = q_j * d_j - beta * np.dot(h_j_ref, d_j) - gamma * np.dot(p_j_ref, d_j)
            
    # Build Q_mu and c_mu
    Q_mu = np.sqrt(mu) * np.eye(3)
    c_mu = np.sqrt(mu) * initial_vertex
    
    # Stack
    Q = np.vstack([Q_dc, Q_d, Q_mu])
    c = np.concatenate([c_dc, c_d, c_mu])
    
    # Solve Q x = c using least squares (Ju et al. [2002] approach)
    vertex, _, _, _ = np.linalg.lstsq(Q, c, rcond=None)
    
    return vertex
```

**Parameters:**
- $\mu$: Regularization weight. Typical value not given in the sources [S1].
- $w_H$: Hermite consistency weight. Typical value not given in the sources [S1].

**Edge Cases and Pitfalls:**
- When $\alpha = 0$, set $\alpha = 1$, $\beta = 0$, and $\gamma = 0$ to avoid numerical locking by encouraging the vertex to move towards or away from the sphere [S1].

## Operating characteristics
**Time and Memory Complexity:**
- Per-cell: Solving a linear system of size $(N_H + N_d + 3) \times 3$ [S1]. Complexity is $O(N_H + N_d)$ per cell [G].
- Total: $O(V \cdot (N_H + N_d))$ where $V$ is the number of cells [G].

**Measured Performance:**
- On 55 random shapes from the ABC dataset:
    - Resolution $50^3$: Chamfer error $2.958 \times 10^{-3}$, Hausdorff error $2.97 \times 10^{-2}$, Edge chamfer error $0.03787$, SDF energy $1.074 \times 10^{-5}$, #Vertices $3.4k$ [S1].
    - Resolution $100^3$: Chamfer error $0.7788 \times 10^{-3}$, Hausdorff error $1.221 \times 10^{-2}$, Edge chamfer error $0.02622$, SDF energy $0.05776 \times 10^{-5}$, #Vertices $14k$ [S1].
    - Resolution $150^3$: Chamfer error $0.4432 \times 10^{-3}$, Hausdorff error $0.7037 \times 10^{-2}$, Edge chamfer error $0.01684$, SDF energy $0.241 \times 10^{-5}$, #Vertices $32k$ [S1].
    - Resolution $200^3$: Chamfer error $0.4576 \times 10^{-3}$, Hausdorff error $0.6741 \times 10^{-2}$, Edge chamfer error $0.01599$, SDF energy $0.4359 \times 10^{-5}$, #Vertices $57k$ [S1].
- On 10 smooth shapes (Sellán et al. [2024]):
    - Resolution $50^3$: Chamfer error $9.479 \times 10^{-3}$, Hausdorff error $6.58 \times 10^{-2}$, Edge chamfer error $0.1601$, SDF energy $9.801 \times 10^{-5}$, #Vertices $2.5k$ [S1].
    - Resolution $100^3$: Chamfer error $3.804 \times 10^{-3}$, Hausdorff error $4.745 \times 10^{-2}$, Edge chamfer error $0.1457$, SDF energy $6.346 \times 10^{-5}$, #Vertices $11k$ [S1].
    - Resolution $150^3$: Chamfer error $2.811 \times 10^{-3}$, Hausdorff error $3.95 \times 10^{-2}$, Edge chamfer error $0.1064$, SDF energy $6.072 \times 10^{-5}$, #Vertices $25k$ [S1].

**Strengths and Limitations:**
- Yields the best results in all but two instances compared to [Ju et al. 2002], [Sellán et al. 2024], [Kohlbrenner and Alexa 2025a], [Kohlbrenner and Alexa 2025b], and [Lorensen and Cline 1987] on the ABC dataset [S1].
- Scaling: Vertex count increases with resolution [S1].

## Background
The method is described in [S1] Dual Contouring of Signed Distance Data. It builds on the work of Ju et al. [2002] for solving the linear system [S1].

## Sources
[S1] Dual Contouring of Signed Distance Data, https://arxiv.org/pdf/2604.00157, fetched 2026-10-26
