# Dictionary Fields

Also called: DiF (Dictionary Factorization), Dictionary Factorization, Factor Fields

## Overview
Dictionary Fields (DiF) is a neural field representation that factorizes a continuous signal into a spatially varying coefficient field and a shared global basis field [S2, unofficial]. It solves the problem of balancing reconstruction quality with memory efficiency and training speed by separating global structural patterns from local spatial variations [S1]. It is a specific two-factor instance of the broader Factor Fields framework [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A continuous coordinate vector $\mathbf{x} \in \mathbb{R}^D$ (typically $D=3$ for 3D space) [S2, unofficial].
*   **Output:** An approximated signal vector $\hat{\mathbf{s}}(\mathbf{x}) \in \mathbb{R}^Q$ (e.g., $Q=4$ for density and RGB color in radiance fields) [S2, unofficial].

**Data Structures:**
The model consists of three main components with parameters $\theta = \{\theta_c, \theta_b, \theta_P\}$:
1.  **Coefficient Field ($\mathbf{c}$):** A field $\mathbf{c}: \mathbb{R}^D \rightarrow \mathbb{R}^K$ that varies spatially, stored as uniform grids with resolution $M^c$ constant across all levels [S2, unofficial].
2.  **Basis Field ($\mathbf{b}$):** A field $\mathbf{b}: \mathbb{R}^B \rightarrow \mathbb{R}^K$ representing global commonalities, stored as uniform grids with linearly increasing resolutions $M_l^b$ across $L$ levels [S2, unofficial].
3.  **Projection Function ($\mathcal{P}$):** A mapping $\mathcal{P}: \mathbb{R}^K \rightarrow \mathbb{R}^Q$, implemented as a Multi-Layer Perceptron (MLP) or linear layer [S2, unofficial].

**Parameters:**
*   $N=2$: Number of factors (Coefficient and Basis) [S2, unofficial].
*   $L=6$: Number of scales/levels in the multi-scale basis representation [S2, unofficial].
*   Frequencies $f_l$: Linearly increasing frequencies for levels $l=1 \dots L$, e.g., $[2.0, 3.2, 4.4, 5.6, 6.8, 8.0]$ [S2, unofficial].
*   Feature Channels $K_l$: Defined as $[4, 4, 4, 2, 2, 2]^\top \times 2^\eta$, where $\eta=3$ for 2D experiments and $\eta=0$ for 3D experiments [S2, unofficial].
*   Basis Grid Resolutions $M_l^b$: Linearly increasing resolutions, e.g., $[32, 128]^\top \times \frac{\min(\mathbf{v}-\mathbf{u})}{1024}$ with interval $[32, 128]$, where $[\mathbf{u}, \mathbf{v}]$ is the scene bounding box [S2, unofficial].
*   Regularization Probability $\mu$: Probability of randomly dropping features to zero to encourage sparsity [S2, unofficial].

**Numbered Steps:**
1.  **Coordinate Transformation:** For each level $l \in \{1, \dots, L\}$, transform the input coordinate $\mathbf{x}$ using the sawtooth function scaled by the level frequency $f_l$: $\boldsymbol{\gamma}_l(\mathbf{x}) = (f_l \cdot \mathbf{x}) \pmod{1.0}$ [S2, unofficial]. Concatenate the transformed coordinates from all levels to form the input for the basis field [S2, unofficial].
2.  **Evaluate Basis Field:** Query the basis field $\mathbf{b}$ at the transformed coordinates $\boldsymbol{\gamma}(\mathbf{x})$ to obtain the basis vector $\mathbf{v}_b \in \mathbb{R}^K$ [S2, unofficial].
3.  **Evaluate Coefficient Field:** Query the coefficient field $\mathbf{c}$ at the original coordinate $\mathbf{x}$ to obtain the coefficient vector $\mathbf{v}_c \in \mathbb{R}^K$ [S2, unofficial].
4.  **Hadamard Product:** Compute the element-wise product of the coefficient and basis vectors: $\mathbf{v}_{prod} = \mathbf{v}_c \circ \mathbf{v}_b$ [S2, unofficial].
5.  **Projection:** Pass $\mathbf{v}_{prod}$ through the projection function $\mathcal{P}$ to obtain the final signal: $\hat{\mathbf{s}}(\mathbf{x}) = \mathcal{P}(\mathbf{v}_{prod})$ [S2, unofficial].

**Formula:**
$$\hat{\mathbf{s}}(\mathbf{x}) = \mathcal{P}(\mathbf{c}(\mathbf{x}) \circ \mathbf{b}(\gamma(\mathbf{x})))$$
where $\mathbf{c}(\mathbf{x})$ is the coefficient field, $\mathbf{b}$ is the basis function, $\gamma$ is a periodic coordinate transformation, $\circ$ is the Hadamard product, and $\mathcal{P}$ is the projection function [S2, unofficial].

**Pitfalls:** Single-level DiF models are worse in speed and reconstruction quality compared to multi-level models, though the drop is less severe than in purely MLP-based representations [S2, unofficial]. Basis factors are initialized using the discrete cosine transform (DCT), while coefficient factors and the projection MLP are initialized randomly [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def trilinear_interpolate(grid, x, y, z):
    # grid: 4D list [D, H, W, C]
    # x, y, z: floats in [0, 1]
    D, H, W, C = len(grid), len(grid[0]), len(grid[0][0]), len(grid[0][0][0])
    ix, iy, iz = int(math.floor(x * (D - 1))), int(math.floor(y * (H - 1))), int(math.floor(z * (W - 1)))
    fx, fy, fz = x * (D - 1) - ix, y * (H - 1) - iy, z * (W - 1) - iz
    ix, iy, iz = max(0, min(ix, D - 2)), max(0, min(iy, H - 2)), max(0, min(iz, W - 2))
    
    def lerp(a, b, t): return a + t * (b - a)
    
    c000 = grid[ix][iy][iz]
    c100 = grid[ix + 1][iy][iz]
    c010 = grid[ix][iy + 1][iz]
    c110 = grid[ix + 1][iy + 1][iz]
    c001 = grid[ix][iy][iz + 1]
    c101 = grid[ix + 1][iy][iz + 1]
    c011 = grid[ix][iy + 1][iz + 1]
    c111 = grid[ix + 1][iy + 1][iz + 1]
    
    c00 = [lerp(c000[k], c100[k], fx) for k in range(C)]
    c01 = [lerp(c010[k], c110[k], fx) for k in range(C)]
    c10 = [lerp(c001[k], c101[k], fx) for k in range(C)]
    c11 = [lerp(c011[k], c111[k], fx) for k in range(C)]
    c0 = [lerp(c00[k], c10[k], fy) for k in range(C)]
    c1 = [lerp(c01[k], c11[k], fy) for k in range(C)]
    return [lerp(c0[k], c1[k], fz) for k in range(C)]

class DictionaryField:
    def __init__(self, D=3, Q=4, L=6, frequencies=None, feature_channels_base=None, 
                 basis_resolutions=None, coeff_resolution=None, eta=0):
        self.D = D
        self.Q = Q
        self.L = L
        self.frequencies = frequencies if frequencies is not None else [2.0, 3.2, 4.4, 5.6, 6.8, 8.0]
        self.eta = eta
        base_channels = [4, 4, 4, 2, 2, 2]
        self.feature_channels = [int(c * (2 ** eta)) for c in base_channels]
        self.K_total = sum(self.feature_channels)
        
        # Initialize Basis Grids (3D grids for 3D signals)
        self.basis_grids = []
        for l in range(L):
            res = int(32 + (l / (L - 1)) * (128 - 32))
            # Grid shape: [res, res, res, channels]
            grid = [[[ [0.0] * self.feature_channels[l] for _ in range(res) ] for _ in range(res) ] for _ in range(res)]
            self.basis_grids.append(grid)
            
        # Initialize Coefficient Grid (Single resolution for all levels)
        coeff_res = 64
        self.coeff_grid = [[[ [0.0] * self.K_total for _ in range(coeff_res) ] for _ in range(coeff_res) ] for _ in range(coeff_res)]
        
        # Initialize Projection MLP weights (simplified 2-layer MLP)
        self.proj_w1 = [[0.0] * self.K_total for _ in range(256)]
        self.proj_b1 = [0.0] * 256
        self.proj_w2 = [[0.0] * 256 for _ in range(Q)]
        self.proj_b2 = [0.0] * Q
        
        # Regularization probability
        self.mu = 0.5

    def forward(self, x):
        # x: list of floats [x, y, z]
        basis_outputs = []
        for l in range(self.L):
            # Scale coordinate by frequency and apply sawtooth transformation
            x_scaled = [self.frequencies[l] * coord for coord in x]
            x_wrapped = [coord - math.floor(coord) for coord in x_scaled]
            # Query 3D Grid at x_wrapped
            basis_vec = trilinear_interpolate(self.basis_grids[l], x_wrapped[0], x_wrapped[1], x_wrapped[2])
            basis_outputs.append(basis_vec)
            
        # Concatenate basis vectors from all levels
        b_x = []
        for k in range(self.K_total):
            val = 0.0
            start = 0
            for l in range(self.L):
                val += basis_outputs[l][k]
                start += self.feature_channels[l]
            b_x.append(val)
            
        # Query Coefficient Grid at original x
        c_x = trilinear_interpolate(self.coeff_grid, x[0], x[1], x[2])
        
        # Hadamard Product
        v_prod = [c_x[k] * b_x[k] for k in range(self.K_total)]
        
        # Dropout Regularization (optional, during training)
        if self.training:
            mask = [1.0 if math.random() > self.mu else 0.0 for _ in range(self.K_total)]
            v_prod = [v_prod[k] * mask[k] for k in range(self.K_total)]
            
        # Projection (2-layer MLP)
        h = [self.proj_b1[i] + sum(self.proj_w1[i][k] * v_prod[k] for k in range(self.K_total)) for i in range(256)]
        h = [max(0.0, val) for val in h] # ReLU
        s_hat = [self.proj_b2[i] + sum(self.proj_w2[i][k] * h[k] for k in range(256)) for i in range(self.Q)]
        
        return s_hat
```

## Subtopics

### [Factor Fields Framework](19669-factor-fields-framework.md)
A unified framework that generalizes DiF by allowing $N$ factors with arbitrary coordinate transformations and field representations, enabling the modeling of NeRF, Instant-NGP, DVGO, and TensoRF as special cases.

## Operating characteristics
*   **Time and Memory Complexity:** DiF-Grid uses uniform grids for coefficients and basis [S2, unofficial]. Memory usage is determined by the grid resolutions $M_l^c$ and $M_l^b$ and the number of levels $L$ [S2, unofficial]. It halves the total number of model parameters compared to Instant-NGP for SDF and radiance field reconstruction [S2, unofficial].
*   **Measured Performance:** On a single RTX 6000 GPU, DiF-Grid achieves state-of-the-art reconstruction quality (better or on par with previous methods) while being faster to optimize than MLP-based methods and more memory-efficient than dense voxel grids like DVGO [S2, unofficial].
*   **Strengths:** Implicit regularization, compactness, fast optimization, and ability to learn shared basis functions across multiple scenes (multi-signal learning) [S1].
*   **Limitations:** Single-level DiF models are worse in speed and reconstruction quality compared to multi-level models, though the drop is less severe than in purely MLP-based representations [S2, unofficial].
*   **When to Use:** When high-quality reconstruction is needed with limited memory and training time, especially for tasks involving multiple similar signals (e.g., few-shot radiance reconstruction) [S1].

## Background
Dictionary Fields (DiF) were proposed in the paper "Factor Fields: A Unified Framework for Neural Fields and Beyond" [S2, unofficial]. The method was introduced to unify existing neural field representations (NeRF, Plenoxels, EG3D, Instant-NGP, TensoRF) and provide a more efficient alternative by factorizing signals into coefficient and basis fields [S2, unofficial]. It builds on the principles of neural fields [Parent](3854-mlp-neural-fields.md) but introduces the specific factorization strategy to improve quality-per-parameter and accelerate training [S1].

## Sources
[S1] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S2] Factor Fields: A Unified Framework for Neural Fields and Beyond, https://doi.org/10.48550/arxiv.2302.01226, fetched 2026-10-26 (unofficial)
