# NeuS2 Network Architecture

Also called: NeuS2 components

## Overview
NeuS2 is a neural implicit surface reconstruction method that accelerates training by replacing standard fully connected coordinate encoding with a multi-resolution hash grid [S1]. It differs from its sibling [InstantNGP Hash Encoding](3866-instant-neural-graphics-primitives-instantngp-hash-encoding.md) by using a specific 14-level resolution schedule and a distinct two-network split for SDF and RGB prediction [S1].

## How it works
**Inputs and Outputs:**
*   Input: 3D spatial coordinate $\mathbf{x} \in \mathbb{R}^3$ and viewing direction $\mathbf{d} \in \mathbb{R}^3$ [G].
*   Outputs: Signed Distance Field value $s \in \mathbb{R}$ and view-dependent color $\mathbf{c} \in \mathbb{R}^3$ [G].

**Data Structures:**
1.  **Multi-resolution Hash Grid:**
    *   Structure: Multi-resolution hash grid with 14 levels of different resolutions ranging from 16 to 2048 [S1].
    *   Feature Vector: Each grid cell stores a learnable feature vector. The exact feature dimension per level is not specified in the sources [S1].
    *   Interpolation: Features at the $2^D$ corners of the queried voxel are fetched and combined using trilinear interpolation [G].
2.  **SDF Network:**
    *   Structure: 1-layer MLP with 64 hidden units [S1].
    *   Activation: Not specified in the sources [S1].
3.  **RGB Network:**
    *   Structure: 2-layer MLP with 64 hidden units [S1].
    *   Activation: Not specified in the sources [S1].

**Numbered Steps:**
1.  **Hash Grid Query:** For a given coordinate $\mathbf{x}$, compute grid coordinates, hash indices, and fetch features across all 14 levels [S1].
2.  **Feature Concatenation:** Interpolate features from the queried grid vertices and concatenate them across all levels [G].
3.  **SDF Prediction:** Pass the concatenated features through the 1-layer SDF MLP (64 hidden units) to predict the signed distance $s$ [S1].
4.  **Color Prediction:** Pass features through the 2-layer RGB MLP (64 hidden units) to predict color $\mathbf{c}$ [S1]. The exact input vector to the RGB network is not specified in the sources [S1].
5.  **Density Conversion:** Convert the SDF $s$ to volume density $\sigma$ using the logistic density distribution derivative: $\sigma = \frac{s e^{-s f(\mathbf{x})}}{(1 + e^{-s f(\mathbf{x})})^2}$, where $s$ is a learnable sharpness parameter [S1].
6.  **Rendering:** Use the predicted density $\sigma$ and color $\mathbf{c}$ in the unbiased volume rendering equation [S1].

**Formulas:**
*   Grid coordinate mapping: $\text{pos}[d] = \mathbf{x}[d] \cdot \text{scale} + 0.5$
*   Integer and fractional parts: $\text{pos\_grid}[d] = \lfloor \text{pos}[d] \rfloor$, $\text{frac}[d] = \text{pos}[d] - \text{pos\_grid}[d]$
*   Hash index: $h = \left( \bigoplus_{i=0}^{D-1} (\text{pos\_grid\_local}[i] \times \pi_i) \right) \pmod{\text{hashmap\_size}}$
*   Trilinear interpolation: $\mathbf{f}(\mathbf{x}) = \sum_{v \in \text{corners}} w_v \cdot \mathbf{F}_l[v]$
*   Density conversion: $\sigma = \frac{s e^{-s f(\mathbf{x})}}{(1 + e^{-s f(\mathbf{x})})^2}$ [S1]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

PRIMES = [1, 2654435761, 805459861, 3674653429, 2097192037, 1434869437, 2165219737]

def hash_grid_forward(x, grids, offsets, L, C, D, H, S):
    """
    x: input coordinate vector of size D, normalized to [0, 1]
    grids: list of L flattened feature arrays
    offsets: list of L+1 integers, cumulative hash table sizes
    L: number of resolution levels
    C: feature channels per level
    D: input dimensionality
    H: base resolution
    S: scale factor exponent
    """
    concatenated_features = []
    
    for l in range(L):
        scale = (2.0 ** (l * S)) * H - 1.0
        hashmap_size = offsets[l+1] - offsets[l]
        
        # Map to grid space
        pos = [x[d] * scale + 0.5 for d in range(D)]
        pos_grid = [math.floor(p) for p in pos]
        frac = [p - math.floor(p) for p in pos]
        
        level_feat = [0.0] * C
        
        # Iterate over 2^D voxel corners
        for idx in range(1 << D):
            w = 1.0
            local_grid = [0] * D
            
            for d in range(D):
                if (idx >> d) & 1:
                    w *= frac[d]
                    local_grid[d] = pos_grid[d] + 1
                else:
                    w *= (1.0 - frac[d])
                    local_grid[d] = pos_grid[d]
            
            # Hash lookup
            hash_val = 0
            for i in range(D):
                hash_val ^= local_grid[i] * PRIMES[i]
            base_idx = (hash_val % hashmap_size) * C
            
            # Accumulate weighted features
            for ch in range(C):
                level_feat[ch] += w * grids[l][base_idx + ch]
                
        concatenated_features.extend(level_feat)
        
    return concatenated_features
```

**Parameters:**
*   Hash Grid Levels: 14 [S1].
*   Hash Grid Resolutions: Range from 16 to 2048 [S1].
*   SDF MLP Layers: 1 [S1].
*   SDF MLP Hidden Units: 64 [S1].
*   RGB MLP Layers: 2 [S1].
*   RGB MLP Hidden Units: 64 [S1].
*   Samples per ray: Not given in the sources.

**Edge Cases and Pitfalls:**
*   Precision: Standard hash grid quantization and interpolation artifacts may occur at boundaries [G].
*   Degenerate Input: Coordinates outside the bounding box of the hash grid require clamping or out-of-bounds handling [G].
*   Not given in the sources: Exact learning rate schedules, activation functions, and RGB network input dimensions.

## Subtopics

### [TP-NeuS + PE](17610-tp-neus-pe.md)
TP-NeuS + PE is a neural surface reconstruction method that augments the Tri-Plane NeuS baseline with positional encoding to improve frequency representation. It solves the issue of high-frequency detail loss in standard MLP-based SDF regression by explicitly injecting high-frequency positional information alongside learned tri-plane features. It differs from the baseline [NeuS2 Network Architecture](10215-neus2-network-architecture.md) by adding a fixed-frequency encoding step before the MLP, and from the full PET-NeuS architecture by lacking the modulation (MPE) and self-attention convolution (SAC) components.

### STSR-INR
STSR-INR extends CoordNet with variable-specific latent embeddings via a variational auto-decoder and a modulated dual-network architecture to handle multivariate and ensemble data [S2, unofficial]. It supports non-integer upscaling factors such as 1.75× spatial and 2.5× temporal [S2, unofficial].

### Distillation and Fine-tuning Training
This training scheme involves first training a teacher model (i.e., NeuS) [S3]. Then, codes and decoders are optimized using output from the teacher model and the images [S3]. During training, a batch size of 512 rays is used on a single Nvidia RTX3090-24G GPU, with the queried color and SDF value supervised by the teacher model output (distillation loss) [S3]. The Adam optimizer is used with an initial learning rate of 0.0005 and a cosine annealing scheduler with 5000 warm-up steps [S3].

### NeuS-Facto Network Architecture
NeuS-Facto uses 48 samples per ray $N$, compared to 128 in NeuS [S4, unofficial]. An OU network $(\kappa_\phi, \tau_\phi)$ takes concatenated feature vectors $\mathbf{z}_i \oplus \mathbf{z}_{i+1}$ produced by the mean field $\mu_\theta$ at the two endpoints of each interval $[t_i, t_{i+1})$ as input [S4, unofficial]. The mean field $\mu_\theta$ and color field $\hat{\mathbf{c}}_\psi$ are identical to those in NeuS-Facto [S4, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Depends on the hash grid size, with 14 levels and resolutions up to 2048 [S1].
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Not given in the sources.
*   **Strengths:** High-frequency detail preservation via hash grid [S1].
*   **Limitations:** Not given in the sources.
*   **When to use:** When fast neural implicit surface reconstruction is needed for multi-view reconstruction [S1].

## Background
NeuS2 was introduced in the paper "NeuS2: Fast Learning of Neural Implicit Surfaces for Multi-view Reconstruction" [S1]. It builds on the original NeuS method by incorporating multi-resolution hash encoding to accelerate training and improve reconstruction quality [S1].

## Sources
[S1] NeuS2: Fast Learning of Neural Implicit Surfaces for Multi-view Reconstruction, https://doi.org/10.1109/iccv51070.2023.00305, fetched 2026-10-26
[S2] PDF Deep Learning Methods and Neural Representations for Scientific Volume ..., https://www.cs.uoregon.edu/Reports/AREA-202603-Mathai.pdf, fetched 2026-10-27 (unofficial)
[S3] NeuMesh: Learning Disentangled Neural Mesh-Based Implicit Field for Geometry and Texture Editing, https://doi.org/10.1007/978-3-031-19787-1_34, fetched 2026-10-26
[S4] Stochastic Signed Distance Processes, https://doi.org/10.48550/arxiv.2606.20856, fetched 2026-10-26 (unofficial)
