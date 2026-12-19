# SWAG (Splatting in the Wild images with Appearance-conditioned Gaussians)


## Overview
SWAG is an extension of 3D Gaussian Splatting (3DGS) designed to reconstruct 3D scenes from unstructured, in-the-wild image collections [S1]. It addresses two primary limitations of standard 3DGS in unconstrained scenarios: photometric variations due to changing lighting and the presence of transient occluders (e.g., tourists, clouds) [S1]. Unlike base 3DGS, which assumes static appearance and geometry, SWAG models appearance variations using image-conditioned color modulation and handles transient objects via adaptive opacity modulation, all without supervision [S1]. It sets itself apart from siblings like [DAVIGS](12021-davigs.md) and [3iGS](13977-3igs-factorised-tensorial-illumination-for-3d-gaussian-splat.md) by explicitly learning a latent space of image embeddings to condition the Gaussian properties, enabling controllable appearance interpolation at inference [S1].

## How it works
SWAG builds on the standard 3DGS representation and rendering pipeline defined in [Scene Representation and Geometry Constraints](15421-scene-representation-and-geometry-constraints.md) [G]. The core modification lies in the parameterization of Gaussian color and opacity to be dependent on the input image, rather than fixed or view-dependent only [S1].

### Inputs and Outputs
**Inputs:**
- A set of $N$ 3D Gaussians, each defined by centroid $\mathbf{x}$, scale $\mathbf{S}$, rotation $\mathbf{R}$, base opacity $\alpha$, and base color $\mathbf{c}$ (encoded in spherical harmonic coefficients) [S1].
- A set of $M$ training images, each associated with a learnable image embedding vector $\mathbf{l}_I$ [S1].
- Camera poses and intrinsics for each training image [S1].

**Outputs:**
- Rendered images for novel views.
- Disentangled static and transient scene representations [S1].
- Interpolated appearance embeddings for controllable rendering [S1].

### Data Structures
The model optimizes the following parameters for each Gaussian $i$:
1.  **Standard 3DGS Parameters:** Centroid $\mathbf{x}_i \in \mathbb{R}^3$, scale $\mathbf{S}_i \in \mathbb{R}^3$, rotation $\mathbf{R}_i \in \mathbb{R}^4$ (quaternion), base opacity $\alpha_i \in \mathbb{R}$, base color $\mathbf{c}_i$ (SH coefficients) [S1].
2.  **Hash Grid Encoding:** A hash table encoding the Gaussian centers [S1]. The hash grid maps 3D coordinates to feature vectors $\text{emb}(\mathbf{x}_i)$ [S1].
    -   Hash table size $T = 2^{19}$ [S1].
    -   Finest resolution $N_{max} = 2048$ [S1].
    -   Coarsest resolution $N_{min} = 16$ [S1].
    -   Number of levels $L = 12$ [S1].
3.  **Image Embeddings:** A learnable vector $\mathbf{l}_I \in \mathbb{R}^{24}$ for each training image $I$ [S1].
4.  **MLP ($F_\theta$):** A multi-layer perceptron that takes Gaussian features and image embeddings as input [S1].
    -   Number of layers: 8 [S1].
    -   Input dimension: 3 (concatenated base color, image embedding, and encoded center) [S1].
    -   Hidden layer size: 51 [S1].
    -   Output dimension: 64 (implied by context of outputting color and opacity variation, though source table says 64) [S1].

### Numbered Steps
1.  **Initialization:** Initialize 3D Gaussians using sparse points from Structure-from-Motion (SfM) [S1]. Initialize Hash Grid, Image Embeddings, and MLP parameters [S1].
2.  **Feature Encoding:** For each Gaussian $i$ and training image $I$:
    -   Retrieve the image embedding $\mathbf{l}_I$ [S1].
    -   Compute the encoded center $\text{emb}(\mathbf{x}_i)$ using the Hash Grid [S1].
    -   Retrieve the base color $\mathbf{c}_i$ [S1].
3.  **Appearance and Opacity Modulation:** Pass the features through the MLP $F_\theta$:
    -   Input to $F_\theta$: The source states inputs are "Gaussian's colors $\mathbf{c}$, the associated image embedding $\mathbf{l}_I$, and their encoded centers $\text{emb}(\mathbf{x})$" [S1]. The table specifies Input Dimension 3 [S1]. This likely refers to the concatenation or specific projection of these features into a 3-dimensional latent space before the MLP, or it is a typo in the source for a higher dimension [S1]. Given the hidden size is 51, we assume the input is concatenated and projected [S1]. Let $\mathbf{z}_i = [\mathbf{c}_i; \mathbf{l}_I; \text{emb}(\mathbf{x}_i)]$ (concatenated) [S1]. The MLP takes this vector.
    -   Output of $F_\theta$: A vector $\mathbf{o}_i \in \mathbb{R}^{64}$ [S1].
    -   Decode $\mathbf{o}_i$ to get image-dependent color $\mathbf{c}_I$ and opacity variation parameter $\Delta \alpha_I$ [S1].
4.  **Opacity Sampling:** To handle transient objects, the opacity variation $\Delta \alpha_I$ is used as the location variable of a Concrete distribution (Gumbel-Softmax) [S1].
    -   Sample $\Delta \tilde{\alpha}_I$ from the Concrete distribution parameterized by $\Delta \alpha_I$ [S1].
    -   The final opacity $\alpha_{final}$ is modulated by $\Delta \tilde{\alpha}_I$ [S1].
5.  **Rendering:** Render the scene using the standard 3DGS rasterization pipeline, using the modulated color $\mathbf{c}_I$ and opacity $\alpha_{final}$ [S1].
6.  **Optimization:** Minimize the reconstruction loss (e.g., L1 + SSIM) between rendered and ground truth images [S1].
    -   Optimize Gaussians parameters ($\mathbf{x}, \mathbf{S}, \mathbf{R}, \alpha, \mathbf{c}$) [S1].
    -   Optimize Hash Grid [S1].
    -   Optimize Image Embeddings $\mathbf{l}_I$ [S1].
    -   Optimize MLP weights $\theta$ [S1].
    -   Densification interval: 2000 iterations [S1].
    -   Densification end: 30000 iterations [S1].
    -   Total iterations: 60000 [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

def hash_grid_lookup(coords, table, levels):
    # Standard hash grid feature sampling: maps 3D coordinates to feature vectors [G]
    # Implementation details omitted for brevity; assumes standard multi-resolution hash grid [G]
    return torch.zeros_like(coords)

class SWAG:
    def __init__(self, num_images, num_gaussians, hash_table_size=2**19,
                 n_max=2048, n_min=16, num_levels=12, mlp_hidden=51, mlp_layers=8):
        # Standard 3DGS parameters stored as tensors
        self.centroids = torch.zeros(num_gaussians, 3)
        self.scales = torch.zeros(num_gaussians, 3)
        self.rotations = torch.zeros(num_gaussians, 4)
        self.opacities = torch.zeros(num_gaussians)
        self.colors = torch.zeros(num_gaussians, 3) # Base color c

        self.hash_table = torch.zeros(hash_table_size, 16)
        self.image_embeddings = nn.Embedding(num_images, 24)

        # MLP F_theta
        # Source specifies Input dimension: 3, Hidden size: 51, Layers: 8, Output: 64 [S1]
        layers = []
        in_dim = 3
        for _ in range(mlp_layers - 1):
            layers.append(nn.Linear(in_dim, mlp_hidden))
            layers.append(nn.ReLU())
            in_dim = mlp_hidden
        layers.append(nn.Linear(mlp_hidden, 64))
        self.mlp = nn.Sequential(*layers)

    def forward(self, gaussian_indices, image_indices):
        # Retrieve Gaussian features
        c = self.colors[gaussian_indices]
        x = self.centroids[gaussian_indices]

        # Retrieve Image Embedding
        l_I = self.image_embeddings(image_indices)

        # Encode Gaussian centers via Hash Grid
        emb_x = hash_grid_lookup(x, self.hash_table, 12)

        # Concatenate inputs: c, l_I, emb_x
        # Source states input dimension is 3 [S1]. We assume the three components
        # are projected or selected to form a 3-dimensional vector before the MLP.
        input_vec = torch.cat([c, l_I, emb_x], dim=-1)
        mlp_out = self.mlp(input_vec)

        # Decode outputs: color c_I and opacity variation parameter Δα_I [S1]
        c_I = mlp_out[:, :32]
        delta_alpha_I = mlp_out[:, 32:]

        # Sample opacity variation from Concrete distribution [S1]
        delta_alpha_tilde = self.sample_concrete(delta_alpha_I)

        # Modulate opacity
        alpha_final = self.opacities[gaussian_indices] * delta_alpha_tilde

        return c_I, alpha_final

    def sample_concrete(self, logits):
        # Concrete distribution sampling for differentiable opacity modulation [S1]
        u = torch.rand_like(logits)
        tau = 1.0
        y = torch.sigmoid((torch.log(u) - torch.log(1 - u) + logits) / tau)
        return y
```

### Parameters
-   **Iterations:** 60,000 [S1].
-   **Densification Interval:** 2,000 [S1].
-   **Densification End:** 30,000 [S1].
-   **Image Embedding Dimension:** 24 [S1].
-   **Learning Rate (Image Embeddings):** 0.0025 [S1].
-   **Hash Table Size ($T$):** $2^{19}$ [S1].
-   **Finest Resolution ($N_{max}$):** 2048 [S1].
-   **Coarsest Resolution ($N_{min}$):** 16 [S1].
-   **Number of Levels ($L$):** 12 [S1].
-   **Learning Rate (Hash Grid):** 0.0025 [S1].
-   **MLP Layers:** 8 [S1].
-   **MLP Input Dimension:** 3 [S1].
-   **MLP Hidden Size:** 51 [S1].
-   **MLP Output Dimension:** 64 [S1].
-   **MLP Learning Rate:** 0.0025 [S1].

### Edge Cases and Pitfalls
-   **Transient Object Detection:** Transient objects (e.g., clouds, tourists) are modeled by Gaussians with high variance in $\Delta \tilde{\alpha}_I$ [S1].
-   **Holes in Scene:** If transient detection is too aggressive (removing all Gaussians with $\text{Var}(\Delta \tilde{\alpha}_I) < \lambda$ where $\lambda$ is effectively 0), holes (black spots) may appear in areas with frequent transients (e.g., sky, roads) [S1].
-   **Adaptive Threshold:** To mitigate holes, an adaptive threshold $\lambda$ can be used to remove Gaussians based on variance, but this requires manual tuning [S1].
-   **Performance:** Training time almost doubles compared to 3DGS; inference time per frame is 10 times longer than 3DGS [S1].

## Operating characteristics
-   **Time Complexity:** Training time is approximately 2x that of standard 3DGS [S1]. Inference time is 10x slower than 3DGS [S1].
-   **Memory Complexity:** Increased due to Hash Grid, Image Embeddings, and MLP parameters [S1].
-   **Strengths:** Handles unstructured in-the-wild data; disentangles static and transient objects; enables controllable appearance interpolation; faster than previous in-the-wild baselines [S1].
-   **Limitations:** Slower inference than 3DGS; requires manual tuning for transient removal threshold; less than 20% of Gaussians capture transient objects on average [S1].
-   **When to Use:** When reconstructing scenes from unstructured, in-the-wild image collections with varying lighting and transient occluders [S1].
-   **When Not to Use:** When the scene is static, well-lit, and requires maximum rendering speed, as standard 3DGS provides faster inference without appearance conditioning [S1].

## Background
SWAG was introduced by H. Dahmani et al. in 2024 [S1]. It was developed to address the poor performance of 3DGS on unstructured in-the-wild data [S1]. The method builds on the 3DGS representation and extends it with appearance modeling and transient object handling [S1]. It has been evaluated on the Phototourism Dataset (Brandenburg Gate, Sacré Cœur, Trevi Fountain) and the NeRF-OSR Dataset [S1].

## Sources
[S1] SWAG: Splatting in the Wild images with Appearance-conditioned Gaussians, https://doi.org/10.48550/arXiv.2403.10427, fetched 2026-10-29
