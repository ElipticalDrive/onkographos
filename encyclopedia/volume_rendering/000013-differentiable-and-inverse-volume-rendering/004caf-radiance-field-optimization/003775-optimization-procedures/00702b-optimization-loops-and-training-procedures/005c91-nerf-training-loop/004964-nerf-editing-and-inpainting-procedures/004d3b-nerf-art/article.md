# NeRF-Art

Also called: Blending-NeRF, NeRF-Art / Blending-NeRF, Text-Driven Neural Radiance Fields Stylization

## Overview
NeRF-Art is a text-guided stylization method that manipulates the appearance and geometry of a pre-trained Neural Radiance Field (NeRF) using a simple text prompt, without requiring mesh guidance [S2]. It distinguishes itself from prior approaches by simultaneously altering geometry and texture while maintaining cross-view consistency, addressing the insufficiency of standard CLIP similarity constraints by introducing a hybrid global-local contrastive loss and weight regularization [S2].

## How it works
**Inputs and Outputs:**
*   **Input:** A pre-trained NeRF model $f_\theta: (\mathbf{x}, \mathbf{d}) \to (\sigma, \mathbf{c})$, where $\mathbf{x}$ is a 3D coordinate, $\mathbf{d}$ is the viewing direction, $\sigma$ is volume density, and $\mathbf{c}$ is color [G]. A target text prompt describing the desired style [S2].
*   **Output:** A stylized NeRF model with updated parameters $\theta'$ that renders images consistent with the text prompt in both appearance and geometry [S2].

**Data Structures:**
The method optimizes the density field $\sigma$ and color field $\mathbf{c}$ of the pre-trained NeRF [S2]. The density field constraints are relaxed to support joint geometry and appearance stylization [S2].

**Optimization Objective:**
The core challenge is that directly constraining the similarity between rendered views and text in the CLIP embedding space is insufficient to ensure desired style strength [S2]. NeRF-Art addresses this by minimizing a composite loss function:

$$
L = L_{render} + \lambda_{contrast} L_{contrast} + \lambda_{dir} L_{dir} + \lambda_{reg} L_{reg}
$$

Where:
*   $L_{render}$: Standard photometric reconstruction loss on visible pixels [G].
*   $L_{contrast}$: A CLIP-based contrastive loss that brings the rendered image closer to the target text embedding and pushes it away from negative style samples [S2].
*   $L_{dir}$: A relative directional loss that controls the trajectory and strength of the target style [S3].
*   $L_{reg}$: A weight regularization term to suppress cloudy artifacts and geometry noises arising from density field transformations [S2].
*   $\lambda_{contrast}, \lambda_{dir}, \lambda_{reg}$: Hyperparameters balancing the losses [S2].

**Step-by-Step Method:**

1.  **Ray Sampling:** Sample rays $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$ from the camera viewpoints of the original scene [G].
2.  **Volume Rendering:** Render the color $\hat{\mathbf{C}}(\mathbf{r})$ and transmittance for each ray using the current NeRF parameters $\theta$ [G].
3.  **Feature Extraction:** Pass the rendered image $\hat{\mathbf{C}}$ and the target text prompt $T$ through the CLIP image encoder $E_I$ and text encoder $E_T$ to obtain embeddings $\mathbf{v}_{img} = E_I(\hat{\mathbf{C}})$ and $\mathbf{v}_{txt} = E_T(T)$ [S2].
4.  **Contrastive Loss Calculation:** Define a set of negative style samples (e.g., other text prompts representing different styles) $\{T_k^-\}$ [S2]. Compute the contrastive loss to maximize the cosine similarity between $\mathbf{v}_{img}$ and $\mathbf{v}_{txt}$, while minimizing similarity with negative samples $\mathbf{v}_{txt}^-$ [S2]:
    $$
    L_{contrast} = -\log \frac{\exp(\text{sim}(\mathbf{v}_{img}, \mathbf{v}_{txt}))}{\exp(\text{sim}(\mathbf{v}_{img}, \mathbf{v}_{txt})) + \sum_k \exp(\text{sim}(\mathbf{v}_{img}, \mathbf{v}_{txt}^-_k))}
    $$
    where $\text{sim}(\mathbf{a}, \mathbf{b}) = \frac{\mathbf{a} \cdot \mathbf{b}}{\|\mathbf{a}\| \|\mathbf{b}\|}$ is the standard cosine similarity [G].
5.  **Global-Local Framework:** Extend the contrastive constraint to a hybrid global-local framework to cover both global structures and local details, ensuring uniformity of the style over the whole scene [S2].
6.  **Directional Loss:** Compute the relative directional loss $L_{dir}$ to guide the trajectory of the style application, ensuring the style is applied consistently across different viewing angles [S3].
7.  **Regularization:** Apply weight regularization $L_{reg}$ to the NeRF parameters, specifically targeting the density field weights, to prevent cloudy artifacts and geometry noises that occur when the density field is transformed during stylization [S2].
8.  **Optimization Step:** Update the NeRF parameters $\theta$ using gradient descent to minimize the total loss $L$ [G].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def cosine_similarity(a, b):
    dot = sum(ai * bi for ai, bi in zip(a, b))
    norm_a = math.sqrt(sum(ai**2 for ai in a))
    norm_b = math.sqrt(sum(bi**2 for bi in b))
    return dot / (norm_a * norm_b)

def clip_text_encoder(text):
    # Standard frozen CLIP text encoder forward pass [G]
    return [0.0] * 512  # Returns embedding vector [G]

def clip_image_encoder(image):
    # Standard frozen CLIP image encoder forward pass [G]
    return [0.0] * 512  # Returns embedding vector [G]

def sample_rays(scene_bounds, num_rays):
    # Sample rays from camera poses within scene bounds [G]
    return [(0.0, 0.0, 0.0, 0.0, 0.0, 1.0)] * num_rays  # (ox, oy, oz, dx, dy, dz) [G]

def volume_render(nerf_model, rays):
    # Standard NeRF volume rendering along rays [G]
    return [[0.0, 0.0, 0.0]] * len(rays), [1.0] * len(rays)

def compute_relative_directional_loss(nerf_model, rays):
    # Computes relative directional loss to guide style trajectory [S3]
    # Implementation details not provided in sources [G]
    return 0.0

def compute_weight_regularization(density_weights):
    # Computes weight regularization to suppress density artifacts [S2]
    # Implementation details not provided in sources [G]
    return 0.0

def nerf_art_stylization(nerf_model, text_prompt, negative_prompts, optimizer, epochs, lambda_contrast, lambda_dir, lambda_reg):
    """
    Stylizes a pre-trained NeRF using text guidance via contrastive learning.
    """
    target_embedding = clip_text_encoder(text_prompt)
    negative_embeddings = [clip_text_encoder(neg_prompt) for neg_prompt in negative_prompts]
    
    for epoch in range(epochs):
        optimizer.zero_grad()
        
        rays = sample_rays(nerf_model.scene_bounds, num_rays=1024)
        rendered_images, _ = volume_render(nerf_model, rays)
        
        image_embedding = clip_image_encoder(rendered_images)
        
        sim_target = cosine_similarity(image_embedding, target_embedding)
        sim_negatives = [cosine_similarity(image_embedding, neg_emb) for neg_emb in negative_embeddings]
        
        exp_target = math.exp(sim_target)
        exp_negatives = [math.exp(sim_neg) for sim_neg in sim_negatives]
        sum_exp_neg = sum(exp_negatives)
        
        l_contrast = -math.log(exp_target / (exp_target + sum_exp_neg))
        
        l_dir = compute_relative_directional_loss(nerf_model, rays)
        l_reg = compute_weight_regularization(nerf_model.density_weights)
        
        total_loss = lambda_contrast * l_contrast + lambda_dir * l_dir + lambda_reg * l_reg
        
        total_loss.backward()
        optimizer.step()
        
    return nerf_model
```

**Edge Cases and Pitfalls:**
*   **Cloudy Artifacts:** Transforming the density field during geometry stylization can easily introduce cloudy artifacts and geometry noises. This is mitigated by the weight regularization term [S2].
*   **Insufficient Style Strength:** Direct CLIP similarity constraints may not enforce strong enough stylization. The contrastive loss with negative samples is required to strengthen the effect [S2].
*   **Inconsistency:** Without the global-local framework, style uniformity may be lost across the scene [S2].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [G]
*   **Memory Complexity:** Not given in the sources. [G]
*   **Strengths:** Simultaneously alters appearance and geometry without mesh guidance; ensures cross-view consistency; robust to various styles [S2].
*   **Limitations:** Potential for artifacts if regularization is insufficient [S2].
*   **When to use:** Not given in the sources. [G]
*   **When not to use:** Not given in the sources. [G]

## Background
NeRF-Art was introduced by Wang et al. in 2023 [S2]. It addresses the limitations of previous NeRF stylization methods that either lacked sufficient geometry deformation or required explicit mesh guidance [S2]. The method leverages the large-scale Language-Vision model CLIP to bridge the gap between 2D text prompts and 3D NeRF representations [S2].

## Sources
[S1] Semantically-aware Neural Radiance Fields for Visual Scene Understanding: A Comprehensive Review, https://link.springer.com/article/10.1007/s11263-025-02663-5, fetched 2026-10-27
[S2] NeRF-Art: Text-Driven Neural Radiance Fields Stylization, https://doi.org/10.1109/tvcg.2023.3283400, fetched 2026-10-26
[S3] A survey on 3D editing based on NeRF and 3DGS, https://link.springer.com/article/10.1007/s11704-025-41176-9, fetched 2026-10-28
