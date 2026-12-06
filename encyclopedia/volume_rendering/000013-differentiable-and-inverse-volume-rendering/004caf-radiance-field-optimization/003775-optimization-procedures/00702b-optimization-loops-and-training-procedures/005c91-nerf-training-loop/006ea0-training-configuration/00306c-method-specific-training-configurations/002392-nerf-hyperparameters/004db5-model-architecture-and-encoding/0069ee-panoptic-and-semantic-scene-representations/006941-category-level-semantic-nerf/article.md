# Category-Level Semantic NeRF

Also called: CLA-NeRF

## Overview
Category-Level Semantic NeRF (CLA-NeRF) extends the standard NeRF framework to predict part segmentation logits in addition to density and color, enabling category-level generalization for articulated objects [S1]. Unlike methods that train on specific instances, CLA-NeRF conditions the radiance field on image features extracted from input views, allowing the model to generalize to unseen articulated poses within the same category using only relative camera poses and part segmentation labels for supervision [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of multi-view images $I$ of articulated objects from the same category, their relative camera poses, and per-pixel part segmentation labels. For inference or conditioning, a single input image $I$ is used to extract features.
*   **Outputs:** For a ray $\mathbf{r}$, the model outputs rendered color $\hat{\mathbf{C}}(\mathbf{r})$ and rendered semantic logits $\hat{\mathbf{S}}(\mathbf{r})$.

**Data Structures:**
*   **NeRF Backbone $F_\Theta$:** A multi-layer perceptron (MLP) parameterized by $\Theta$.
*   **Image Encoder $E$:** A convolutional neural network (or similar encoder) that maps an input image $I$ to a feature map $W$.
*   **Sampling Points:** For a ray $\mathbf{r}$, $K$ points are sampled at depths $t_k$. Each point $\mathbf{x}_k = \mathbf{r}(t_k)$ is associated with a viewing direction $\mathbf{d}$.

**Algorithm Steps:**

1.  **Image Feature Extraction:** Given an input image $I$, compute the feature map $W = E(I)$ [S1].
2.  **Coordinate Projection:** For each sampled 3D point $\mathbf{x}_k$ along a ray, project it onto the input image plane to obtain the 2D coordinate $\pi(\mathbf{x}_k)$ [S1].
3.  **Feature Sampling:** Sample the feature map $W$ at coordinate $\pi(\mathbf{x}_k)$ to obtain the context feature vector $W(\pi(\mathbf{x}_k))$ [S1].
4.  **NeRF Forward Pass:** Query the MLP $F_\Theta$ with the positional encoding of the 3D point $\gamma(\mathbf{x}_k)$, the viewing direction $\mathbf{d}$, and the sampled feature $W(\pi(\mathbf{x}_k))$ to predict density $\sigma_k$, color $\mathbf{c}_k$, and semantic logits $\mathbf{s}_k$ [S1]:
    $$ (\sigma_k, \mathbf{c}_k, \mathbf{s}_k) = F_\Theta(\gamma(\mathbf{x}_k), \mathbf{d}, W(\pi(\mathbf{x}_k))) $$
    where $\mathbf{s}_k$ has dimension $P+1$ ($P$ parts plus background) [S1].
5.  **Volume Rendering of Semantics:** Compute the rendered semantic logits $\hat{\mathbf{S}}(\mathbf{r})$ for the ray by summing the weighted logits over $K$ samples [S1]:
    $$ \hat{\mathbf{S}}(\mathbf{r}) = \sum_{k=1}^K \hat{T}_k (1 - \exp(-\sigma_k (t_{k+1} - t_k))) \mathbf{s}_k $$
    where $\hat{T}_k = \exp(-\sum_{k'<k} \sigma_{k'} (t_{k'+1} - t_{k'}))$ is the transmittance [S1].
6.  **Probability Conversion:** Convert rendered logits $\hat{\mathbf{S}}(\mathbf{r})$ to probabilities $\hat{p}_i(\mathbf{r})$ using softmax [S1]:
    $$ \hat{p}_i(\mathbf{r}) = \frac{\exp(\hat{S}_i(\mathbf{r}))}{\sum_{j=1}^{P+1} \exp(\hat{S}_j(\mathbf{r}))} $$
7.  **Loss Computation:** Compute the total loss $\mathcal{L}_{total} = \mathcal{L}_{color} + \lambda \cdot \mathcal{L}_{seg}$ [S1].
    *   **Color Loss:** Uses predictions from both coarse ($\hat{\mathbf{C}}^c$) and fine ($\hat{\mathbf{C}}^f$) networks [S1]:
        $$ \mathcal{L}_{color} = \frac{1}{|R|} \sum_{\mathbf{r} \in R} \left( \frac{||\hat{\mathbf{C}}^c(\mathbf{r}) - \mathbf{C}(\mathbf{r})||^2 + ||\hat{\mathbf{C}}^f(\mathbf{r}) - \mathbf{C}(\mathbf{r})||^2}{2} \right) $$
        where $\mathbf{C}(\mathbf{r})$ is the ground truth color [S1].
    *   **Segmentation Loss:** Multi-class cross-entropy between ground truth probabilities $p_i(\mathbf{r})$ and predicted probabilities from coarse ($\hat{p}_i^c$) and fine ($\hat{p}_i^f$) networks [S1]:
        $$ \mathcal{L}_{seg} = -\frac{1}{|R|} \sum_{\mathbf{r} \in R} \sum_{i=1}^{P+1} \left( p_i(\mathbf{r}) \log \hat{p}_i^c(\mathbf{r}) + p_i(\mathbf{r}) \log \hat{p}_i^f(\mathbf{r}) \right) $$
8.  **Optimization:** Update parameters $\Theta$ of the NeRF backbone and the image encoder $E$ jointly using the total loss [S1].

**Parameters:**
*   $\lambda$: Coefficient modulating the segmentation loss relative to the color loss. Value not given in the sources.
*   $P$: Number of semantic parts. Value not given in the sources.
*   $K$: Number of samples per ray. Value not given in the sources.

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def category_level_semantic_nerf_forward(image, ray_origins, ray_directions, 
                                         image_encoder, nerf_mlp, 
                                         num_samples, near, far):
    """
    Forward pass for Category-Level Semantic NeRF.
    
    Args:
        image: Input image tensor.
        ray_origins: Tensor of shape (H, W, 3), ray origins.
        ray_directions: Tensor of shape (H, W, 3), ray directions.
        image_encoder: Function/Module E to extract features from image.
        nerf_mlp: Function/Module F_Theta for NeRF backbone.
        num_samples: K, number of samples per ray.
        near: Near plane distance.
        far: Far plane distance.
        
    Returns:
        rendered_colors: Tensor of shape (H, W, 3).
        rendered_logits: Tensor of shape (H, W, P+1).
        rendered_probs: Tensor of shape (H, W, P+1).
    """
    # 1. Extract image features
    W = image_encoder(image)
    
    H, W_dim, _ = ray_origins.shape
    # Reshape rays for batch processing
    origins = ray_origins.reshape(-1, 3)
    directions = ray_directions.reshape(-1, 3)
    num_rays = origins.shape[0]
    
    # 2. Sample points along rays
    t_vals = torch.linspace(0., 1., num_samples)
    z_vals = near * (1. - t_vals) + far * t_vals
    # Add noise for stratified sampling (standard NeRF practice, [G])
    noise = torch.rand_like(t_vals)
    z_vals = near * (1. - t_vals) + far * t_vals + (far / num_samples) * noise
    
    # Expand z_vals for all rays
    z_vals = torch.stack([z_vals] * num_rays, dim=0)
    
    # 3D points x_k = o + t_k * d
    points = origins[:, None, :] + z_vals[:, :, None] * directions[:, None, :]
    points = points.reshape(-1, 3)
    
    # 3. Project points to image plane to get coordinates pi(x)
    # Note: This requires camera intrinsics and extrinsics relative to the input image.
    # Assuming a helper function project_to_image exists that handles the projection
    # and returns valid 2D coordinates within the image bounds.
    projected_coords = project_to_image(points, ray_origins, ray_directions, image.shape)
    
    # 4. Sample features from W at projected coordinates
    # Assuming bilinear interpolation
    sampled_features = sample_features(W, projected_coords)
    sampled_features = sampled_features.reshape(-1, sampled_features.shape[-1])
    
    # 5. Query NeRF MLP
    # gamma is positional encoding
    encoded_points = positional_encoding(points)
    directions_enc = positional_encoding(directions.repeat_interleave(num_samples, dim=0))
    
    # Concatenate position, direction, and image feature
    input_tensor = torch.cat([encoded_points, directions_enc, sampled_features], dim=-1)
    
    # MLP outputs sigma, color, logits
    # F_Theta returns (sigma, color, logits)
    sigma, color, logits = nerf_mlp(input_tensor)
    
    # Reshape back to ray structure
    sigma = sigma.reshape(num_rays, num_samples)
    color = color.reshape(num_rays, num_samples, 3)
    logits = logits.reshape(num_rays, num_samples, logits.shape[-1])
    
    # 6. Volume Rendering
    # Compute deltas
    deltas = z_vals[:, 1:] - z_vals[:, :-1]
    # Add infinity for the last delta
    deltas = torch.cat([deltas, torch.ones_like(deltas[:, :1]) * 1e10], dim=1)
    
    # Alpha values
    alpha = 1.0 - torch.exp(-sigma * deltas)
    
    # Transmittance
    T = torch.cumprod(1.0 - alpha + 1e-10, dim=1)
    T = torch.cat([torch.ones_like(T[:, :1]), T[:, :-1]], dim=1)
    
    # Weights
    weights = alpha * T
    
    # Render Color
    rendered_colors = torch.sum(weights[:, :, None] * color, dim=1)
    
    # Render Logits
    rendered_logits = torch.sum(weights[:, :, None] * logits, dim=1)
    
    # Convert Logits to Probabilities via Softmax
    rendered_probs = torch.softmax(rendered_logits, dim=-1)
    
    return rendered_colors, rendered_logits, rendered_probs

def compute_loss(rendered_colors_c, rendered_colors_f, rendered_probs_c, 
                 rendered_probs_f, ground_truth_colors, ground_truth_probs, 
                 lambda_seg):
    """
    Compute total loss for CLA-NeRF.
    
    Args:
        rendered_colors_c: Coarse network color predictions.
        rendered_colors_f: Fine network color predictions.
        rendered_probs_c: Coarse network semantic probabilities.
        rendered_probs_f: Fine network semantic probabilities.
        ground_truth_colors: Ground truth colors.
        ground_truth_probs: Ground truth semantic probabilities (one-hot or soft).
        lambda_seg: Weight for segmentation loss.
        
    Returns:
        total_loss: Scalar loss value.
    """
    # Color Loss
    l_color_c = torch.mean((rendered_colors_c - ground_truth_colors) ** 2)
    l_color_f = torch.mean((rendered_colors_f - ground_truth_colors) ** 2)
    l_color = (l_color_c + l_color_f) / 2.0
    
    # Segmentation Loss (Cross Entropy)
    # p_i(r) log p_hat_i(r)
    # Using log_softmax for numerical stability
    log_probs_c = torch.log(rendered_probs_c + 1e-10)
    log_probs_f = torch.log(rendered_probs_f + 1e-10)
    
    l_seg_c = -torch.mean(ground_truth_probs * log_probs_c)
    l_seg_f = -torch.mean(ground_truth_probs * log_probs_f)
    l_seg = l_seg_c + l_seg_f
    
    total_loss = l_color + lambda_seg * l_seg
    
    return total_loss
```

## Operating characteristics
*   **Time Complexity:** Training requires joint optimization of the NeRF MLP and the image encoder, which is computationally intensive due to the volume rendering loop and the additional feature sampling/projection steps [S1].
*   **Memory Complexity:** Requires storing the feature map $W$ from the image encoder and the MLP parameters [S1].
*   **Strengths:** Enables category-level generalization for articulated objects without requiring per-object optimization [S1].
*   **Limitations:** Requires part segmentation labels for supervision [S1]. The formulation still requires lengthy optimization if not conditioned on image features, but the category-level variant mitigates this by sharing knowledge [S1].
*   **When to use:** When the goal is to model articulated objects from a specific category (e.g., chairs, tables) and generalize to unseen poses, given multi-view images and segmentation masks [S1].
*   **When not to use:** For single-instance reconstruction without category constraints, or when semantic labels are unavailable [S1].

## Background
Category-Level Semantic NeRF (CLA-NeRF) was introduced in the paper "CLA-NeRF: Category-Level Articulated Neural Radiance Field" [S1]. It builds upon the NeRF framework [Parent] and extends it to handle articulated objects by predicting part segmentation and inferring joint attributes [S1]. The method addresses the limitation of standard NeRF, which typically requires lengthy optimization for each specific object and does not share knowledge between different objects of the same category [S1].

## Sources
[S1] CLA-NeRF: Category-Level Articulated Neural Radiance Field, https://doi.org/10.1109/icra46639.2022.9812272, fetched 2026-10-29
