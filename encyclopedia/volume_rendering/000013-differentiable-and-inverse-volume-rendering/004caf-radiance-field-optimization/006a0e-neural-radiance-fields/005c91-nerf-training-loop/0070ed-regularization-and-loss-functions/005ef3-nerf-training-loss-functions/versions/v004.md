# NeRF Training Loss Functions

Also called: NeRF Loss

## Overview
NeRF Training Loss Functions define the objective used to optimize the parameters of a Neural Radiance Field during the training loop [S1, S2]. The primary goal is to minimize the discrepancy between the volume-rendered images synthesized by the network and the ground-truth input images [S1, S2]. While standard formulations rely exclusively on photometric consistency, these variants extend the objective to include semantic, instance, or temporal constraints to handle dynamic scenes, sparse views, or multi-task learning [S1, S2], distinguishing them from the base [Training Configuration](2332-training-configuration.md) setup.

## How it works
**Inputs:**
- Ground-truth RGB images $C(r)$ for sampled rays $r$ [S1, S2].
- Optional auxiliary data: optical flow masks $M$, semantic segmentation maps, or object tracks $T_k$ [S1, S2].
- Network parameters $\theta$ (MLP weights) and optional track parameters $T_{k,i}$ [S2].
- Rendered color predictions $\hat{C}(r)$ from coarse and/or refined networks [S1].

**Outputs:**
- Scalar loss value $L$ used for backpropagation [G].
- Gradients $\nabla_\theta L$ and $\nabla_{T_{k,i}} L$ [G].

**Data Structures:**
- Ray batch: A set of rays $R(p)$ passing through pixel coordinates $p$ [S1].
- Rendered Color $\hat{C}(r)$: A 3-channel vector resulting from differentiable volume rendering [G].
- Ground Truth Color $C(r)$: A 3-channel vector from the input image [S1].

**Formulas:**
The base photometric loss is the Mean Squared Error (MSE) between rendered and ground truth colors [S1, S2]. In two-stage NeRF variants (coarse and fine networks), the loss sums errors from both stages [S1]:

$$
L_{color} = \sum_{r \in R(p)} \left( \|\hat{C}_c(r) - C(r)\|^2 + \|\hat{C}_r(r) - C(r)\|^2 \right)
$$

Where $\hat{C}_c(r)$ is the color predicted by the coarse network [S1], $\hat{C}_r(r)$ is the color predicted by the refined network [S1], $C(r)$ is the true color [S1], and $R(p)$ is the set of rays passing through pixel $p$ [S1].

For semantic or dynamic scene extensions, additional loss terms are added [S2]:

$$
\arg \min_{\theta, T_{k,i}} L_{rgb}(\theta, T_{k,i}) + L_{sem}(\theta, T_{k,i})
$$

Where $L_{rgb}$ is the MSE between synthesized and ground truth color [S2], $L_{sem}$ is the per-pixel softmax cross-entropy between synthesized semantics and input 2D semantic segmentation [S2], and $T_{k,i}$ represents object track parameters for instance $k$ at step $i$ [S2].

For optical flow-assisted training:

$$
L = L_{color} + M \cdot L_{flow}
$$

Where $M$ is the optical flow mask [S1] and $L_{flow}$ is the optical flow loss [S1].

**Algorithm:**
```python
def compute_nerf_loss(rays, ground_truth, mask, semantics, tracks, theta):
    # 1. Differentiable volume rendering
    rendered_colors = []
    for r in rays:
        c = zeros(3)
        T = 1.0
        for t in sample_points_along_ray(r):
            sigma, color = query_network(t, theta)
            alpha = 1.0 - exp(-sigma * delta_t)
            c += T * alpha * color
            T *= 1.0 - alpha
        rendered_colors.append(c)
    rendered_colors = stack(rendered_colors)

    # 2. Photometric loss (MSE)
    loss_rgb = sum((rendered_colors - ground_truth)**2) / len(rays)

    # 3. Auxiliary losses
    loss_sem = 0.0
    loss_flow = 0.0
    if semantics is not None:
        rendered_logits = query_semantic_network(rays, theta, tracks)
        probs = softmax(rendered_logits, dim=-1)
        loss_sem = -sum(ground_truth_sem * log(probs + 1e-8)) / len(rays)
    if mask is not None:
        flow_warped = warp_image(rendered_colors, estimated_flow)
        loss_flow = sum(abs(flow_warped - target_flow)) / len(rays)

    # 4. Aggregate
    total_loss = loss_rgb + (mask * loss_flow) + loss_sem

    # 5. Gradient descent step
    gradients = compute_gradients(total_loss, theta, tracks)
    theta -= learning_rate * gradients.theta
    tracks -= learning_rate * gradients.tracks
    return total_loss
```

**Parameters:**
- Weight for flow/semantic terms: Not given in the sources.
- Mask $M$: Binary or soft mask indicating valid flow regions [S1].

**Edge Cases:**
- Sparse views: Standard NeRF may produce blurred views; flow-assisted losses help constrain geometry under fewer views [S1].
- Refractive surfaces: Boundary regularizer ignores error of occluded regions if the last accumulated transmittance is below 0.5 [S3].

## Subtopics

### PNF Model Losses and Training
Panoptic Neural Fields (PNF) extend the loss to include semantic and instance awareness [S2]. It jointly optimizes network parameters $\theta$ and object tracks $T_{k,i}$ to reproduce RGB images and predicted 2D semantic images [S2]. The loss combines RGB mean squared error ($L_{rgb}$) and per-pixel softmax cross-entropy for semantics ($L_{sem}$) [S2]. This approach allows the model to distinguish between "stuff" (background) and "things" (objects), with instance outputs being zero for stuff functions [S2].

### Refractive NeRF Optimization
Optimization of three MLPs ($F_\theta, F_\phi, F_\psi$) uses a combined loss of re-rendering error, boundary regularizer, and smoothness regularizer [S3]. The re-rendering loss compares ground truth $C(r)$ with coarse and fine rendered colors: $L_{RGB} = \|C(r) - \hat{C}_c(r_c)\|^2_2 + \|C(r) - \hat{C}_f(sort(r_c \cup r_f))\|^2_2$ [S3]. The boundary regularizer updates only the fine network density to preserve visual quality and eliminate blurry artifacts on the refractive surface: $L_{BD} = \mathbb{1}(T_{f, N_c+N_f+1} > 0.5) \cdot \|C(r) - T_{f, N_c+N_f+1} C'(d_{f, N_c+N_f})\|_1$, where $\mathbb{1}(\cdot)$ is an indicator function that ignores occluded regions if the last accumulated transmittance is below 0.5 [S3]. The smoothness regularizer applies an L2 gradient penalty on a tile of directions $d'$ to smooth the boundary skybox: $L_S = 0.5 \cdot \|(-1 \ 1 * C'(d'))\|^2_2 + 0.5 \cdot \|(1 \ -1 * C'(d'))\|^2_2$ [S3].

### [Unbiased Score Distillation](21729-unbiased-score-distillation.md)
Unbiased Score Distillation (USD) rectifies bias in traditional Score Distillation Sampling by substituting biased unconditional noise predictions of multi-view diffusion models with true unconditional noise from a pre-trained 2D diffusion model. Unlike methods enforcing multi-view consistency via restrictive volume or ray aggregation, USD uses the optimized radiance field itself as a consistency prior, allowing full freedom in camera pose selection during optimization. Choose this when training from text-to-image diffusion priors without multi-view supervision constraints.

## Operating characteristics
- **Complexity:** The addition of semantic or flow losses increases computational overhead per ray due to extra network heads (logits for semantics) and loss computations (cross-entropy, flow warping) [S1, S2].
- **Performance:** Flow-assisted NeRF improves PSNR under very few views (e.g., 2-view) compared to standard NeRF [S1]. PNF enables reconstruction of novel object categories and semantic consistency [S2]. Refractive NeRF reconstructs scenes with transparent objects using boundary and smoothness regularizers [S3].
- **Limitations:** Standard NeRF losses are prone to losing details and blurring under sparse views [S1]. Refractive optimization requires pre-reconstructed proxy geometry and refractive index voxel grids [S3].
- **When to use:** Use photometric MSE for standard multi-view synthesis [S1]. Use semantic/instance losses for object-aware or dynamic scene reconstruction [S2]. Use flow-assisted losses for sparse-view scenarios [S1]. Use boundary and smoothness regularizers for scenes containing refractive surfaces [S3].

## Background
Photometric MSE losses form the foundation of NeRF training [S1, S2]. Variants incorporating optical flow were proposed to address poor performance with fewer input views [S1]. Panoptic Neural Fields introduced semantic and instance losses to enable object-aware scene representation [S2]. Refractive NeRF optimization extends this to handle transparent and refractive objects using boundary and smoothness regularizers [S3]. Unbiased Score Distillation adapts diffusion priors for text-to-3D radiance field generation without requiring multi-view consistency constraints [G].

## Sources
[S1] Bidirectional Optical Flow NeRF: High Accuracy and High Quality under Fewer Views, https://doi.org/10.1609/aaai.v37i1.25109, fetched 2026-10-29
[S2] Panoptic Neural Fields: A Semantic Object-Aware Neural Scene Representation, https://doi.org/10.1109/cvpr52688.2022.01253, fetched 2026-10-26
[S3] Sampling Neural Radiance Fields for Refractive Objects, https://doi.org/10.1145/3550340.3564234, fetched 2026-10-26
