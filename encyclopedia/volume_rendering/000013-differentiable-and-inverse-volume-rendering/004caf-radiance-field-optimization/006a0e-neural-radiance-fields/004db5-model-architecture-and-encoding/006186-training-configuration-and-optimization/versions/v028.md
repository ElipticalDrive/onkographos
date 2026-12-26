# Training Configuration and Optimization
## Overview
This family defines the hyperparameter configurations, optimization schedules, and loss formulations required to train Neural Radiance Field (NeRF) models [G]. It addresses the problem of converging the implicit radiance field representation to match observed images by specifying optimizer settings, learning rate schedules, and specific loss weights for auxiliary tasks [G]. It differs from sibling methods by focusing on the numerical stability and convergence criteria of the training loop rather than the architectural definition of the MLP or the sampling strategy itself [G].
## Shared principles
The training configuration relies on the canonical NeRF architecture [Model Architecture and Encoding](13550-model-architecture-and-encoding.md), which uses a dual-branch MLP to predict density $\sigma$ and color $\mathbf{c}$ [G]. The optimization loop generally follows these shared principles:
1. **Ray Sampling:** Rays are sampled through the scene, and the MLP is queried at discrete points along each ray [G].
2. **Volume Rendering:** Color and depth are computed via volumetric rendering, integrating the MLP outputs along the ray [G].
3. **Loss Computation:** A photometric loss (typically Mean Squared Error) is computed between the rendered image and the ground truth [G].
4. **Optimization:** The Adam optimizer is used to update the MLP weights and any auxiliary embeddings [Depth-Guided NeRF Training Configuration](11916-depth-guided-nerf-training-configuration.md), [NeRF-W Hyperparameter Configuration](14635-nerf-w-hyperparameter-configuration.md).
5. **Learning Rate Scheduling:** A step-wise or decay-based learning rate schedule is applied to stabilize convergence [Depth-Guided NeRF Training Configuration](11916-depth-guided-nerf-training-configuration.md), [NeRF-W Hyperparameter Configuration](14635-nerf-w-hyperparameter-configuration.md).
## Subtopics

### [Depth-Guided NeRF Training Configuration](11916-depth-guided-nerf-training-configuration.md)
Integrates depth priors to resolve geometric ambiguity in sparse-view scenarios. It distinguishes itself by adding a weighted depth loss and applying dropout to the positional encoding layers to prevent overfitting. Choose this when ground truth depth maps are available.

### [CLIPNeRF Training Configuration](12073-clipnerf-training-configuration.md)
Enables text-guided stylization by optimizing the radiance field to align with CLIP embeddings. It differs by freezing density parameters and minimizing a directional loss in the CLIP latent space rather than pixel-wise photometric error. Choose this for style transfer or text-guided generation.

### [NeRF-W Hyperparameter Configuration](14635-nerf-w-hyperparameter-configuration.md)
Handles unconstrained photo collections with transient objects (e.g., pedestrians). It distinguishes itself by using dual MLPs (static and transient) and appearance/transient embeddings to separate static geometry from dynamic elements. Choose this for "in-the-wild" datasets with moving objects.

## Background
The canonical NeRF training configuration was introduced by Mildenhall et al. in 2020 [G]. It established the standard use of Adam optimization with a specific learning rate schedule and positional encoding [G]. Subsequent works have adapted this configuration to handle specific challenges: depth supervision [Depth-Guided NeRF Training Configuration](11916-depth-guided-nerf-training-configuration.md), semantic/style guidance [CLIPNeRF Training Configuration](12073-clipnerf-training-configuration.md), and transient objects [NeRF-W Hyperparameter Configuration](14635-nerf-w-hyperparameter-configuration.md).
## Sources
-
