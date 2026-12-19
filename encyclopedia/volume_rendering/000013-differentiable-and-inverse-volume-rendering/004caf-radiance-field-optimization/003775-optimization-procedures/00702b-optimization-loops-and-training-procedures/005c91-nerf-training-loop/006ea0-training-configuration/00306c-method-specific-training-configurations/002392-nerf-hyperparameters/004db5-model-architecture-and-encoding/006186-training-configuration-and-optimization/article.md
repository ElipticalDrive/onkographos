# Training Configuration and Optimization
## Overview
This family defines the specific hyperparameters, loss functions, and optimization schedules required to train Neural Radiance Field (NeRF) models [G]. It addresses the problem of converging the dual-branch MLP to accurately represent scene geometry and appearance from sparse or unconstrained input views [G]. It differs from sibling methods by focusing on the configuration of the training loop (e.g., learning rates, sampling strategies, loss weights) rather than architectural modifications or encoding schemes [G].
## Shared principles
The training loop relies on these shared mechanisms:
- Optimizer: Adam updates MLP weights [G].
- Loss Function: Photometric Mean Squared Error (MSE) or L1 loss between rendered pixel colors and ground truth images, or directional CLIP loss for text-guided optimization [G].
- Learning Rate Schedule: Step-wise or exponential decay applies to the learning rate over 300,000 to 500,000 steps [G].
- Sampling: Rays are sampled through the scene, and points are queried along these rays using stratified or importance sampling for 128–1024 samples per ray [G].
## Subtopics

### [Depth-Guided NeRF Training Configuration](11916-depth-guided-nerf-training-configuration.md)
Augments standard training with depth supervision. It introduces a depth loss term weighted by $\lambda$, an uncertainty weight $\gamma$, dropout regularization, and a separate learning rate for the depth scale parameter. It differs by optimizing a specific depth threshold $\tau$ for uncertainty evaluation. Choose when depth supervision improves geometry reconstruction.

### [CLIPNeRF Training Configuration](12073-clipnerf-training-configuration.md)
Enables text-guided stylization. It optimizes the radiance field to match CLIP embeddings rather than pixel colors, using efficient patch-based sampling to avoid memory constraints. It freezes density parameters and updates only color/non-density parameters. Choose for text-guided stylization or semantic alignment.

### [NeRF-W Hyperparameter Configuration](14635-nerf-w-hyperparameter-configuration.md)
Optimized for unconstrained photo collections with transient objects. It employs a dual-MLP structure (Static and Transient/Uncertainty) with specific latent embeddings for appearance and transient objects. It uses L1 loss and L1 regularization on uncertainty. Choose for unconstrained photo collections with transient objects and varying lighting.

## Background
The canonical NeRF training configuration was introduced by Mildenhall et al. in "NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis" (2020) [G]. It established the baseline of using Adam, MSE loss, and hierarchical positional encoding [G]. Subsequent works like NeRF-W and CLIPNeRF adapted these configurations to handle specific challenges like transient objects and text-guided generation, respectively [G].
## Sources
