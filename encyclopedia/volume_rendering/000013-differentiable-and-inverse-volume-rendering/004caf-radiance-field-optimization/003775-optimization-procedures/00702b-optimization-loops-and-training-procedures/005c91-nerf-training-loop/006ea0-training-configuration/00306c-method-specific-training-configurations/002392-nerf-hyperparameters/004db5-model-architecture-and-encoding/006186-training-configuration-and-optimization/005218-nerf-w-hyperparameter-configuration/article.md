# NeRF-W Hyperparameter Configuration
Also called: NeRF-W Training Parameters

## Overview
NeRF-W (NeRF in the Wild) hyperparameter configuration defines the specific training settings for the NeRF-W method, which extends the canonical NeRF architecture [13550-model-architecture-and-encoding.md] to handle unconstrained photo collections containing transient objects and varying lighting. It distinguishes itself by employing a dual-MLP structure (Static and Transient/Uncertainty) and specific latent embeddings to separate geometry from dynamic elements. The configuration was optimized for the Brandenburg Gate scene of the Phototourism dataset and reused for all other scenes in that collection [S1].

## How it works
The method builds on the shared principles of [Training Configuration and Optimization](18409-training-configuration-and-optimization.md), specifically utilizing the canonical NeRF architecture [13550-model-architecture-and-encoding.md] with a dual-branch MLP. The optimization loop uses the Adam optimizer and a step-wise learning rate schedule [11916-depth-guided-nerf-training-configuration.md, 14635-nerf-w-hyperparameter-configuration.md].

### Inputs and Outputs
- **Inputs**: Unordered image collection, camera poses, and optionally segmentation masks for transient objects.
- **Outputs**: A trained neural radiance field model (Static and Transient MLPs, embeddings) capable of novel view synthesis.

### Data Structures
The model consists of three main components:
1.  **Base MLP**: 8 layers, 512 hidden units each. Predicts density $\sigma$ and color $\mathbf{c}$ for the static scene.
2.  **Static MLP**: 4 layers, 128 hidden units each.
3.  **Transient/Uncertainty MLP**: 4 layers, 128 hidden units each. Handles dynamic objects and view-dependent effects.

**Positional Encoding**:
- Position: 15 frequencies.
- Viewing Direction: 4 frequencies.

**Latent Embeddings**:
- Appearance embedding dimension $n(a) = 48$.
- Transient object embedding dimension $n(\tau) = 16$.

### Numbered Steps
1.  **Preprocessing**: Filter low-quality images (NIMA score < 3) and images where transient objects occupy >80% of the area [S1].
2.  **Ray Sampling**: Sample 512 points per ray for the coarse model and 512 points for the fine model, totaling 1024 points per ray during training. During evaluation, double this to 2048 points per ray [S1].
3.  **Forward Pass**:
    - Encode position and viewing direction using the specified frequencies.
    - Query the Base MLP for density and color.
    - Query the Static and Transient/Uncertainty MLPs, conditioned on appearance and transient embeddings respectively.
4.  **Volume Rendering**: Integrate color and density along the ray using standard volume rendering equations [13550-model-architecture-and-encoding.md].
5.  **Loss Computation**:
    - Compute photometric loss (L1 loss) between rendered and ground truth colors.
    - Apply L1 regularizer with multiplier $\lambda_u = 0.01$ [S1].
    - If segmentation masks are available, exclude rays belonging to dynamic objects from the loss calculation to prevent the transient head from dominating [S2].
6.  **Optimization**:
    - Use Adam optimizer.
    - Batch size: 2048.
    - Initial learning rate: 0.001.
    - Decay learning rate ten-fold every 150,000 iterations.
    - Total iterations: 300,000 [S1].
7.  **Evaluation**: Render images using 2048 samples per ray [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# NeRF-W Training Configuration
# Hyperparameters from [S1]
BASE_MLP_LAYERS = 8
BASE_MLP_HIDDEN = 512
STATIC_MLP_LAYERS = 4
STATIC_MLP_HIDDEN = 128
TRANSIENT_MLP_LAYERS = 4
TRANSIENT_MLP_HIDDEN = 128
POS_FREQ = 15
VIEW_FREQ = 4
APPEARANCE_DIM = 48
TRANSIENT_DIM = 16
SAMPLES_PER_RAY_TRAIN = 512  # Coarse + Fine
SAMPLES_PER_RAY_EVAL = 2048
BATCH_SIZE = 2048
INIT_LR = 0.001
LR_DECAY_FACTOR = 10
LR_DECAY_ITER = 150000
TOTAL_ITER = 300000
L1_REG_MULTIPLIER = 0.01
MIN_IMPORTANCE_THRESHOLD = 0.03

def train_nerf_w(images, poses, masks=None):
    # Initialize models
    base_mlp = MLP(layers=BASE_MLP_LAYERS, hidden=BASE_MLP_HIDDEN)
    static_mlp = MLP(layers=STATIC_MLP_LAYERS, hidden=STATIC_MLP_HIDDEN)
    transient_mlp = MLP(layers=TRANSIENT_MLP_LAYERS, hidden=TRANSIENT_MLP_HIDDEN)
    
    # Initialize embeddings
    appearance_embeddings = Embedding(num_images=NUM_IMAGES, dim=APPEARANCE_DIM)
    transient_embeddings = Embedding(num_images=NUM_IMAGES, dim=TRANSIENT_DIM)
    
    optimizer = Adam(params=list(base_mlp.parameters()) + 
                     list(static_mlp.parameters()) + 
                     list(transient_mlp.parameters()) + 
                     list(appearance_embeddings.parameters()) + 
                     list(transient_embeddings.parameters()), 
                     lr=INIT_LR)
    
    for iteration in range(TOTAL_ITER):
        # Learning rate scheduling
        current_lr = INIT_LR * (LR_DECAY_FACTOR ** (iteration // LR_DECAY_ITER))
        for param_group in optimizer.param_groups:
            param_group['lr'] = current_lr
            
        # Sample batch of rays
        rays = sample_rays(images, poses, batch_size=BATCH_SIZE)
        
        # Sample points along rays
        # During training: 512 coarse + 512 fine = 1024 total
        # During eval: 2048 total
        if iteration < TOTAL_ITER: # Training phase
            num_samples = SAMPLES_PER_RAY_TRAIN
        else:
            num_samples = SAMPLES_PER_RAY_EVAL
            
        points = sample_points_along_rays(rays, num_samples=num_samples)
        
        # Encode positions and viewing directions
        pos_encoded = positional_encoding(points[:, :3], freq=POS_FREQ)
        view_encoded = positional_encoding(points[:, 3:6], freq=VIEW_FREQ)
        
        # Get embeddings for each ray
        appearance_emb = appearance_embeddings[rays.image_indices]
        transient_emb = transient_embeddings[rays.image_indices]
        
        # Forward pass
        # Base MLP predicts density and color
        base_output = base_mlp(pos_encoded, view_encoded, appearance_emb)
        sigma_base = base_output['density']
        color_base = base_output['color']
        
        # Static and Transient MLPs
        static_output = static_mlp(pos_encoded, view_encoded, appearance_emb)
        transient_output = transient_mlp(pos_encoded, view_encoded, transient_emb)
        
        # Combine outputs (specific combination logic not detailed in [S1], 
        # assuming standard volume rendering with static/transient contributions)
        # [G] Standard NeRF-W formulation typically blends static and transient colors
        # weighted by importance or uncertainty.
        final_color = volume_render(points, sigma_base, static_output['color'], transient_output['color'])
        
        # Compute Loss
        gt_colors = rays.gt_colors
        loss = L1Loss(final_color, gt_colors)
        
        # Apply L1 regularizer
        loss += L1_REG_MULTIPLIER * L1Regularizer(transient_output['uncertainty'])
        
        # Handle transient objects using masks if available [S2]
        if masks is not None:
            # Exclude rays belonging to dynamic objects
            valid_mask = ~masks[rays.image_indices]
            loss = (loss * valid_mask).mean()
            
        # Backpropagation
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        if iteration % 1000 == 0:
            print(f"Iteration {iteration}, Loss: {loss.item()}")
```

### Parameters
- **Base MLP**: 8 layers, 512 hidden units [S1].
- **Static/Transient MLPs**: 4 layers, 128 hidden units [S1].
- **Positional Encoding**: 15 frequencies for position, 4 for viewing direction [S1].
- **Sampling**: 512 points per ray per model (coarse and fine) during training (1024 total), doubled to 2048 during evaluation [S1].
- **Appearance Embedding**: Dimension 48 [S1].
- **Transient Embedding**: Dimension 16 [S1].
- **L1 Regularizer Multiplier**: $\lambda_u = 0.01$ [S1].
- **Minimum Importance Threshold**: $\beta_{min} = 0.03$ [S1].
- **Optimizer**: Adam, batch size 2048, initial learning rate 0.001, decaying ten-fold every 150,000 iterations, over 300,000 iterations total [S1].

### Edge Cases and Pitfalls
- **Transient Object Dominance**: Directly using the transient NeRF head without masking can cause the transient network to dominate the rendered color because it converges faster than the geometry MLP, leading scene structures to be modeled as view-dependent transient effects rather than geometry [S2].
- **Mask Imperfection**: Semantic masks for background are not perfect and may contain foreground structures, which can lead to incorrect free-space penalties [S2].

## Subtopics

### Transient Object Handling via Segmentation Masks
A method to handle dynamic objects in Internet photo collections by using segmentation masks to exclude rays belonging to dynamic objects during training. This avoids the issue where a transient NeRF head dominates rendered color, which occurs because the transient NeRF converges faster than the geometry MLP [S2].

## Operating characteristics
- **Time Complexity**: Training requires 300,000 iterations with a batch size of 2048 [S1].
- **Memory Complexity**: Depends on the number of images and the embedding dimensions (48 for appearance, 16 for transient) [S1].
- **Performance**: Optimized for the Brandenburg Gate scene of the Phototourism dataset and reused for remaining scenes [S1].
- **Strengths**: Handles unconstrained photo collections with transient objects and varying lighting.
- **Limitations**: Requires segmentation masks for optimal handling of transient objects; performance may degrade if masks are inaccurate [S2].

## Background
NeRF-W (NeRF in the Wild) was introduced in the paper "NeRF in the Wild: Neural Radiance Fields for Unconstrained Photo Collections" [S1]. It extends the original NeRF method to handle real-world photo collections, which often contain transient objects (people, cars) and varying lighting conditions. The hyperparameter configuration was determined through a grid search on the Brandenburg Gate scene of the Phototourism dataset [S1].

## Sources
[S1] NeRF in the Wild: Neural Radiance Fields for Unconstrained Photo Collections, https://doi.org/10.1109/cvpr46437.2021.00713, fetched 2026-10-26
[S2] Neural 3D Reconstruction in the Wild, https://doi.org/10.1145/3528233.3530718, fetched 2026-10-29
