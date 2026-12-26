# Adaptive View Selection for Inpainting

Also called: 3D Inpainting Component, 3D Inpainting Component with Adaptive View Selection, Adaptive Weight Inpainting, Gradient-Based View Selection

## Overview
This method addresses the inconsistency artifacts inherent in applying 2D inpainting priors to occluded regions in Neural Radiance Fields (NeRFs) by dynamically selecting which training views contribute to the optimization of the occluded area [S1]. Unlike standard NeRF editing that applies uniform guidance, it employs a regional average gradient metric to determine whether the occluded region should rely on the appearance prior from a pretrained 2D inpainter or on supplementary geometric and photometric information from other visible views [S1]. This ensures multi-view consistency while preserving texture details in complex occluded areas [S1]. It builds on [Inpainting and Object Removal](17712-inpainting-and-object-removal.md).

## How it works
The method operates on a pre-trained NeRF representation $f_\theta: (\mathbf{x}, \mathbf{d}) \to (\sigma, \mathbf{c})$ [G]. It assumes a binary or probabilistic mask $M$ identifying the occluded region (object removal target) in the input views [G]. The core innovation is the "3D Inpainting Component" which integrates a 2D inpainter (e.g., LaMa) and an adaptive view selection mechanism based on regional texture richness [S1].

### Inputs and Outputs
*   **Inputs:**
    *   Pre-trained NeRF model parameters $\theta$ [G].
    *   Input views $V = \{I_1, ..., I_K\}$ with corresponding camera poses [G].
    *   Binary mask $M$ indicating the occluded region in the target view (and inferred masks for other views via an object segmentation network [S1]).
    *   2D Inpainter model (e.g., LaMa) to generate appearance priors $C_l$ for occluded pixels [S1].
*   **Outputs:**
    *   Updated NeRF parameters $\theta'$ that reconstruct the scene with the occluded object removed and the background/foreground seamlessly inpainted [S1].

### Data Structures
*   **Ray Set $R$:** A set of rays sampled from the input views [G]. Each ray $r$ is defined by origin $\mathbf{o}_r$ and direction $\mathbf{d}_r$ [G].
*   **Predicted Mask $\hat{P}(r)$:** A scalar value (0 or 1, or probability) indicating whether ray $r$ passes through the occluded region [S1].
*   **Sub-regions:** The occluded area in each view is divided into multiple sub-regions (patches) to evaluate local gradient statistics [S1].

### Numbered Steps
1.  **2D Prior Generation:** For each input view, apply the pretrained 2D inpainter to the masked region to generate an initial color prior image $I_l$ [S1]. For a ray $r$ passing through the occluded area, let $C_l(r)$ be the color value from $I_l$ at the corresponding pixel coordinate [S1].
2.  **Sub-region Division:** Divide the occluded region in the current view into $N$ sub-regions (patches) [S1].
3.  **Gradient Evaluation:** For each sub-region $k$, calculate the average gradient of the rendered NeRF output $\hat{g}_k$ and the average gradient of the 2D inpainted prior $g_k$ [S1].
    *   Let $\nabla \hat{g}_k$ be the average gradient magnitude of the NeRF-rendered image in sub-region $k$ [S1].
    *   Let $\nabla g_k$ be the average gradient magnitude of the 2D inpainted prior image in sub-region $k$ [S1].
4.  **Adaptive Weight Calculation:** Determine the adaptive weight $\lambda_k$ for each sub-region based on the texture richness comparison [S1]:
    $$
    \lambda_k = \begin{cases} 
    1 & \text{if } \nabla \hat{g}_k > \tau \cdot \nabla g_k \\
    0 & \text{if } \nabla \hat{g}_k \le \tau \cdot \nabla g_k 
    \end{cases}
    $$
    where $\tau$ is a threshold hyperparameter [S1].
    *   **Interpretation:** If $\lambda_k = 1$, the NeRF's current prediction has richer texture than the 2D prior, so the loss relies on the NeRF's consistency with ground truth (if visible in other views) or standard reconstruction [S1]. If $\lambda_k = 0$, the 2D prior is considered more reliable or necessary, and the loss pulls the NeRF towards the 2D inpainted color $C_l(r)$ [S1].
5.  **Loss Formulation:** Compute the total reconstruction loss $L$ for rays $r \in R$ using the adaptive weights [S1]:
    $$
    L = \lambda L_{NonOcc} + (1 - \lambda) L_{Occ}
    $$
    Where:
    *   $L_{NonOcc}$ is the loss for non-occluded areas (or areas where the NeRF is confident):
        $$
        L_{NonOcc} = \sum_{r \in R} (1 - \hat{P}(r)) \left[ \|\hat{C}_c(r) - C(r)\|_2^2 + \|\hat{C}_f(r) - C(r)\|_2^2 \right]
        $$
        Here, $\hat{C}_c(r)$ and $\hat{C}_f(r)$ are the coarse and fine network outputs of the NeRF, and $C(r)$ is the ground truth color [S1].
    *   $L_{Occ}$ is the loss for occluded areas guided by the 2D prior:
        $$
        L_{Occ} = \sum_{r \in R} \hat{P}(r) \left[ \|\hat{C}_c(r) - C_l(r)\|_2^2 + \|\hat{C}_f(r) - C_l(r)\|_2^2 \right]
        $$
        Here, $C_l(r)$ is the color from the 2D inpainted prior [S1].
6.  **Optimization:** Minimize $L$ with respect to $\theta$ using an optimizer (e.g., Adam) [S1]. The mask $\hat{P}(r)$ is typically derived from a segmentation network constrained by depth information to ensure multi-view consistency [S1].

### Formulas and Definitions
*   **Adaptive Weight $\lambda$:** A binary switch per sub-region/ray based on gradient comparison [S1].
*   **Threshold $\tau$:** A hyperparameter controlling the sensitivity of the view selection [S1].
*   **$\hat{C}_c(r), \hat{C}_f(r)$:** Coarse and fine predicted colors from the NeRF [S1].
*   **$C_l(r)$:** Color of the corresponding pixel in the 2D inpainting image for ray $r$ [S1].
*   **$C(r)$:** Actual ground truth color of the input view for ray $r$ [S1].
*   **$\lambda_1, \lambda_2, \lambda_3$:** Weights for the object segmentation network losses (region-encoding, RGB, depth) [S1].

### Parameters
*   **$\tau$:** Threshold for gradient comparison. Not given in the sources.
*   **$\lambda_1, \lambda_2, \lambda_3$:** Weights for the object segmentation network losses (region-encoding, RGB, depth). Not given in the sources.

### Edge Cases and Pitfalls
*   **Uniform Strategy Misjudgment:** Applying a single global weight to the entire occluded area can fail to recover details if some parts of the occlusion have rich texture (relying on NeRF) and others are smooth (relying on 2D prior) [S1].
*   **2D Inpainter Inconsistency:** Single 2D inpainting does not consider 3D consistency [S1]. The method addresses this by using the gradient check to only accept 2D priors when the NeRF's current state is insufficient (low gradient) or when other views provide better supplementary information [S1].
*   **Mask Accuracy:** The method relies on accurate masks $M$ for all views [S1]. The method uses an object segmentation network to infer masks for other views under depth constraints [S1]. Errors in mask propagation can lead to incorrect view selection [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F

def compute_average_gradient(image_tensor):
    """Compute the average gradient magnitude of an image tensor."""
    # Compute Sobel gradients in x and y directions
    grad_x = torch.abs(F.conv2d(image_tensor.unsqueeze(0), torch.tensor([[[[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]]]), padding=1))
    grad_y = torch.abs(F.conv2d(image_tensor.unsqueeze(0), torch.tensor([[[[-1, -2, -1], [0, 0, 0], [1, 2, 1]]]]), padding=1))
    # Average magnitude over the spatial dimensions
    return (grad_x + grad_y).mean()

def adaptive_view_selection_inpainting(nerf_model, rays, masks, prior_colors, optimizer, epochs, tau=0.5):
    """
    Optimization loop for NeRF inpainting with adaptive view selection.
    rays: Tensor of shape [num_rays, 3] (origin) and [num_rays, 3] (direction)
    masks: Tensor of shape [num_rays] (0 or 1, or probability)
    prior_colors: Tensor of shape [num_rays, 3] (C_l(r) from 2D inpainter)
    optimizer: PyTorch optimizer for nerf_model parameters
    tau: Threshold for gradient comparison
    """
    for epoch in range(epochs):
        optimizer.zero_grad()
        total_loss = 0.0
        
        # Render current NeRF state
        coarse_colors, fine_colors = nerf_model(rays) # Returns [num_rays, 3]
        
        # Divide rays into sub-regions (e.g., by pixel coordinates or spatial grid)
        # For simplicity, assume rays are grouped into N sub-regions with precomputed indices
        num_subregions = 4 # Example
        subregion_indices = torch.chunk(torch.arange(len(rays)), num_subregions)
        
        lambda_total = 0.0
        loss_nonocc = 0.0
        loss_occ = 0.0
        
        for idx in subregion_indices:
            sub_rays = rays[idx]
            sub_masks = masks[idx]
            sub_prior = prior_colors[idx]
            sub_coarse = coarse_colors[idx]
            sub_fine = fine_colors[idx]
            
            # Render ground truth for this batch (assuming available for training views)
            gt_colors = get_ground_truth_colors(sub_rays) # Helper to fetch C(r)
            
            # Compute average gradients for this sub-region
            # Note: In practice, gradients are computed on the rendered image plane
            grad_neRF = compute_average_gradient(sub_coarse)
            grad_prior = compute_average_gradient(sub_prior)
            
            # Adaptive weight calculation
            lambda_val = 1.0 if grad_neRF > tau * grad_prior else 0.0
            
            # Loss for non-occluded areas
            nonocc_mask = 1.0 - sub_masks
            loss_nonocc += nonocc_mask.mean() * (F.mse_loss(sub_coarse, gt_colors) + F.mse_loss(sub_fine, gt_colors))
            
            # Loss for occluded areas
            occ_mask = sub_masks
            loss_occ += occ_mask.mean() * (F.mse_loss(sub_coarse, sub_prior) + F.mse_loss(sub_fine, sub_prior))
            
            lambda_total += lambda_val
            
        # Combine losses with adaptive weight
        # lambda_total is averaged over subregions in practice
        lambda_avg = lambda_total / num_subregions
        total_loss = lambda_avg * loss_nonocc + (1.0 - lambda_avg) * loss_occ
        
        total_loss.backward()
        optimizer.step()
        
    return nerf_model
```

## Subtopics

### Weder et al. Inpainting
A variant that updates the set of images used for optimization iteratively based on confidence scores to maintain consistency during inpainting [S2]. It selectively excludes views using an uncertainty mechanism and a pixelwise loss to overcome blurring and ensure view consistency [S2].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Effectively reduces disturbing artifacts from 2D inpainters by leveraging multi-view correlation [S1]. Improves fidelity in de-occluded results by adapting to local texture richness [S1].
*   **Limitations:** Requires a pretrained 2D inpainter (e.g., LaMa) [S1]. The method relies on an object segmentation network to infer masks for other views under depth constraints [S1].
*   **When to use:** When removing objects from NeRFs where 2D inpainting alone causes 3D inconsistencies, and the scene has sufficient multi-view coverage [S1].
*   **When not to use:** When multi-view coverage is sparse, as the gradient-based view selection may fail to find reliable supplementary information from other views [S1].

## Background
The method was proposed in the context of 3D scene de-occlusion and obstacle removal [S1]. It builds on the observation that standard 2D inpainting fails to maintain 3D consistency [S1]. The approach was evaluated on datasets including NeRF LLFF and SPIn-NeRF [S1].

## Sources
[S1] 3D Scene De-occlusion in Neural Radiance Fields: A Framework for Obstacle Removal and Realistic Inpainting, https://doi.org/10.1145/3664647.3681429, fetched 2026-11-01
[S2] Semantically-aware Neural Radiance Fields for Visual Scene Understanding: A Comprehensive Review, https://link.springer.com/article/10.1007/s11263-025-02663-5, fetched 2026-10-27
