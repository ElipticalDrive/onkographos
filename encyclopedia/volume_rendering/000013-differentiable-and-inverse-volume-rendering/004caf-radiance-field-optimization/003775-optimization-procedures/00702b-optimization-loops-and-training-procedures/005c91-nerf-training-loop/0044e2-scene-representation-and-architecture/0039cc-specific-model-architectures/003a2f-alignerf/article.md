# AligNeRF

Also called: AligNeRF: High-Fidelity Neural Radiance Fields via Alignment-Aware Training

## Overview
AligNeRF is an alignment-aware training strategy for Neural Radiance Fields that addresses misalignment caused by moving objects or camera calibration errors, while improving high-frequency detail recovery in high-resolution settings [S1, S2]. It distinguishes itself from standard NeRF implementations by combining a convolution-augmented architecture with a staged training procedure that switches from random ray sampling to patch-based sampling, allowing the model to leverage 2D local neighborhood information [S1, S2].

## How it works
AligNeRF builds on [Specific Model Architectures](8585-specific-model-architectures.md) but modifies the architecture and training loop to support patch-based processing and alignment correction.

**Inputs and Outputs:**
*   **Inputs:** 3D position $\mathbf{x}$, viewing direction $\mathbf{d}$, and ground truth image patches.
*   **Outputs:** Rendered RGB color for each pixel in a patch.

**Data Structures and Architecture:**
The method uses a two-stage architecture:
1.  **MLP Backbone:** A standard NeRF-like MLP $F_\Theta$ that maps $(\mathbf{x}, \mathbf{d})$ to a high-dimensional feature vector $\mathbf{f} \in \mathbb{R}^N$ and density $\sigma$. The output channels of the last layer are changed from 3 (RGB) to a larger $N$ [S1].
2.  **Convolutional Network:** A 3-layer CNN with ReLU activations and $3 \times 3$ kernels applied to the rendered feature maps [S1].
3.  **Output Layer:** A feed-forward perceptron layer converts the CNN output from feature space to RGB space [S1].

**Rendering Integration:**
Standard volumetric rendering is performed in the feature space $\mathbf{f}$ rather than RGB space to gather richer representation along the ray [S1]. The rendered feature map is then processed by the CNN.

**Numbered Steps:**
1.  **Pre-training Stage:** Train the MLP backbone using standard random ray sampling and RGB-space rendering to initialize the model [S1].
2.  **Architecture Modification:** Switch to patch-based sampling. Gather a local image region (patch) during each iteration [S1].
3.  **Feature Rendering:** Render the patch by sampling rays and computing the volumetric integral in the $N$-dimensional feature space [S1].
4.  **Convolutional Processing:** Apply the 3-layer CNN to the rendered feature map. Use "reflectance" padding for convolution inputs and remove padding values in outputs to prevent checkerboard artifacts [S1].
5.  **RGB Conversion:** Use the feed-forward perceptron to convert the CNN output to RGB [S1].
6.  **Alignment-Aware Fine-tuning:**
    *   Sample a larger ground truth patch $G$ (e.g., $48 \times 48$) [S1].
    *   Render a smaller patch $R$ (e.g., $32 \times 32$) [S1].
    *   Search over every possible subpatch $G_i$ of $G$ to find the best match with $R$ [S1].
    *   Compute the loss using a combination of pixel difference and coordinate regularization [S1].

**Formulas:**
The rendering integral in feature space is:
$$
\mathbf{F}(\mathbf{r}) = \sum_{i=1}^N T_i \alpha_i \mathbf{f}_i
$$
where $\mathbf{f}_i$ is the feature vector at sample $i$, and $T_i, \alpha_i$ are defined as in [Specific Model Architectures](8585-specific-model-architectures.md) [S1].

The final loss function for the alignment-aware stage is:
$$
L_{PM}(G, R) = \min_{i=1,...,N} (D(G_i, R) + \lambda \cdot D_{coord}(G_i, R))
$$
where:
*   $G$ is the ground truth patch.
*   $R$ is the rendered patch.
*   $G_i$ is a subpatch of $G$.
*   $D(G_i, R) = \|G_i - R\|_2$ is the Euclidean distance between the subpatch and the rendered patch.
*   $D_{coord}(G_i, R) = \sqrt{\Delta x^2 + \Delta y^2}$ is the coordinate distance, where $\Delta x, \Delta y$ are the horizontal/vertical offsets between $G_i$ and $R$ [S1].
*   $\lambda$ is a regularization parameter, empirically set to 0.01 [S1].

**Parameters:**
*   Patch size for rendering: $32 \times 32$ pixels [S1].
*   Patch size for ground truth search: $48 \times 48$ pixels [S1].
*   Regularization weight $\lambda$: 0.01 [S1].
*   CNN kernel size: $3 \times 3$ [S1].
*   Number of CNN layers: 3 [S1].

**Edge Cases and Pitfalls:**
*   **Checkerboard Artifacts:** Avoided by using reflectance padding and removing padding values in CNN outputs [S1].
*   **Multiview Inconsistency:** The shallow CNN does not perform upsampling, preventing inconsistencies [S1].
*   **Blurry Renderings:** The coordinate regularization term prevents the model from matching blurry rendered patches to multiple valid ground truth subpatches [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def alignerf_training(mlp, cnn, perceptron, gt_images, config):
    """
    AligNeRF training loop.
    mlp: MLP network outputting (feature_vector, density)
    cnn: 3-layer CNN with 3x3 kernels and ReLU
    perceptron: Feed-forward layer for feature-to-RGB conversion
    gt_images: List of ground truth images
    config: Dictionary containing patch sizes and lambda
    """
    # Stage 1: Pre-training with random ray sampling
    for epoch in range(pretrain_epochs):
        for batch in get_random_ray_batches(gt_images):
            # Standard NeRF rendering in RGB space
            rgb_rendered = render_nerf(batch.rays, mlp)
            loss = mse_loss(rgb_rendered, batch.gt_pixels)
            update(mlp, loss)

    # Stage 2: Alignment-aware fine-tuning
    for epoch in range(finetune_epochs):
        for batch in get_patch_batches(gt_images, patch_size_gt=config['patch_gt']):
            # Render smaller patch in feature space
            feature_rendered = render_feature_space(batch.rays, mlp)
            
            # Apply CNN with reflectance padding
            # Reflectance padding: pad with edge values
            padded_features = reflectance_pad(feature_rendered, kernel_size=3)
            cnn_output = cnn(padded_features)
            
            # Remove padding values
            cnn_output = remove_padding(cnn_output, kernel_size=3)
            
            # Convert to RGB
            rgb_rendered_patch = perceptron(cnn_output)
            
            # Alignment-aware loss
            # Search for best matching subpatch in larger GT patch
            best_loss = infinity
            for subpatch in get_all_subpatches(batch.gt_patch, patch_size_render=config['patch_render']):
                pixel_diff = l2_loss(subpatch, rgb_rendered_patch)
                coord_diff = sqrt(dx**2 + dy**2) # Offset between subpatch and rendered patch
                total_loss = pixel_diff + config['lambda'] * coord_diff
                if total_loss < best_loss:
                    best_loss = total_loss
            
            update(mlp, cnn, perceptron, best_loss)
```

## Operating characteristics
*   **Time Complexity:** The alignment-aware stage involves searching over all possible subpatches, which increases computational cost per iteration compared to standard NeRF [S1]. However, the CNN is shallow, so it does not significantly increase training time overall [S2].
*   **Memory Complexity:** Requires storing larger ground truth patches for the alignment search [S1].
*   **Performance:** On outdoor datasets, AligNeRF achieves PSNR better than the best mip-NeRF result and more than 3 points higher than standard NeRF [S2].
*   **Strengths:** Improves high-frequency detail recovery; handles moving objects and calibration errors; easy to plug into existing NeRF-like models [S1, S2].
*   **Limitations:** Requires staged training; patch-based sampling may complicate integration with frustum-based approaches if not adapted [S1].

## Background
AligNeRF was introduced by Yifan Jiang, Peter Hedman, Ben Mildenhall, Dejia Xu, Jonathan T. Barron, Zhangyang Wang, and Tianfan Xue from the University of Texas at Austin, Google Research, and The Chinese University of Hong Kong [S1]. It was published in CVPR 2023 [S1]. The method addresses limitations of NeRF in high-resolution settings and with moving objects [S2].

## Sources
[S1] AligNeRF: High-Fidelity Neural Radiance Fields via Alignment-Aware Training, https://doi.org/10.1109/cvpr52729.2023.00013, fetched 2026-10-26
[S2] Methods and Strategies for Improving the Novel View Synthesis Quality of Neural Radiation Field, https://doi.org/10.1109/access.2024.3382997, fetched 2026-10-30
