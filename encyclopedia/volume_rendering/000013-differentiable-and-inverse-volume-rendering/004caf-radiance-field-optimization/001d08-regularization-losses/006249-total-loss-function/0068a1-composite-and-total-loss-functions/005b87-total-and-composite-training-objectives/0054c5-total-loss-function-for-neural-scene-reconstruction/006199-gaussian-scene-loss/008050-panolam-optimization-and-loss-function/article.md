# PanoLAM Optimization and Loss Function

Also called: PanoLAM Loss

## Overview
The PanoLAM Optimization and Loss Function defines the training objective for the PanoLAM framework, which reconstructs full-head 3D Gaussian avatars from a single unposed image. It solves the problem of supervising a multi-branch architecture (sparse/dense Gaussian Splatting and an auxiliary spherical triplane) by combining RGB reconstruction, silhouette accuracy, and feature consistency losses. It is distinguished from standard Gaussian Splatting optimization by the inclusion of a spherical triplane feature supervision term ($L_{st}$) and specific regularization parameters for area and occlusion, tailored for large-scale head synthesis.

## How it works
**Inputs and Outputs:**
- **Inputs:** A set of $N_v$ images of the same subject. One is randomly selected as the reference image for Gaussian full-head reconstruction; the remaining $N_v - 1$ serve as novel view images for prediction.
- **Outputs:** Optimized Gaussian attributes (position, scale, rotation, opacity, SH coefficients) and spherical triplane features.

**Data Structures:**
- **Gaussian Attributes:** Translated from extracted features via three MLP layers.
- **Spherical Triplane Features:** Extracted features with dimensions $H_T \times W_T = 64 \times 64$.
- **Silhouette:** Binary mask rendered from the Gaussian splatting branch.

**Parameters:**
- $N_v = 6$: Number of views selected per subject during training [S1].
- $\lambda_1 = 1.0, \lambda_2 = 1.0$: Weights for L1 and LPIPS loss in $L_{rgb}$ [S1].
- $\lambda_3 = 1.0, \lambda_4 = 0.1, \lambda_5 = 1.0, \lambda_6 = 0.0001$: Weights for total loss components [S1].
- $\epsilon_{OC} = 0.15, \epsilon_{OD} = 0.056$: Optimization/regularization parameters [S1].
- $\lambda_{area} = 2.0 \times 10^{-6}$: Area regularization weight [S1].
- $H_T = W_T = 64$: Height and Width dimensions for the internal feature representation [S1].
- $M_D = 10K, K_m = 32$: Additional hyperparameters mentioned in implementation details [S1].

**Formulas:**
The RGB loss for each branch is defined as:
$$ L_{rgb} = \lambda_1 L_1 + \lambda_2 L_{lpips} $$
where $L_1$ is the L1 loss and $L_{lpips}$ is the perceptual loss [S1].

The total loss function is a weighted sum:
$$ L = \lambda_3 L^G_{rgb} + \lambda_4 L^{ST}_{rgb} + \lambda_5 L_{mask} + \lambda_6 L_{st} $$
where:
- $L^G_{rgb}$: RGB image loss for the sparse and dense Gaussian Splatting branch [S1].
- $L^{ST}_{rgb}$: RGB loss for the auxiliary spherical triplane branch [S1].
- $L_{mask}$: L1 loss supervising the rendered silhouette from the Gaussian branch [S1].
- $L_{st}$: L1 loss supervising the extracted features from the spherical triplane branch against those in a pretrained SphereHead [S1].

**Numbered Steps:**
1. **View Selection:** Randomly select $N_v$ images of the same subject. Randomly choose one as the reference image for Gaussian full-head reconstruction; use the others as novel view images for prediction [S1].
2. **Feature Extraction:** Extract features using a frozen DINOv2 backbone and a Transformer (8 layers, 16 attention heads, $C_t=512$ feature dimensions) [S1].
3. **Gaussian Attribute Generation:** Translate extracted features into Gaussian attributes through three multilayer perceptron (MLP) layers [S1].
4. **Rendering:**
   - Render RGB images and silhouettes from the sparse and dense Gaussian Splatting branch [S1].
   - Render RGB images from the auxiliary spherical triplane branch [S1].
5. **Loss Computation:**
   - Compute $L^G_{rgb}$ and $L^{ST}_{rgb}$ using the $L_{rgb}$ formula (Eq. 7) [S1].
   - Compute $L_{mask}$ using L1 loss on the rendered silhouette [S1].
   - Compute $L_{st}$ using L1 loss between extracted features and pretrained SphereHead features [S1].
6. **Total Loss Aggregation:** Compute $L$ using the weighted sum formula (Eq. 8) [S1].
7. **Optimization:** Update parameters using the Adam optimizer with a cosine warm-up scheduler over 100 epochs [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_panolam_loss(reference_image, novel_view_images, gaussian_branch, triplane_branch, spherehead_features):
    """
    Computes the total loss for PanoLAM optimization.
    
    Args:
        reference_image: Tensor, the reference view image.
        novel_view_images: List[Tensor], list of novel view images.
        gaussian_branch: Module, sparse/dense Gaussian Splatting renderer.
        triplane_branch: Module, auxiliary spherical triplane renderer.
        spherehead_features: Tensor, features from pretrained SphereHead.
        
    Returns:
        total_loss: Scalar, the computed total loss.
    """
    # Hyperparameters
    Nv = 6
    lambda1 = 1.0
    lambda2 = 1.0
    lambda3 = 1.0
    lambda4 = 0.1
    lambda5 = 1.0
    lambda6 = 0.0001
    
    # Step 1: View Selection (handled by data loader, but logic is)
    # reference_image is one of Nv views
    # novel_view_images are the remaining Nv-1 views
    
    # Step 2 & 3: Feature Extraction and Gaussian Attribute Generation
    # (Handled internally by the model's forward pass)
    # gaussian_attributes = gaussian_branch.extract_features_and_generate_gaussians(reference_image)
    
    # Step 4: Rendering
    # Render from Gaussian Branch
    gaussian_rgb_ref, gaussian_silhouette_ref = gaussian_branch.render(reference_image)
    gaussian_rgb_novels = []
    for novel_img in novel_view_images:
        rgb, _ = gaussian_branch.render(novel_img)
        gaussian_rgb_novels.append(rgb)
        
    # Render from Triplane Branch
    triplane_rgb_ref, _ = triplane_branch.render(reference_image)
    triplane_rgb_novels = []
    for novel_img in novel_view_images:
        rgb, _ = triplane_branch.render(novel_img)
        triplane_rgb_novels.append(rgb)
        
    # Step 5: Loss Computation
    
    # Helper for L_rgb
    def compute_l_rgb(rendered_rgb, ground_truth_rgb):
        l1_loss = torch.nn.functional.l1_loss(rendered_rgb, ground_truth_rgb)
        lpips_loss = compute_lpips(rendered_rgb, ground_truth_rgb) # Assuming lpips function is available
        return lambda1 * l1_loss + lambda2 * lpips_loss
        
    # Compute L^G_rgb (Average over reference and novel views)
    l_g_rgb = compute_l_rgb(gaussian_rgb_ref, reference_image)
    for novel_rgb in gaussian_rgb_novels:
        l_g_rgb += compute_l_rgb(novel_rgb, novel_img) # novel_img corresponds to novel_rgb
    l_g_rgb /= (1 + len(novel_view_images))
    
    # Compute L^ST_rgb (Average over reference and novel views)
    l_st_rgb = compute_l_rgb(triplane_rgb_ref, reference_image)
    for novel_rgb in triplane_rgb_novels:
        l_st_rgb += compute_l_rgb(novel_rgb, novel_img)
    l_st_rgb /= (1 + len(novel_view_images))
    
    # Compute L_mask (L1 loss on silhouette)
    # Assuming ground truth silhouette is derived from reference_image or provided
    # Note: Source says "supervise it using L1 loss", implying comparison with ground truth mask
    # If ground truth mask is not explicitly provided in the snippet, it is assumed to be derived from reference_image
    ground_truth_mask = get_ground_truth_mask(reference_image) # [G] Assumption: GT mask is available or derivable
    l_mask = lambda5 * torch.nn.functional.l1_loss(gaussian_silhouette_ref, ground_truth_mask)
    
    # Compute L_st (L1 loss on features)
    # Extract features from triplane branch for supervision
    extracted_features = triplane_branch.get_features() # [G] Assumption: Method to get features exists
    l_st = lambda6 * torch.nn.functional.l1_loss(extracted_features, spherehead_features)
    
    # Step 6: Total Loss Aggregation
    total_loss = lambda3 * l_g_rgb + lambda4 * l_st_rgb + l_mask + l_st
    
    return total_loss
```

**Edge Cases and Pitfalls:**
- **Precision:** The use of perceptual loss ($L_{lpips}$) requires a pretrained network (e.g., VGG or DINOv2) and may introduce computational overhead [S1].
- **Boundaries:** The area regularization weight $\lambda_{area} = 2.0 \times 10^{-6}$ suggests sensitivity to Gaussian area, which may need careful tuning to prevent over-smoothing or artifacts [S1].
- **Degenerate Input:** The method relies on a single unposed image; if the input image is of poor quality or lacks sufficient detail, the reconstruction may fail. The dataset includes manual filtering to remove failure cases [S1].

## Operating characteristics
- **Time Complexity:** Training involves 100 epochs with Adam optimizer and cosine warm-up scheduler [S1]. The use of multiple branches (Gaussian and Triplane) and perceptual loss increases computational cost compared to standard L1-only supervision.
- **Memory Complexity:** Requires storing Gaussian attributes, triplane features, and features from the frozen DINOv2 backbone and Transformer [S1].
- **Measured Performance:** Evaluated on PanoLAM-360◦ dataset with 100 test subjects [S1].
- **Strengths:** Combines geometric (Gaussian) and feature-based (Triplane) supervision for robust full-head synthesis.
- **Limitations:** Relies on a large-scale dataset (48,135 subjects for PanoLAM-Front, 117,186 for PanoLAM-360◦) and manual filtering [S1].
- **When to Use:** For full-head avatar reconstruction from single unposed images where high fidelity and novel view synthesis are required.
- **When Not to Use:** For scenes without head-like structures or when computational resources are limited due to the multi-branch architecture.

## Background
PanoLAM was introduced in the paper "PanoLAM: Large Avatar Model for Gaussian Full-Head Synthesis from One-shot Unposed Image" [S1]. The framework is implemented in PyTorch and uses a frozen DINOv2 image feature extraction backbone [S1]. The Transformer comprises 8 layers of basic blocks, featuring 16 attention heads and $C_t = 512$ feature dimensions [S1]. The extracted features are translated into Gaussian attributes through three multilayer perceptron (MLP) layers [S1]. The network is trained over 100 epochs using the Adam optimizer and a cosine warm-up scheduler [S1]. The method was evaluated on a large-scale dataset generated for training, with 48,135 subjects for PanoLAM-Front and 117,186 subjects for PanoLAM-360◦ after manual filtering [S1].

## Sources
[S1] PanoLAM: Large Avatar Model for Gaussian Full-Head Synthesis from One-shot Unposed Image, https://doi.org/10.48550/arXiv.2509.07552, fetched 2026-11-04
