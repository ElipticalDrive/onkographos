# Perceptual Distillation Module

Also called: Perceptual Loss for Deblurred Radiance Fields

## Overview
The Perceptual Distillation Module (PDM) is a regularization technique for deblurring Neural Radiance Fields (NeRFs) trained on sparse views [S1]. It addresses the 3D geometric inconsistency inherent in independently deblurred multi-view images by using pre-deblurred images as a perceptual prior [S1]. PDM transfers texture information from pre-deblurred images to the implicit 3D radiance field via feature matching [S1]. It sets itself apart from sibling priors like Surface Smoothness Regularization by focusing on perceptual texture fidelity rather than geometric smoothness [S1].

## How it works
The module augments the total training loss with a perceptual distillation loss $\mathcal{L}_{pd}$ derived from comparing features of rendered patches against features of pre-deblurred image patches [S1].

**Inputs and Outputs:**
*   **Input:** Blurry training images $\mathbf{I}$, camera poses, and the current state of the NeRF MLPs [S1].
*   **Output:** Gradient updates to the NeRF parameters minimizing $\mathcal{L}_{pd}$ [S1].

**Data Structures:**
*   **Pre-trained Deblurring Network ($\Theta_D$):** A neural network (specifically MPRNet) that maps blurry images to deblurred images [S1].
*   **Feature Extractor ($E$):** A shared pre-trained network (specifically VGG19) that extracts feature maps from images [S1].
*   **Patch Ray Set ($\mathbf{r}_{pd}^{ptc}$):** A set of rays sampled from the training views corresponding to a specific image patch [S1].
*   **Rendered Patch ($\hat{\mathbf{C}}_{ptc}$):** The color values obtained by volume rendering the rays $\mathbf{r}_{pd}^{ptc}$ using the NeRF MLPs without applying a blur kernel [S1].
*   **Deblurred Patch ($\bar{\mathbf{C}}_{ptc}$):** The pixel values from the pre-deblurred image $\bar{\mathbf{I}}$ corresponding to the same spatial location as the rendered patch [S1].

**Numbered Steps:**
1.  **Generate Pre-deblurred Images:** For each blurry training image $\mathbf{I}$, generate a corresponding deblurred image $\bar{\mathbf{I}}$ using the pre-trained deblurring network $\Theta_D$:
    $$ \bar{\mathbf{I}} = \Theta_D(\mathbf{I}) \quad [S1] $$
2.  **Sample Patch Rays:** On the training views, sample a set of rays $\mathbf{r}_{pd}^{ptc}$ that correspond to a square patch of size $S_{ptc} \times S_{ptc}$ [S1].
3.  **Render Patch Radiance:** Render the color patch $\hat{\mathbf{C}}_{ptc}$ from the sampled rays $\mathbf{r}_{pd}^{ptc}$ using the NeRF MLPs. Crucially, this rendering is performed *without* the blur kernel to produce a "clean" radiance estimate [S1].
4.  **Extract Features:** Extract features from both the rendered color patch $\hat{\mathbf{C}}_{ptc}$ and the deblurred image patch $\bar{\mathbf{C}}_{ptc}$ using the shared feature extractor $E$:
    $$ \hat{\boldsymbol{\phi}}_{ptc} = E(\hat{\mathbf{C}}_{ptc}) $$
    $$ \bar{\boldsymbol{\phi}}_{ptc} = E(\bar{\mathbf{C}}_{ptc}) \quad [S1] $$
    where $\hat{\boldsymbol{\phi}}_{ptc}$ and $\bar{\boldsymbol{\phi}}_{ptc}$ are the extracted feature maps [S1].
5.  **Compute Perceptual Loss:** Calculate the perceptual loss $\mathcal{L}_{pd}$ as the squared L2 norm between the extracted features:
    $$ \mathcal{L}_{pd} = ||\hat{\boldsymbol{\phi}}_{ptc} - \bar{\boldsymbol{\phi}}_{ptc}||_2^2 \quad [S1] $$
    The final training loss combines this with reconstruction and surface smoothness terms:
    $$ \mathcal{L}_{final} = \mathcal{L}_{recon} + \lambda_{ss} \mathcal{L}_{ss} + \lambda_{pd} \mathcal{L}_{pd} \quad [S1] $$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def perceptual_distillation_loss(
    blurry_image: Tensor,
    nerf_mlp: NeuralNetwork,
    deblurring_net: NeuralNetwork,
    feature_extractor: NeuralNetwork,
    camera_poses: List[Tensor],
    patch_size: int = 8,
    num_patches: int = 64
) -> Tensor:
    """
    Computes the Perceptual Distillation Loss for a batch of blurry images.
    """
    # Step 1: Generate pre-deblurred images
    deblurred_image = deblurring_net(blurry_image)
    
    h, w = blurry_image.shape[0], blurry_image.shape[1]
    total_loss = 0.0
    
    # Step 2: Sample patch coordinates on the image grid
    for _ in range(num_patches):
        # Randomly select top-left corner within valid bounds
        y0 = random.randint(0, h - patch_size)
        x0 = random.randint(0, w - patch_size)
        
        # Step 3: Construct rays from camera_poses and patch coordinates
        # and render the patch radiance without blur kernel
        rendered_patch = volume_render_patch(
            nerf_mlp=nerf_mlp,
            camera_poses=camera_poses,
            y0=y0, x0=x0,
            patch_size=patch_size
        )
        
        # Extract corresponding deblurred patch from the pre-computed image
        deblurred_patch = deblurred_image[y0:y0+patch_size, x0:x0+patch_size]
        
        # Step 4: Extract features using shared pre-trained extractor
        phi_hat = feature_extractor(rendered_patch)
        phi_bar = feature_extractor(deblurred_patch)
        
        # Step 5: Compute perceptual loss (squared L2 norm)
        total_loss += sum((phi_hat - phi_bar) ** 2)
        
    return total_loss / num_patches

def volume_render_patch(nerf_mlp, camera_poses, y0, x0, patch_size):
    """Renders a color patch by constructing rays and performing alpha compositing."""
    # Construct rays for the patch grid from the training camera poses
    rays = construct_rays(camera_poses, y0, x0, patch_size)
    colors = []
    for ray in rays:
        # Standard volumetric rendering: sample points, query MLP, alpha composite
        points = sample_along_ray(ray, num_samples=64)
        densities, colors_ray = nerf_mlp(points)
        alpha = 1.0 - torch.exp(-densities)
        weights = alpha * torch.cumprod(1.0 - alpha + 1e-10, dim=0)[:-1]
        color = torch.sum(weights * colors_ray, dim=0)
        colors.append(color)
    return torch.stack(colors).reshape(patch_size, patch_size, 3)
```

**Parameters:**
*   **Patch Spatial Dimension ($S_{ptc}$):** 8, yielding $8 \times 8$ patches [S1].
*   **Number of Patches per Iteration:** 64 [S1].
*   **Perceptual Loss Weight ($\lambda_{pd}$):** 0.01 [S1].
*   **Deblurring Network ($\Theta_D$):** MPRNet [S1].
*   **Feature Extractor ($E$):** VGG19 [S1].

**Edge Cases and Pitfalls:**
*   **Geometric Inconsistency:** The method relies on the assumption that the pre-deblurred image $\bar{\mathbf{I}}$ contains correct texture information despite potential 3D geometric inconsistencies across views [S1].
*   **Blur Kernel Removal:** The rendered patch $\hat{\mathbf{C}}_{ptc}$ must be generated *without* the blur kernel to perceptually transfer pre-deblurred texture information to the implicit clean radiance fields [S1].

## Operating characteristics
*   **Time Complexity:** Adds overhead proportional to the number of patches sampled per iteration [G]. Requires one forward pass through the deblurring network per image (cacheable) and one forward pass through the shared feature extractor per patch, applied sequentially to the rendered and deblurred patches [S1].
*   **Memory Complexity:** Requires storing the pre-deblurred images $\bar{\mathbf{I}}$ and intermediate feature maps for the patches [G].
*   **Performance:** Improves PSNR, SSIM, and LPIPS metrics on sparse view deblurring tasks compared to methods without this prior [S1].
*   **Strengths:** Effectively transfers texture details from 2D priors to 3D fields, mitigating blur artifacts [S1].
*   **Limitations:** Performance depends on the quality of the pre-trained deblurring network; failures in deblurring introduce noise into the 3D field [G].

## Background
The Perceptual Distillation Module was introduced in the context of "Sparse-DeRF: Deblurred Neural Radiance Fields From Sparse View" [S1]. It addresses the problem of recovering sharp, geometrically consistent radiance fields from sparse views of blurry images [S1]. Previous methods like DP-NeRF and RegNeRF with DP-kernel suffered from geometric inconsistencies when using pre-deblurred images as direct supervision [S1]. This module represents the first attempt to utilize pre-deblurred images as a perceptual prior in deblurring radiance fields [S1].

## Sources
[S1] Sparse-DeRF: Deblurred Neural Radiance Fields From Sparse View, https://doi.org/10.1109/tpami.2025.3563398, fetched 2026-10-27
