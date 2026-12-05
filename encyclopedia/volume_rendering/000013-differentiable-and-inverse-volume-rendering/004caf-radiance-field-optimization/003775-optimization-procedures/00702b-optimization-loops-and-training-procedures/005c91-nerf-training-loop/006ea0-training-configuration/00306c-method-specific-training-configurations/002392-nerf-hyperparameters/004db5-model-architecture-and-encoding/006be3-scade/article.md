# SCADE
Also called: Space Carving with Ambiguity-Aware Depth Estimates

## Overview
SCADE is a NeRF reconstruction approach that regularizes optimization with multimodal depth estimates from an ambiguity-aware prior, resolving ambiguities via a space carving loss that fuses estimates across views to achieve globally consistent 3D reconstruction [S1]. Unlike Dense Depth Prior (DDP) which uses a unimodal Gaussian prior and 2D supervision on moments, SCADE uses a multimodal prior and 3D supervision on the full distribution [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of $N$ images with SfM camera poses and a pre-trained ambiguity-aware depth prior [S1].
*   **Output:** An optimized NeRF model predicting volume density $\sigma$ and RGB color $\mathbf{c}$ [S1].

**Data Structures:**
*   **Ambiguity-Aware Prior:** A neural network initialized with pretrained LeReS weights [S1]. Trained on Taskonomy using cIMLE to capture multimodal depth distributions (e.g., depth through glass, on glass, or mixture) from inconsistently labeled single ground-truth images [S1].
*   **Depth Estimates:** A set of $M$ depth values per pixel, with $M=20$ in experiments [S1].
*   **NeRF Model:** Follows the canonical architecture defined in [Model Architecture and Encoding](13550-model-architecture-and-encoding.md), consisting of a view-independent density branch and a view-dependent color branch [S1].

**Numbered Steps:**
1.  **Prior Initialization:** Train the ambiguity-aware prior on the Taskonomy dataset using cIMLE to model multiple possible depth outputs per image despite single ground-truth labels [S1].
2.  **Depth Estimation:** For each training image, pass it through the ambiguity-aware prior to obtain $M$ depth estimates per pixel [S1].
3.  **Ray Sampling:** For each pixel in each training image, generate a ray from the camera pose and sample $K$ points along the ray using stratified sampling [G].
4.  **Space Carving Loss Calculation:** Compute a loss that supervises the full distribution of ray termination distances rather than moments [S1]. For each sample $d_i$ along the ray with predicted density $p(d_i)$, the loss penalizes density at all preceding points $d_j$ (where $d_j < d_i$) to push the termination distribution farther in depth, effectively clearing "dust" [S1].
5.  **NeRF Optimization:** Update NeRF parameters by minimizing the sum of the space carving loss and the standard photometric rendering loss [S1].

**Formulas:**
*   **Ambiguity-Aware Prior:** Models the multimodal depth distribution $P(D|I)$, outputting $M$ samples $\{d_1, \dots, d_M\}$ per pixel [S1].
*   **Space Carving Loss:** The exact closed-form expression is not given in the sources. The mechanism is defined as penalizing the predicted density $p(d_j)$ at all ray samples $d_j$ preceding a target depth estimate $d_i^{(m)}$, enforcing $p(d_j) \to 0$ for $d_j < d_i^{(m)}$ to move the ray termination distribution farther in depth [S1].
*   **Photometric Loss:** Standard mean squared error between the rendered image and the ground truth image [S1].

**Parameters:**
*   $M$: Number of depth estimates used in experiments, set to 20 [S1].
*   **Initialization:** Weights initialized with the pretrained LeReS model [S1].

**Edge Cases and Pitfalls:**
*   **Non-opaque Surfaces:** Reflective or transparent surfaces (e.g., glass, mirrors) are challenging because depth estimates can be ambiguous (shooting through vs. on the surface) [S1]. The ambiguity-aware prior handles this by modeling multiple modes [S1].
*   **Sparsity:** Performance degrades with very few views, but SCADE outperforms DDP even in sparse settings (e.g., 18 views with 1.87 avg visible views) [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def train_scafe(training_images, camera_poses, prior_model, nerf_model, optimizer, 
                num_epochs, M=20, near=0.0, far=10.0, num_samples=256):
    """
    Trains a NeRF using SCADE's space carving loss and ambiguity-aware prior.
    """
    for epoch in range(num_epochs):
        for image, pose in zip(training_images, camera_poses):
            # 1. Get multimodal depth estimates from prior
            depth_estimates = prior_model(image)  # Shape: (H, W, M)
            
            # 2. Generate rays and sample points along them
            H, W = image.shape[:2]
            ray_origins = pose.origin.expand(H, W, 1)
            ray_directions = pose.direction.expand(H, W, 1)
            # Stratified sampling along the ray [G]
            t_vals = torch.linspace(near, far, num_samples) + torch.rand(num_samples) / num_samples
            ray_samples = ray_origins + ray_directions * t_vals.unsqueeze(-1)  # Shape: (H, W, num_samples, 3)
            
            # 3. Query NeRF for density and color
            densities = nerf_model.density_branch(ray_samples)  # Shape: (H, W, num_samples, 1)
            colors = nerf_model.color_branch(ray_samples, ray_directions)  # Shape: (H, W, num_samples, 3)
            
            # 4. Compute Space Carving Loss
            # Penalizes density at points preceding each depth estimate mode [S1]
            loss_sc = 0.0
            for m in range(M):
                d_mode = depth_estimates[:, :, m]  # Shape: (H, W)
                # Mask for samples closer to camera than the estimated mode
                mask = t_vals.unsqueeze(0).unsqueeze(0) < d_mode.unsqueeze(-1)  # (H, W, num_samples)
                loss_sc += torch.mean(mask * densities)
            
            # 5. Compute Photometric Loss via volume rendering [G]
            alphas = 1.0 - torch.exp(-densities)
            transmittance = torch.cumprod(1.0 - alphas + 1e-10, dim=-2)
            weights = alphas * transmittance
            rendered_image = torch.sum(weights * colors, dim=-2)
            loss_photo = torch.mean((rendered_image - image) ** 2)
            
            # 6. Optimize
            total_loss = loss_photo + loss_sc
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()
```

## Operating characteristics
*   **Performance:** On ScanNet, SCADE achieves PSNR 21.54, SSIM 0.732, LPIPS 0.292, outperforming Vanilla NeRF (19.03, 0.670, 0.398), DDP (19.29, 0.695, 0.368), and others [S1]. On in-the-wild iPhoneX data, SCADE achieves PSNR 22.82, SSIM 0.743, LPIPS 0.347, outperforming Vanilla NeRF (20.46, 0.713, 0.398) and DDP (21.28, 0.727, 0.366) [S1].
*   **Sparsity:** In sparse settings (18 views, 1.87 avg visible), SCADE achieves PSNR 21.66 vs DDP's 19.35. With 24 views (2.2 avg visible), SCADE achieves 24.84 vs DDP's 23.56 [S1].
*   **Strengths:** Handles non-opaque surfaces (glass, mirrors) better than unimodal priors due to multimodal depth estimation [S1]. Provides 3D supervision, clearing "dust" in space [S1]. Robust to domain gaps between prior training data (Taskonomy) and test data (ScanNet, in-the-wild) [S1].
*   **Limitations:** Requires a pre-trained ambiguity-aware prior [S1]. Performance depends on the quality of the prior [S1].

## Background
SCADE was introduced in the paper "SCADE: NeRFs from Space Carving with Ambiguity-Aware Depth Estimates" [S1]. It addresses the underconstrained nature of NeRF reconstruction from a modest number of in-the-wild views by regularizing optimization with depth estimates [S1]. The method builds on the idea of using depth priors but improves upon them by modeling multimodality in depth estimates and using a space carving loss for 3D supervision [S1].

## Sources
[S1] SCADE: NeRFs from Space Carving with Ambiguity-Aware Depth Estimates, https://doi.org/10.1109/cvpr52729.2023.01585, fetched 2026-10-29
