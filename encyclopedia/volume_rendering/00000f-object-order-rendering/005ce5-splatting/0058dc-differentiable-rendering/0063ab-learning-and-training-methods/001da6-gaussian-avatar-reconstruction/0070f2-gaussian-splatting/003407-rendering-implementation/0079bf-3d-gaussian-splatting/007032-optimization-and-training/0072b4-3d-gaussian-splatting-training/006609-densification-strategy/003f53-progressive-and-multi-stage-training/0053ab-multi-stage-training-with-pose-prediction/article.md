# Multi-stage Training with Pose Prediction

Also called: FineSplat training phases, Training and Inference Protocol, Two-stage Training with Pose-free Inference, RLSplat Training

## Overview
Multi-stage training with pose prediction addresses the instability of jointly optimizing camera poses and Gaussian scene attributes in feed-forward 3D Gaussian Splatting (3DGS) models. By decoupling the learning of geometry/attributes from pose estimation, it prevents error propagation where incorrect poses corrupt the Gaussian distribution [S1, S2, unofficial]. It sets itself apart from single-stage end-to-end training by establishing a robust geometric prior in early stages, allowing the final stage to refine the model in a fully pose-free setting [S1, unofficial]. It differs from [Hybrid Coarse-to-Fine Strategy](7173-hybrid-coarse-to-fine-strategy.md) by focusing on temporal decoupling of pose vs. attribute optimization rather than resolution scaling, and from [Free-View Training (FVT)](15162-free-view-training-fvt.md) by explicitly freezing pose-estimation branches during attribute refinement [S2, unofficial].

## How it works
The method partitions training into discrete stages, progressively unfreezing parameters and removing camera supervision to transition from pose-conditioned to pose-free inference.

### Inputs and Outputs
*   **Inputs:** Input RGB images $I_{in}$, ground-truth (GT) camera poses/intrinsics (for Stage 1 and 2), and optionally GT target views for supervision.
*   **Outputs:** A set of 3D Gaussians $\mathcal{G}$ (centers, covariances, colors, opacities) and, in the final stage, predicted camera poses for target views.

### Data Structures
The model typically consists of:
1.  **Geometry/Reconstructor Branch:** Predicts Gaussian centers and coarse attributes from input views.
2.  **Attribute Refiner/Decoder:** Refines Gaussian attributes (color, opacity, covariance) and potentially predicts fine-scale details.
3.  **Pose Estimator:** Predicts camera poses (context and target) [S1, S2, unofficial].
4.  **Gaussian Decoder:** Converts latent features or anchor points into final Gaussian parameters [S1, S3, unofficial].

### Numbered Steps

**Stage 1: Initial Geometry and Pose Learning**
1.  **Setup:** Initialize the model with a pixel-aligned or patch-aligned Gaussian decoder. Use GT camera poses as input conditions [S1, S2, unofficial].
2.  **Forward Pass:** Render input and sampled target views using the current Gaussians.
3.  **Loss Calculation:**
    *   Compute reconstruction loss (L1/LPIPS or MSE/LPIPS) between rendered and GT images [S1, S2, S3, unofficial].
    *   Compute camera loss $L_{cam}$ supervising predicted poses/intrinsics against GT [S1, S3, unofficial].
    *   Total Loss: $L = L_{recon} + \lambda L_{perc} + L_{cam}$ (if applicable) [S1, S3, unofficial].
4.  **Update:** Optimize the attribute branch’s last $K$ Transformer blocks and the Gaussian decoder. In some variants, optimize the entire geometry backbone and decoder with random allocations [S1, S3, unofficial].
5.  **Iteration:** Train for a fixed number of iterations (e.g., 120K for pixel-aligned, then 80K for patch-aligned in FineSplat; 40K steps in RLSplat) [S1, S3, unofficial].

**Stage 2: Pose-Free Attribute Refinement**
1.  **Freeze:** Freeze the Stage 1 trained parameters (geometry branch/reconstructor) [S1, S2, unofficial].
2.  **Setup:** Use GT camera poses for input views to ensure stable geometry. Train the attribute refiner/feature projection branch [S2, unofficial].
3.  **Forward Pass:** Render target views at multiple steps $T$ (e.g., $T=4$) [S1, unofficial].
4.  **Loss Calculation:**
    *   Supervise the output at every step $i \in \{0, \dots, T\}$ [S1, unofficial].
    *   Loss: $L = \frac{1}{T} \sum_{i=1}^{T} (L_2(\hat{I}^{(i)}, I) + \lambda L_{perc}(\hat{I}^{(i)}, I))$ [S1, unofficial].
    *   Detach tokens between steps to prevent gradient flow across refinement steps [S1, unofficial].
    *   In RLSplat, include projection loss $L_{proj}$ with cheirality penalty and locality regularizers [S3, unofficial].
5.  **Update:** Optimize only the refiner/attribute branch parameters [S1, S2, unofficial]. In RLSplat, this stage may also introduce a policy head for Gaussian allocation [S3, unofficial].

**Stage 3: End-to-End Fine-Tuning (Pose-Free)**
1.  **Unfreeze:** Unfreeze all parameters, including the pose estimator and Gaussian head [S1, unofficial].
2.  **Setup:** Remove camera loss. Use predicted context and target cameras (pose-free setting) [S1, unofficial].
3.  **Forward Pass:** Render views using predicted poses.
4.  **Loss Calculation:**
    *   Supervise Stage-1 Gaussians and final output.
    *   Loss averaged over steps $i=0, \dots, T$ [S1, unofficial].
    *   In RLSplat, activate policy loss $L_{policy} = -J_{policy}$ to optimize discrete allocations via GSPO [S3, unofficial].
5.  **Update:** Fine-tune the full model [S1, S3, unofficial].

### Formulas
*   **Reconstruction Loss (FineSplat/InfiniSplat):**
    $$ L = \frac{1}{T} \sum_{i=1}^{T} \left( L_2(\hat{I}^{(i)}, I) + \lambda L_{perc}(\hat{I}^{(i)}, I) \right) $$
    Where $L_2$ is MSE, $L_{perc}$ is VGG-19 perceptual loss, and $\lambda = 0.2$ [S1, unofficial].
*   **Total Loss (RLSplat):**
    $$ L_{total} = L_{recon} + L_{cam} + L_{proj} + L_{vor} + L_{offset} + L_{policy} $$
    Where $L_{recon}$ combines MSE and LPIPS, $L_{cam}$ supervises translation/rotation/FOV, $L_{proj}$ reprojects anchors with cheirality penalty, and $L_{policy}$ optimizes allocation probabilities [S3, unofficial].
*   **Scene Scale Normalization (InfiniSplat):**
    Translations are normalized by $s_{norm}$, derived from the maximum pairwise distance between context camera centers [S2, unofficial].

### Parameters
*   **Optimizer:** AdamW with $\beta_1=0.9, \beta_2=0.95$, weight decay 0.05 (multi-dimensional params only), gradient clipping max norm 1.0 [S1, unofficial].
*   **Precision:** bfloat16 mixed precision [S1, unofficial].
*   **Learning Rates (FineSplat):**
    *   Stage 1: $2 \times 10^{-5}$, no warm-up, cosine decay [S1, unofficial].
    *   Stage 2: $1 \times 10^{-4}$, 200-iter linear warm-up, constant 80%, cosine decay 20% [S1, unofficial].
    *   End-to-End: $2 \times 10^{-5}$, 200-iter linear warm-up, cosine decay [S1, unofficial].
*   **Iterations (FineSplat):** Stage 1: 120K + 80K; Stage 2: 20K; End-to-End: 10K [S1, unofficial].
*   **Iterations (RLSplat):** Base: 40K steps; Policy: 5K steps [S3, unofficial].
*   **Gaussian Budget (RLSplat):** Sampled from $[2048, 16384V]$ where $V$ is input views [S3, unofficial].
*   **Kanc/Kgs:** 16 for Gaussian decoding in RLSplat [S3, unofficial].

### Edge Cases and Pitfalls
*   **Pose Error Propagation:** If Stage 1 poses are poor, Stage 2 attribute refinement may fail. Freezing Stage 1 in Stage 2 mitigates this [S1, unofficial].
*   **Cheirality Violations:** Gaussians behind the camera cause artifacts. $L_{proj}$ in RLSplat includes a cheirality penalty to prevent this [S3, unofficial].
*   **Gradient Flow:** Tokens must be detached between refinement steps to ensure each step learns from the state it receives, not from future steps [S1, unofficial].
*   **Scale Ambiguity:** Feed-forward models lack fixed world frames. Consistent scale normalization (e.g., using context camera distances) is required [S2, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Common Optimization Setup
optimizer = AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.05)
scheduler = CosineDecayScheduler(warmup_steps=200, total_steps=total_iters)

def compute_loss(rendered_img, gt_img, predicted_cameras, gt_cameras, lambda_perc=0.2):
    l2_loss = mse_loss(rendered_img, gt_img)
    perc_loss = vgg19_perceptual_loss(rendered_img, gt_img)
    recon_loss = l2_loss + lambda_perc * perc_loss
    
    cam_loss = camera_loss(predicted_cameras, gt_cameras)
    return recon_loss + cam_loss

def stage_1_training(model, dataset, iterations=120000):
    # Freeze refiner, optimize geometry/decoder
    freeze(model.refiner)
    for step in range(iterations):
        input_imgs, gt_cameras = dataset.sample()
        gaussians = model.geometry_encoder(input_imgs, gt_cameras)
        rendered_imgs = render(gaussians, gt_cameras)
        
        # Supervise with GT cameras
        loss = compute_loss(rendered_imgs, dataset.gt_targets, gt_cameras, gt_cameras)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

def stage_2_training(model, dataset, iterations=20000):
    # Freeze geometry, optimize refiner
    freeze(model.geometry_encoder)
    for step in range(iterations):
        input_imgs, gt_cameras = dataset.sample()
        
        # Use GT cameras for stable geometry
        gaussians = model.geometry_encoder(input_imgs, gt_cameras)
        
        # Multi-step refinement
        current_gaussians = gaussians
        total_loss = 0
        for t in range(4): # T=4 steps
            # Detach tokens to prevent cross-step gradients
            current_gaussians = detach(current_gaussians)
            refined_gaussians = model.refiner(current_gaussians, input_imgs)
            rendered_imgs = render(refined_gaussians, gt_cameras)
            
            loss = compute_loss(rendered_imgs, dataset.gt_targets, gt_cameras, gt_cameras)
            total_loss += loss
            
            # Update refiner only
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            current_gaussians = refined_gaussians

def stage_3_training(model, dataset, iterations=10000):
    # Unfreeze all, pose-free
    unfreeze(model)
    for step in range(iterations):
        input_imgs = dataset.sample_input()
        
        # Predict cameras
        predicted_cameras = model.pose_estimator(input_imgs)
        
        # Render with predicted cameras
        gaussians = model.geometry_encoder(input_imgs, predicted_cameras)
        refined_gaussians = model.refiner(gaussians, input_imgs)
        rendered_imgs = render(refined_gaussians, predicted_cameras)
        
        # No camera loss
        loss = compute_loss(rendered_imgs, dataset.gt_targets, predicted_cameras, None, lambda_perc=0.2)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
```

## Subtopics

### RLSplat Training
RLSplat introduces a resource-linear budget control mechanism. It differs from FineSplat/InfiniSplat by explicitly training a Gaussian allocation policy. Stage 1 (Base Training) trains the geometry backbone with random allocations sampled from $[2048, 16384V]$ to expose the decoder to varying densities. Stage 2 (Policy Training) adds a policy head initialized to uniform probabilities and fine-tunes the model with a policy loss $L_{policy} = -J_{policy}$, skewing budgets toward the lower end where allocation choices matter most. It uses a projection loss with a cheirality penalty to anchor Gaussians to source patches [S3, unofficial].

### InfiniSplat v2 Protocol
InfiniSplat v2 emphasizes the separation of reconstruction and refinement. Stage I trains the attribute branch with GT poses, supervising input and target views. Stage II freezes the reconstructor and trains the feature projection/refiner, using input-view losses for feedback. Inference supports both pose-conditioned (using GT poses) and pose-free (using predicted poses normalized by $s_{norm}$) modes, where the refiner updates attributes while network weights remain fixed [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Training is significantly longer than single-stage methods due to multiple stages (e.g., 230K+ iterations for FineSplat) [S1, unofficial]. However, inference is fast as it is feed-forward.
*   **Memory Complexity:** Requires storing intermediate states for multi-step refinement (e.g., 4 steps in FineSplat) [S1, unofficial]. RLSplat samples budgets up to 16K Gaussians per view, increasing memory usage [S3, unofficial].
*   **Performance:** Achieves higher PSNR/SSIM than single-stage baselines, especially at low Gaussian budgets [S3, unofficial]. FineSplat shows detailed splats due to patch-aligned decoding [S1, unofficial].
*   **Strengths:** Robust pose estimation; high-quality geometry; flexible inference modes [S1, S2, unofficial].
*   **Limitations:** Complex training pipeline; sensitive to hyperparameters (learning rates, warm-up) [S1, unofficial]; requires careful scale normalization [S2, unofficial].
*   **When to Use:** When high-fidelity novel view synthesis is required and computational resources allow for multi-stage training. When pose estimation is a bottleneck for single-stage methods.
*   **When Not to Use:** For real-time applications requiring minimal training time. When input poses are highly inaccurate and cannot be corrected by the pose estimator [S1, unofficial].

## Background
Multi-stage training with pose prediction originated from the challenges of feed-forward 3DGS, where joint optimization of poses and Gaussians leads to instability. FineSplat [S1, unofficial] introduced the three-phase approach (Stage 1: pixel/patch-aligned, Stage 2: refinement, Stage 3: end-to-end) to decouple pose and attribute learning. InfiniSplat v2 [S2, unofficial] refined this by freezing the reconstructor in Stage II to isolate attribute refinement. RLSplat [S3, unofficial] extended the concept to include budget control via policy learning, demonstrating the flexibility of multi-stage training for resource-constrained scenarios. These methods build on the shared principles of temporal decoupling and supervision curriculum [Parent].

## Sources
[S1] FineSplat: Fine Patches, Local Groups, Detailed Splats, https://arxiv.org/abs/2610.25011, fetched 2026-10-29 (unofficial)
[S2] InfiniSplat v2: Analyzing and Improving Feed-Forward 3DGS from Any Views, https://arxiv.org/abs/2610.20341, fetched 2026-10-29 (unofficial)
[S3] RLSplat: Resource-Linear Budget Control for Feed-forward 3D Gaussian Splatting, https://arxiv.org/abs/2610.27712, fetched 2026-10-26 (unofficial)
