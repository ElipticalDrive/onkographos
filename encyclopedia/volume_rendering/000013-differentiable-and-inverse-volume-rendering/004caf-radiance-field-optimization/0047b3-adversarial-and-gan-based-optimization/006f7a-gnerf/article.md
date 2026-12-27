# GNeRF

Also called: GAN-based Neural Radiance Field without Posed Camera, Generative NeRF

## Overview
GNeRF is a method for joint neural radiance field (NeRF) reconstruction and camera pose estimation from unposed images, specifically designed for challenging scenes with low texture or repeated patterns where traditional Structure-from-Motion fails [S3]. It differs from standard NeRF optimization by treating camera poses as latent variables optimized via a hybrid adversarial and photometric scheme, allowing it to recover geometry and poses from random initialization without coarse initialization [S3].

## How it works
**Inputs:** A set of $n$ uncalibrated RGB images $\mathcal{I} = \{I_1, \dots, I_n\}$ of a single scene [S3]. No camera poses or intrinsics are required as input (intrinsics are shared and fixed per scene) [S3].
**Outputs:** A trained NeRF model $F_\Theta$ and estimated camera poses $\Phi = \{\phi_1, \dots, \phi_n\}$ [S3].

### Data Structures and Parameters
*   **NeRF Model ($F_\Theta$):** An MLP mapping 3D location $x \in \mathbb{R}^3$ and viewing direction $d \in [-\pi, \pi]^2$ to color $c \in \mathbb{R}^3$ and density $\sigma$ [S3]. MLP dimension is increased to 360 to keep overall parameters unchanged compared to original NeRF [S3].
*   **Camera Pose ($\phi$):** Represented as a 9D vector: translation $t \in \mathbb{R}^3$ and rotation $r \in \mathbb{R}^6$ [S3]. The 6D rotation vector is derived from a rotation matrix $R \in \mathbb{R}^{3 \times 3}$ by dropping the last column [S3].
*   **Generator ($G$):** Uses the original NeRF architecture with hierarchical sampling [S3]. Coarse and importance sampling both use 64 points [S3]. MLPs for coarse and fine pose spaces are aligned [S3].
*   **Discriminator ($D$):** Follows the GRAF architecture with instance normalization and spectral normalization [S3].
*   **Inversion Network ($E$):** Built on a Vision Transformer, modified to output a 9D camera pose vector [S3].
*   **Intrinsics:** SIMPLE PINHOLE model. Dataset-specific values used in evaluation: $f=1111.111$, $cx=400$, $cy=400$ [S3].

### Optimization Phases
The method uses a hybrid iterative scheme: **Phase A** (Adversarial Estimation) and **Phase B** (Photometric Refinement), interleaved as `A, AB...AB, B` [S3].

#### Phase A: Pose-free NeRF Estimation
Goal: Obtain coarse poses and radiance field using adversarial training.

1.  **Initialization:** Set all camera extrinsics to identity [S3]. Sample poses $\phi$ from a prior distribution (e.g., uniform upper hemisphere) [S3].
2.  **Generator Forward:** For sampled $\phi$, $G$ queries $F_\Theta$ and renders an image $\hat{I} = G(\phi; F_\Theta)$ [S3].
3.  **Dynamic Patch Sampling:** Decompose real images $\mathcal{I}$ and generated images into $16 \times 16$ patches with dynamic scale and random offset [S3].
4.  **Discriminator Training:** Minimize adversarial loss $L_A$ between real patches $P_d(\mathcal{I})$ and generated patches $P_g(\mathcal{I}|\Theta)$ [S3]:
    $$ \min_\Theta \max_\eta L_A(\Theta, \eta) = \mathbb{E}_{I \sim P_d}[\log(D(I; \eta))] + \mathbb{E}_{\hat{I} \sim P_g}[\log(1 - D(\hat{I}; \eta))] $$
    where $\eta$ are discriminator parameters [S3].
5.  **Inversion Network Training:** Train $E$ to map generated image patches back to poses [S3]. Loss $L_E$:
    $$ L_E(\theta_E) = \mathbb{E}_{\phi \sim P(\phi)} \| E(G(\phi; F_\Theta); \theta_E) - \phi \|_2^2 $$
    where $\theta_E$ are inversion network parameters [S3].
6.  **Pose Estimation for Real Images:** After convergence of Phase A, apply $E$ to real image patches (static sampling: $64 \times 64$ uniform patches) to get initial pose estimates $\phi_i^0 = E(I_i)$ [S3].

#### Phase B: Regularized Learning Strategy
Goal: Refine NeRF and poses using photometric loss regularized by inversion network predictions.

1.  **Hybrid Loss:** Minimize $L_R$ combining photometric error $L_N$ and L2 penalty on inversion predictions:
    $$ L_R(\Theta, \Phi) = L_N(\Theta, \Phi) + \lambda \sum_{i=1}^n \| E(I_i; \theta_E) - \phi_i \|_2^2 $$
    where $L_N(\Theta, \Phi) = \frac{1}{n} \sum_{i=1}^n \| I_i - \hat{I}_i \|_2^2$ and $\hat{I}_i = G(\phi_i; F_\Theta)$ [S3].
2.  **Interleaved Optimization:** Alternate between Phase A (to narrow domain gap) and Phase B (to refine geometry/poses) in an `AB...AB` sequence [S3].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def gnerf_optimization(images, num_iterations, prior_pose_sampler):
    # Initialize NeRF model F_Theta (MLP dim 360, 64 coarse + 64 importance samples) [S3]
    F_Theta = MLP(dim=360, coarse_samples=64, fine_samples=64)
    
    # Initialize Discriminator D (GRAF architecture) and Inversion Network E (ViT) [S3]
    D = Discriminator()
    E = InversionNetwork()
    
    # Initialize camera poses to identity (t=[0,0,0], r=[1,0,0,0,1,0]) [S3]
    identity_pose = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    Phi = [identity_pose[:] for _ in images]
    
    # Optimizers [S3]
    opt_G = RMSprop(parameters=F_Theta.parameters(), lr=0.0005)
    opt_D = RMSprop(parameters=D.parameters(), lr=0.0001)
    opt_E = Adam(parameters=E.parameters(), lr=0.0001)
    opt_P = Adam(parameters=Phi, lr=0.005)
    
    # Weighting coefficient for L2 penalty. Typical value not specified in sources [S3]
    lambda_penalty = 1.0  
    
    # Intrinsic scaling: scale intrinsics up initially, then progressively increase to original [S3]
    scale_intrinsics(images, target_scale=2.0)
    
    for step in range(num_iterations):
        # Phase A: Adversarial Training
        # 1. Sample random poses from prior distribution [S3]
        phi_samples = prior_pose_sampler.sample_batch(batch_size=16)
        
        # 2. Generate images via NeRF rendering
        generated_images = [render_image(F_Theta, phi) for phi in phi_samples]
        
        # 3. Dynamic Patch Sampling (16x16, random offset/scale) [S3]
        real_patches = dynamic_patch_sample(images, size=16)
        fake_patches = dynamic_patch_sample(generated_images, size=16)
        
        # 4. Update Discriminator
        loss_D = adversarial_loss(D, real_patches, fake_patches)
        opt_D.zero_grad()
        loss_D.backward()
        opt_D.step()
        
        # 5. Update Generator (NeRF)
        loss_G = adversarial_loss(D, real_patches, fake_patches)
        opt_G.zero_grad()
        loss_G.backward()
        opt_G.step()
        
        # 6. Update Inversion Network (Self-supervised on generated patches) [S3]
        loss_E = inversion_loss(E, generated_images, phi_samples)
        opt_E.zero_grad()
        loss_E.backward()
        opt_E.step()
        
        # Phase B: Photometric Refinement (Interleaved as AB...AB) [S3]
        # 1. Static Patch Sampling (64x64) for pose estimation of real images [S3]
        estimated_poses_from_E = []
        for img in images:
            patches = static_patch_sample(img, size=64)
            # Aggregate pose predictions from patches
            pose_preds = [E(patch) for patch in patches]
            avg_pose = [sum(p[j] for p in pose_preds) / len(pose_preds) for j in range(9)]
            estimated_poses_from_E.append(avg_pose)
            
        # 2. Update NeRF and Poses with Hybrid Loss
        rendered_images = [render_image(F_Theta, phi) for phi in Phi]
        
        # Photometric Loss: L_N = (1/n) * sum(||I_i - I_hat_i||_2^2) [S3]
        loss_N = 0.0
        for img, gen_img in zip(images, rendered_images):
            loss_N += sum((img[r][c] - gen_img[r][c])**2 for r in range(400) for c in range(400))
        loss_N /= (len(images) * 400 * 400)
        
        # Regularization Loss: L_Reg = lambda * sum(||E(I_i) - phi_i||_2^2) [S3]
        loss_Reg = 0.0
        for ep, phi in zip(estimated_poses_from_E, Phi):
            loss_Reg += sum((e - p)**2 for e, p in zip(ep, phi))
        loss_Reg *= lambda_penalty
        
        loss_R = loss_N + loss_Reg
        
        opt_G.zero_grad()
        opt_P.zero_grad()
        loss_R.backward()
        opt_G.step()
        opt_P.step()
        
    return F_Theta, Phi

# Standard helper definitions [G]
def render_image(model, pose):
    # Simulates NeRF volume rendering given pose and model
    return model.query(pose)
def dynamic_patch_sample(imgs, size):
    # Returns random crops with dynamic scale and offset
    return [random_crop(img, size) for img in imgs]
def static_patch_sample(img, size):
    # Returns uniform grid crops across the image
    return [img[r:r+size, c:c+size] for r in range(0, 400, size) for c in range(0, 400, size)]
def adversarial_loss(D, real, fake):
    return mean(log(D(real))) + mean(log(1 - D(fake)))
def inversion_loss(E, imgs, poses):
    return mean((E(img) - pose)**2 for img, pose in zip(imgs, poses))
class RMSprop:
    def __init__(self, parameters, lr): self.parameters = parameters; self.lr = lr
    def zero_grad(self): pass
    def step(self): for p in self.parameters: p -= self.lr * gradient(p)
class Adam:
    def __init__(self, parameters, lr): self.parameters = parameters; self.lr = lr
    def zero_grad(self): pass
    def step(self): for p in self.parameters: p -= self.lr * gradient(p)
```

### Edge Cases and Pitfalls
*   **Rotation Representation:** Quaternions and Euler angles are discontinuous; the 6D embedding is used to ensure smooth learning [S3].
*   **Local Minima:** Direct photometric optimization is sensitive to low texture and lighting variations [S3]. The hybrid iterative scheme is necessary to avoid local minima [S3].
*   **Receptive Field:** Pose accuracy degrades on scenes with sufficient reliable keypoints compared to COLMAP due to the inversion network's limited receptive field [S3].
*   **Intrinsic Scaling:** Camera intrinsics are scaled up at the beginning to maximize receptive field, then progressively increased to original values to focus on fine details [S3].

## Operating characteristics
*   **Time Complexity:** Training takes approximately 30 hours per scene on a single Nvidia RTX TITAN GPU [S3].
*   **Memory Complexity:** Uses hierarchical sampling (64 points coarse, 64 points importance sampling) and patch-based GAN training to manage memory [S3].
*   **Performance:** On Synthetic-NeRF, GNeRF performs on par with COLMAP-based NeRF (C+n) but outperforms it in challenging scenes (repeated patterns/low texture) [S3]. On DTU, it outperforms COLMAP-based NeRF [S1]. It achieves higher PSNR on DTU scenes Scan48 and Scan104, but lower on Scan97 compared to IDR [S3].
*   **Strengths:** Robust to low texture, repeated patterns, and random pose initialization. Does not require masks or coarse initialization [S3].
*   **Limitations:** Pose accuracy is lower than COLMAP on scenes with sufficient keypoints due to the inversion network's limited receptive field [S3].

## Background
GNeRF was introduced by Meng et al. in March 2021 [S1, S3]. It extends NeRF to the realm of unposed camera estimation by integrating GANs [S3]. It addresses the limitations of methods like iNeRF and NeRF-- which require short trajectories and rough initialization, and COLMAP-based methods which fail on low-texture scenes [S3].

## Sources
[S1] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S2] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S3] GNeRF: GAN-based Neural Radiance Field without Posed Camera, https://doi.org/10.1109/iccv48922.2021.00629, fetched 2026-10-26
