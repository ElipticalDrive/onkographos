# Adversarial Training (GAN)

Also called: Discriminator Training, GAN Loss, Joint Adversarial-Rasterization Training, LSGAN Adversarial Training

## Overview
Adversarial Training integrates Generative Adversarial Networks (GANs) into volume rendering or point-based synthesizers to improve photorealism and reduce artifacts by learning generative capabilities that standard differentiable rendering pipelines lack [S2]. It distinguishes itself from pure differentiable rendering by introducing a discriminator network that classifies rendered images as real or fake, providing a non-pixel-wise loss signal that encourages high-frequency detail and structural coherence [S1, S2]. Unlike methods that only optimize pixel-wise reconstruction errors, this approach explicitly models the distribution of real images, helping the generator generalize better on unseen inputs [S2].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Ground-truth images ($I_{gt}$), generated/fake images ($G(z)$ or $R_\theta(\cdot)$), camera parameters ($\theta$), and latent codes ($z$) if applicable [S1, S2, S3].
*   **Outputs:** Discriminator scores for real and fake images; updated parameters for the synthesizer (generator) $\theta$ and discriminator $\phi$ [G].

**Data Structures:**
*   **Synthesizer ($R_\theta$):** A neural network (e.g., MLP, CNN, or 3D Gaussian splatting renderer) parameterized by $\theta$ that maps scene representation and camera pose to image space [S2, S3].
*   **Discriminator ($D_\phi$):** A neural network parameterized by $\phi$ that outputs a scalar score indicating the likelihood of an image being real [S1, S2].
    *   *Multi-scale variant:* $D_\phi$ may consist of $N_s$ branches, each processing the image at a different resolution scale $i$ [S2].
    *   *Pose branch variant:* $D_\phi$ may include a pose encoder branch $d_p$ that estimates a pose embedding $p_I$ from the input image [S3].

**Numbered Steps:**
1.  **Initialization:** Initialize synthesizer $R_\theta$ and discriminator $D_\phi$ [S2]. If using multi-scale discrimination, initialize $N_s$ branches [G]. If using pose-guided training, initialize pose encoder MLPs [G].
2.  **Forward Pass (Generator):** Render an image $S$ using the synthesizer given current scene representation and camera parameters $\theta$ [S2]. Let $G(z)$ denote the generated result [S1].
3.  **Forward Pass (Discriminator - Real):** Feed ground-truth image $I_{gt}$ (potentially scaled to resolution $i$) into $D_\phi$ to obtain score $D_\phi(I_{gt})$ [S2].
4.  **Forward Pass (Discriminator - Fake):** Feed generated image $S$ (or $G(z)$) into $D_\phi$ to obtain score $D_\phi(S)$ [S2].
5.  **Compute Discriminator Loss:** Calculate $L_{adv}^\phi$ (or $L_{GAN,D}$) based on the chosen GAN formulation (LSGAN or non-saturating with R1) [S1, S2, S3].
6.  **Compute Auxiliary Losses:** Calculate perceptual loss, pose loss, or geometric regularization losses if applicable [S2, S3].
7.  **Update Discriminator:** Minimize the total discriminator loss with respect to $\phi$ [S1, S2, S3].
8.  **Update Generator:** Calculate generator loss $L_{adv}^G$ (or $L_{adv}$) using the discriminator's output on fake images [S2]. Minimize this loss with respect to $\theta$ [S1].
9.  **Test Time:** Remove $D_\phi$ from the pipeline [S2]. Use only $R_\theta$ for inference to avoid added complexity [S2].

**Formulas:**

*   **LSGAN Adversarial Loss (Multi-scale):**
    Used in CE-NPBG [S2].
    $$ L_{adv}^\phi = \sum_{i=1}^{N_s} \left[ \sum_{t=1}^{T} D_\phi(R_\theta(S_t^{(i)}))^2 + (D_\phi(I_{gt}^{(i)}) - 1)^2 \right] $$
    Where:
    *   $N_s$: Total number of discriminator scales (Typical value: 5) [S2].
    *   $I_{gt}^{(i)}$: Scale-adjusted ground-truth image at scale $i$ [S2].
    *   $S_t^{(i)}$: Rasterized raw image at resolution level $t$ and scale $i$ [S2].
    *   $R_\theta$: Synthesizer network [S2].
    *   $D_\phi$: Discriminator network [S2].

*   **Non-Saturating Adversarial Loss with R1 Regularization:**
    Used in GSGAN [S3].
    $$ L_{adv} = \mathbb{E}_{z \sim P_z, \theta \sim P_\theta} [f(d(g(z, \theta)))] + \mathbb{E}_{I_r \sim P_{I_r}} [f(-d(I_r)) + \lambda ||\nabla d(I_r)||^2] $$
    Where:
    *   $f(t) = -\log(1 + \exp(-t))$ is the softplus function [S3].
    *   $d(\cdot)$ is the discriminator output [S3].
    *   $g(z, \theta)$ is the generator output [S3].
    *   $\lambda$: R1 regularization strength [S3].
    *   $I_r$: Real image [S3].

*   **Logistic Loss Variant (Chu et al. [7] cited in S1):**
    $$ L_{GAN,D} = - \log(D(x)) - \log(1 - D(G(z))) $$
    $$ L_{GAN,G} = - \log(D(G(z))) $$
    Where $x$ is real data and $G(z)$ is generated data [S1]. Note: S1 also presents a weighted sum form including this term: $L_{GAN,D} = - \frac{1}{2} [ \frac{1}{N} \bigoplus_{i=1}^N \log(D(x_i)) + \log(1 - D(G(z_i))) ]$ [S1].

*   **Pose Contrastive Loss:**
    Used in GSGAN [S3].
    $$ L_{pose} = -\log \left( \frac{\exp(\text{sim}(p_I, p_\theta^+) / \tau)}{\sum_{b=1}^{B} \exp(\text{sim}(p_I, p_\theta^b) / \tau)} \right) $$
    Where:
    *   $p_I$: Pose embedding from discriminator's pose branch $d_p$ [S3].
    *   $p_\theta$: Pose embedding from camera parameter $\theta$ via MLP encoder [S3].
    *   $p_\theta^+$: Positive sample corresponding to $p_I$ [S3].
    *   $\tau$: Temperature scaling parameter [S3].
    *   $B$: Batch size [S3].
    *   $\text{sim}(\cdot, \cdot)$: Cosine similarity [S3].
    *   *Note:* $L_{pose}$ is calculated using real data for discriminator training and fake data for generator training [S3].

*   **Geometric Regularization Losses:**
    Used in GSGAN [S3].
    $$ L_{center} = \frac{1}{N} \sum_{j=1}^N ||\mu_{A,j}^0||^2 $$
    $$ L_{knn} = \frac{1}{NK} \sum_{j=1}^N \sum_{k=1}^K ||\mu_{A,j}^0 - \text{KNN}(\mu_{A,j}^0, k)||^2 $$
    Where:
    *   $\mu_{A,j}^0$: Position of the $j$-th anchor Gaussian at the coarsest level [S3].
    *   $N$: Number of anchor Gaussians [S3].
    *   $K$: Number of nearest neighbors [S3].
    *   $\text{KNN}(\cdot, k)$: Position of the $k$-th nearest neighbor [S3].

*   **Total Loss:**
    $$ L = L_{adv} + \lambda_{pose} L_{pose} + \lambda_{center} L_{center} + \lambda_{knn} L_{knn} $$
    Where $\lambda_{pose}, \lambda_{center}, \lambda_{knn}$ are weights for the respective objectives [S3].

**Parameters:**
*   $N_s$: Number of discriminator scales. Typical value: 5 [S2].
*   $\lambda$: R1 regularization strength [S3].
*   $\tau$: Temperature scaling parameter in contrastive loss [S3].
*   $K$: Number of nearest neighbors for $L_{knn}$ [S3].
*   $\lambda_{pose}, \lambda_{center}, \lambda_{knn}$: Strengths of pose, center, and KNN regularization losses [S3].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def train_adversarial_step(real_images, fake_images, camera_params, latent_codes, 
                           synthesizer, discriminator, pose_encoder, 
                           hyperparams):
    """
    One step of adversarial training for volume/point rendering.
    
    Args:
        real_images: List of ground-truth images at different scales or single resolution.
        fake_images: Generated images from synthesizer.
        camera_params: Camera pose parameters theta.
        latent_codes: Latent vectors z (if applicable).
        synthesizer: Network R_theta.
        discriminator: Network D_phi.
        pose_encoder: MLP for pose embedding.
        hyperparams: Dict containing Ns, lambda, tau, K, lambda_pose, etc.
    """
    
    # 1. Discriminator Forward Pass
    real_scores = []
    fake_scores = []
    
    if hyperparams.get('multi_scale'):
        for i in range(hyperparams['Ns']):
            real_scaled = resize_bilinear(real_images[i], target_scale=i)
            real_scores.append(discriminator(real_scaled))
            fake_scaled = resize_bilinear(fake_images[i], target_scale=i)
            fake_scores.append(discriminator(fake_scaled))
    else:
        real_scores.append(discriminator(real_images[0]))
        fake_scores.append(discriminator(fake_images[0]))
        
    # 2. Compute Discriminator Loss
    d_loss = 0.0
    if hyperparams['loss_type'] == 'LSGAN':
        for i in range(len(real_scores)):
            d_loss += sum(s**2 for s in fake_scores[i]) + sum((s - 1)**2 for s in real_scores[i])
    elif hyperparams['loss_type'] == 'R1':
        def softplus(t):
            return -math.log(1 + math.exp(-t))
            
        fake_loss_term = softplus(fake_scores[0]).mean()
        
        real_score = real_scores[0]
        grad_real = compute_gradient(real_score, real_images[0])
        r1_reg = hyperparams['lambda'] * sum(g**2 for g in grad_real)
        real_loss_term = softplus(-real_score).mean() + r1_reg
        
        d_loss = fake_loss_term + real_loss_term

    # 3. Update Discriminator
    apply_update(discriminator, d_loss, hyperparams['lr_disc'])

    # 4. Compute Generator Loss
    g_loss = 0.0
    if hyperparams['loss_type'] == 'LSGAN':
        g_loss = sum(s**2 for s in fake_scores).mean()
    elif hyperparams['loss_type'] == 'R1':
        g_loss = fake_loss_term
        
    # 5. Add Auxiliary Losses (if applicable)
    if hyperparams.get('use_pose'):
        pose_emb_theta = pose_encoder(camera_params)
        pose_emb_img_real = discriminator.pose_branch(real_images[0])
        pose_emb_img_fake = discriminator.pose_branch(fake_images[0])
        
        sim_real = cosine_similarity(pose_emb_img_real, pose_emb_theta)
        sim_fake = cosine_similarity(pose_emb_img_fake, pose_emb_theta)
        
        l_pose_real = -softplus(-sim_real)
        l_pose_fake = -softplus(-sim_fake)
        
        g_loss += hyperparams['lambda_pose'] * l_pose_fake
        d_loss += hyperparams['lambda_pose'] * l_pose_real

    if hyperparams.get('use_geo_reg'):
        gaussians = synthesizer.get_anchor_gaussians()
        mu_0 = gaussians.positions_coarsest_level
        
        l_center = sum(norm(mu)**2 for mu in mu_0) / len(mu_0)
        
        l_knn = 0.0
        for j, mu_j in enumerate(mu_0):
            neighbors = get_k_nearest_neighbors(mu_0, k=hyperparams['K'])
            dist_sum = sum(norm(mu_j - n)**2 for n in neighbors)
            l_knn += dist_sum
        l_knn = l_knn / (len(mu_0) * hyperparams['K'])
        
        g_loss += hyperparams['lambda_center'] * l_center
        g_loss += hyperparams['lambda_knn'] * l_knn

    # 6. Update Generator
    apply_update(synthesizer, g_loss, hyperparams['lr_gen'])

    return d_loss, g_loss

# Helper functions (standard operations)
def resize_bilinear(image, target_scale):
    # Returns image resized to target resolution using bilinear interpolation
    pass

def compute_gradient(output, input_tensor):
    # Returns gradient of output w.r.t input_tensor via automatic differentiation
    pass

def apply_update(network, loss, learning_rate):
    # Computes gradients of loss w.r.t network parameters and applies SGD/Adam update
    pass

def cosine_similarity(a, b):
    return sum(a_i * b_i for a_i, b_i in zip(a, b)) / (norm(a) * norm(b))

def get_k_nearest_neighbors(points, k):
    # Returns list of k nearest neighbor coordinates for each point using KD-tree or brute force
    pass

def norm(v):
    return math.sqrt(sum(x**2 for x in v))
```

**Edge Cases and Pitfalls:**
*   **Discriminator Removal:** The discriminator must be removed at test time to avoid adding inference complexity [S2].
*   **Precision:** R1 regularization requires computing gradients of the discriminator output with respect to the input image, which can be numerically unstable if not implemented carefully (e.g., using `create_graph=True` in PyTorch) [S3].
*   **Balance:** The weights $\lambda_{pose}, \lambda_{center}, \lambda_{knn}$ must be tuned to prevent one loss term from dominating [S3].
*   **Multi-scale Alignment:** When using multi-scale discriminators, ground-truth images must be correctly scaled to match the discriminator branches [S2].

## Subtopics

### [Lighting Prediction Network Training](19342-lighting-prediction-network-training.md)
A training strategy for predicting lighting conditions in street scenes that addresses depth rendering ambiguity and encourages photorealism through adversarial supervision. It distinguishes itself from standard differentiable rendering pipelines by combining a multi-term hybrid loss (including sky regression, reconstruction, and regularization) with a PatchGAN discriminator, trained in a two-stage process (pre-training followed by joint adversarial training) to stabilize convergence.

## Operating characteristics
*   **Time Complexity:** Training is slower than pure differentiable rendering due to the alternating optimization of two networks (generator and discriminator) [S1, S2]. The multi-scale discriminator adds computational overhead proportional to the number of scales $N_s$ [S2].
*   **Memory Complexity:** Requires storing gradients for both networks [G]. The R1 regularization term requires storing the computational graph for the discriminator's input gradients, increasing memory usage [G].
*   **Performance:** Produces more realistic textures and fewer artifacts than pixel-wise loss-only methods, especially in regions with sparse point clouds or insufficient geometric information [S2].
*   **Strengths:** Improves generalization on unseen inputs; handles high-frequency details better than MSE/SSIM losses [S2].
*   **Limitations:** Training instability is a common issue in GANs; requires careful tuning of hyperparameters (e.g., $\lambda$, learning rates) [S1, S3]. The discriminator must be removed at test time, adding implementation complexity [S2].
*   **When to use:** When photorealism and texture quality are prioritized over strict geometric consistency or when the scene representation is incomplete (e.g., sparse points) [S2].
*   **When not to use:** When inference speed is critical and the discriminator cannot be removed (though it usually can be) [S2]; when training stability is a major concern and resources are limited.

## Background
Adversarial training in the context of volume rendering and novel view synthesis has been adapted from 2D image generation GANs [S1]. The concept of using a discriminator to guide a generator was introduced by Goodfellow et al. [14] (cited in S1) [S1]. In 3D/NeRF contexts, it has been applied to super-resolution [S1], point-based graphics [S2], and 3D Gaussian splatting [S3]. The specific integration into radiance-field optimization aims to overcome the limitations of differentiable rendering, which often produces blurry results due to the nature of pixel-wise losses [S2].

## Sources
[S1] Volumetric Isosurface Rendering with Deep Learning-Based Super ..., https://ieeexplore.ieee.org/abstract/document/8918030, fetched 2026-10-31
[S2] CE-NPBG: Connectivity Enhanced Neural Point-Based Graphics for Novel View Synthesis in Autonomous Driving Scenes, https://doi.org/10.1109/cvprw67362.2025.00240, fetched 2026-10-29
[S3] GSGAN: Adversarial Learning for Hierarchical Generation of 3D Gaussian Splats, https://doi.org/10.52202/079017-2171, fetched 2026-10-29
