# Adversarial Training (GAN)

Also called: Discriminator Training, GAN Loss, Joint Adversarial-Rasterization Training, LSGAN Adversarial Training

## Overview
Adversarial Training integrates a discriminator network into the optimization loop of a generative radiance field or synthesizer to enforce photorealism and reduce artifacts [S1, S2, S3]. It solves the problem of blurry or structurally inconsistent outputs common in supervised reconstruction by forcing the generator to produce images indistinguishable from ground-truth data [S2]. Unlike standard differentiable rendering pipelines that rely solely on pixel-wise or perceptual losses, this method introduces a competitive game where the discriminator classifies real versus fake images, providing high-frequency gradient signals that guide the generator [S1, S2].

## How it works
**Inputs and Outputs:**
*   **Generator ($G$):** The radiance field synthesizer (e.g., $R_\theta$) or super-resolution network. Inputs are camera parameters (pose $\theta$) and optionally a latent code $z$ [S2, S3]. Output is a rendered image $\mathbf{I}_{gen}$ [S2].
*   **Discriminator ($D$):** A neural network (often multi-scale) that takes an image as input and outputs a scalar score indicating realism [S2].
*   **Ground Truth ($I_{gt}$):** Real images from the training dataset [S2].

**Data Structures:**
*   **Discriminator Architecture:** Typically a convolutional neural network with multiple scales. In [S2], it uses $N_s$ scales (typically 5) to process images at different resolutions [S2].
*   **Pose Encoder:** An MLP that maps camera parameters $\theta$ to a pose embedding $p_\theta$ [S3].
*   **Anchor Gaussians:** In hierarchical models, a set of coarse-level Gaussians $\mu^0_A$ used for regularization [S3].

**Numbered Steps:**
1.  **Initialization:** Initialize generator parameters $\theta$ and discriminator parameters $\phi$ [G].
2.  **Forward Pass (Generator):** Render an image $\mathbf{I}_{gen} = G(\mathbf{x}, \mathbf{d}, \theta)$ or $\mathbf{I}_{gen} = R_\theta(S_t)$ from the current scene representation [S1, S2].
3.  **Discriminator Forward Pass:**
    *   Compute score for real image: $D(I_{gt})$ [S1, S2].
    *   Compute score for fake image: $D(\mathbf{I}_{gen})$ [S1, S2].
    *   If using pose guidance, compute pose embedding $p_I$ from $I_{gt}$ and $p_\theta$ from $\theta$ [S3].
4.  **Loss Calculation:**
    *   Compute Discriminator Loss ($L_{GAN,D}$) [S1, S2, S3].
    *   Compute Generator Loss ($L_{GAN,G}$) [S1, S2, S3].
    *   Compute auxiliary losses (Perceptual, Pose, Regularization) [S2, S3].
5.  **Optimization Step:**
    *   Update $\phi$ to minimize $L_{GAN,D}$ (and auxiliary discriminator losses) [G].
    *   Update $\theta$ to minimize $L_{GAN,G}$ (and auxiliary generator losses) [G].
6.  **Test Time:** Remove the discriminator $D$ from the pipeline. The generator $G$ is used for inference alone [S2].

**Formulas:**

*   **Discriminator Loss (LSGAN variant [S2]):**
    $$ L_{adv}^\phi = \sum_{i=1}^{N_s} \left[ \sum_{t=1}^{T} D_\phi(R_\theta(S_t^{(i)}))^2 + (D_\phi(I_{gt}^{(i)}) - 1)^2 \right] $$
    Where $N_s$ is the number of scales (typically 5), $I_{gt}^{(i)}$ is the scale-adjusted ground-truth image, and $S_t^{(i)}$ is the rasterized raw image at resolution level $t$ and scale $i$ [S2].

*   **Discriminator Loss (Non-saturating with R1 [S3]):**
    $$ L_{adv} = \mathbb{E}_{z \sim P_z, \theta \sim P_\theta} [f(d(g(z, \theta)))] + \mathbb{E}_{I_r \sim P_{I_r}} [f(-d(I_r)) + \lambda \|\nabla d(I_r)\|^2] $$
    Where $f(t) = -\log(1 + \exp(-t))$ is the softplus function, $\lambda$ is the R1 regularization strength, $g$ is the generator, and $d$ is the discriminator [S3].

*   **Generator Loss (Log Loss [S1]):**
    $$ L_{GAN,G} = -\log(D(G(z))) $$
    Where $G(z)$ is the generated result and $D(x)$ is the discriminator score for real data $x$ [S1].

*   **Generator Loss (LSGAN variant [S2]):**
    The generator minimizes the same terms as the discriminator but without the ground truth term:
    $$ L_{adv}^G = \sum_{i=1}^{N_s} \sum_{t=1}^{T} D_\phi(R_\theta(S_t^{(i)}))^2 $$
    (Implicitly, the generator updates $\theta$ to minimize this value) [S2].

*   **Pose Contrastive Loss [S3]:**
    $$ L_{pose} = -\log \left( \frac{\exp(\text{sim}(p_I, p_\theta^+) / \tau)}{\sum_{b=1}^{B} \exp(\text{sim}(p_I, p_\theta^b) / \tau)} \right) $$
    Where $\text{sim}(\cdot, \cdot)$ is cosine similarity, $\tau$ is temperature, $B$ is batch size, and $p_\theta^+$ is the positive sample corresponding to $p_I$ [S3].

*   **Anchor Regularization Losses [S3]:**
    $$ L_{center} = \frac{1}{N} \sum_{j=1}^{N} \|\mu_{A,j}^0\|^2 $$
    $$ L_{knn} = \frac{1}{NK} \sum_{j=1}^{N} \sum_{k=1}^{K} \|\mu_{A,j}^0 - \text{KNN}(\mu_{A,j}^0, k)\|^2 $$
    Where $\mu_{A,j}^0$ is the position of the $j$-th anchor Gaussian at the coarsest level, and $K$ is the number of nearest neighbors [S3].

*   **Total Loss [S3]:**
    $$ L = L_{adv} + \lambda_{pose} L_{pose} + \lambda_{center} L_{center} + \lambda_{knn} L_{knn} $$
    Where $\lambda_{pose}, \lambda_{center}, \lambda_{knn}$ are weighting factors [S3].

**Parameters:**
*   $N_s$: Total number of discriminator scales. Typical value: 5 [S2].
*   $\lambda$: R1 regularization strength [S3].
*   $\tau$: Temperature scaling parameter in contrastive loss [S3].
*   $K$: Number of nearest neighbors for $L_{knn}$ [S3].
*   $\lambda_{pose}, \lambda_{center}, \lambda_{knn}$: Strengths of corresponding objectives [S3].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def train_adversarial_step(generator, discriminator, pose_encoder, 
                           real_images, camera_params, latent_codes, 
                           hyperparams):
    # 1. Generate fake images
    fake_images = generator(latent_codes, camera_params)
    
    # 2. Discriminator Forward Pass
    scores_real = discriminator(real_images)
    scores_fake = discriminator(fake_images)
    
    # 3. Compute Discriminator Loss (Non-saturating with R1 [S3])
    def softplus(t):
        return -log(1 + exp(-t))
        
    # R1 Regularization: lambda * ||grad(D(real))||^2
    grad_real = compute_gradient(scores_real, real_images)
    r1_reg = sum(grad_real**2, dim=(1,2,3))
    r1_term = hyperparams['lambda_r1'] * r1_reg
    
    # Adversarial terms
    loss_d_adv_fake = mean(softplus(scores_fake))
    loss_d_adv_real = mean(softplus(-scores_real))
    
    loss_d = loss_d_adv_fake + loss_d_adv_real + mean(r1_term)
    
    # 4. Compute Generator Loss
    loss_g = loss_d_adv_fake
    
    # 5. Auxiliary Losses [S3]
    loss_aux = 0.0
    
    if hyperparams.get('use_pose_guidance'):
        pose_emb_params = pose_encoder(camera_params)
        pose_emb_images = discriminator.pose_branch(real_images)
        
        # Contrastive Loss
        sim_matrix = cosine_similarity(pose_emb_images, pose_emb_params)
        pos_sim = diag(sim_matrix)
        pos_sim_scaled = pos_sim / hyperparams['tau']
        numerator = exp(pos_sim_scaled)
        denominator = sum(exp(sim_matrix / hyperparams['tau']), dim=1)
        loss_pose = -mean(log(numerator / denominator))
        loss_aux += hyperparams['lambda_pose'] * loss_pose
        
        # Generator pose loss uses fake images
        pose_emb_fake = discriminator.pose_branch(fake_images)
        sim_matrix_fake = cosine_similarity(pose_emb_fake, pose_emb_params)
        pos_sim_fake = diag(sim_matrix_fake)
        numerator_fake = exp(pos_sim_fake / hyperparams['tau'])
        denominator_fake = sum(exp(sim_matrix_fake / hyperparams['tau']), dim=1)
        loss_pose_g = -mean(log(numerator_fake / denominator_fake))
        loss_g += hyperparams['lambda_pose'] * loss_pose_g

    if hyperparams.get('use_anchor_reg'):
        anchors = generator.get_coarsest_anchor_positions()
        loss_center = mean(norm(anchors, dim=1)**2)
        loss_aux += hyperparams['lambda_center'] * loss_center
        
        k = hyperparams['k_neighbors']
        dists = compute_knn_distances(anchors, k)
        loss_knn = mean(norm(dists, dim=2)**2)
        loss_aux += hyperparams['lambda_knn'] * loss_knn
        
        loss_g += hyperparams['lambda_center'] * loss_center + hyperparams['lambda_knn'] * loss_knn

    # 6. Backpropagation
    phi = phi - hyperparams['lr'] * gradient(loss_d)
    theta = theta - hyperparams['lr'] * gradient(loss_g)
    
    return {'loss_d': loss_d, 'loss_g': loss_g, 'loss_aux': loss_aux}

def compute_gradient(output, input):
    # Standard autograd simulation
    return autograd.grad(output, input, grad_outputs=ones_like(output), create_graph=True)[0]

def cosine_similarity(a, b):
    # a: [B, D], b: [B, D]
    dot = sum(a * b, dim=1)
    norm_a = norm(a, dim=1)
    norm_b = norm(b, dim=1)
    return dot / (norm_a * norm_b + 1e-8)

def compute_knn_distances(points, k):
    # points: [N, D]
    # Returns [N, k] distances to k nearest neighbors (excluding self)
    dists = pairwise_distances(points)
    sorted_dists = sort(dists, axis=1)
    return sorted_dists[:, 1:k+1] # Skip self (index 0)
```

**Edge Cases and Pitfalls:**
*   **Mode Collapse:** The generator may produce a limited variety of outputs. R1 regularization [S3] and multi-scale discriminators [S2] help mitigate this [G].
*   **Training Instability:** The adversarial game can oscillate. Using non-saturating losses (softplus) instead of log-sigmoid [S3] helps stability [G].
*   **Test-Time Complexity:** The discriminator must be explicitly removed during inference to avoid latency overhead [S2].
*   **Precision:** R1 regularization requires computing gradients of the discriminator output with respect to the input image, which can be memory-intensive [S3].

## Subtopics

### [Lighting Prediction Network Training](19342-lighting-prediction-network-training.md)
A training strategy for predicting lighting conditions in street scenes that addresses depth rendering ambiguity and encourages photorealism through adversarial supervision. It distinguishes itself from standard differentiable rendering pipelines by combining a multi-term hybrid loss (including sky regression, reconstruction, and regularization) with a PatchGAN discriminator, trained in a two-stage process (pre-training followed by joint adversarial training) to stabilize convergence.

## Operating characteristics
*   **Time Complexity:** Training involves alternating optimization of generator and discriminator networks [S1, S2]. The discriminator adds computational overhead during training but is removed at test time [S2].
*   **Memory Complexity:** Requires memory for both generator and discriminator weights. R1 regularization requires storing gradients for the discriminator input [S3].
*   **Measured Performance:** [S3] reports rendering times on RTX A6000 GPU: 2.7ms at 256x256 and 3.0ms at 512x512 for GSGAN, comparable to other 3D GANs like EG3D (4.80ms/15.5ms) [S3].
*   **Strengths:** Produces sharper, more photorealistic textures and reduces blurriness associated with L1/L2 losses [S1, S2]. Improves generalization on unseen inputs [S2].
*   **Limitations:** Prone to instability during training. Requires careful tuning of hyperparameters (e.g., $\lambda$ for R1, $\lambda_{pose}$) [S3]. Multi-scale discriminators increase training time [S2].
*   **When to Use:** Suitable for generative tasks where ground truth is abundant and photorealism is prioritized over training speed [G].
*   **When Not to Use:** When inference latency is strictly constrained and the discriminator cannot be removed (though it usually can be [S2]), or when training resources are limited due to the dual-network overhead [G].

## Background
Adversarial training in the context of volume rendering and neural graphics originates from the application of Generative Adversarial Networks (GANs) to 3D synthesis [S1, S2, S3]. Early works applied GANs to super-resolution of volumetric data [S1]. Later, it was integrated into point-based synthesizers (CE-NPBG) to handle insufficient point cloud information and improve generalization [S2]. More recently, it has been applied to 3D Gaussian Splatting (GSGAN) to regularize the position and scale of Gaussians using hierarchical structures and contrastive pose learning [S3]. The method builds on the foundational GAN theory by Goodfellow et al. [S1].

## Sources
[S1] Volumetric Isosurface Rendering with Deep Learning-Based Super ..., https://ieeexplore.ieee.org/abstract/document/8918030, fetched 2026-10-31
[S2] CE-NPBG: Connectivity Enhanced Neural Point-Based Graphics for Novel View Synthesis in Autonomous Driving Scenes, https://doi.org/10.1109/cvprw67362.2025.00240, fetched 2026-10-29
[S3] GSGAN: Adversarial Learning for Hierarchical Generation of 3D Gaussian Splats, https://doi.org/10.52202/079017-2171, fetched 2026-10-29
