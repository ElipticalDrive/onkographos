# Adversarial Training (GAN)

Also called: Discriminator Training, GAN Loss, Joint Adversarial-Rasterization Training, LSGAN Adversarial Training

## Overview
Adversarial Training integrates a discriminator network into the optimization loop of a generative scene representation (such as a point-based synthesizer or 3D Gaussian splatting model) to produce realistic outputs with fewer artifacts [S2]. Unlike standard differentiable rendering pipelines that rely solely on pixel-wise reconstruction losses, this method treats the scene generator as a GAN generator and the discriminator as a critic, creating a minimax game that improves generalization on unseen inputs [S2]. It distinguishes itself from pure reconstruction-based training by explicitly modeling the distribution of real images [S1, S2].

## How it works
**Inputs and Outputs:**
*   **Generator ($G$):** The scene representation network (e.g., point-based synthesizer $R_\theta$ or 3D Gaussian parameterization network) [S2, S3]. Input: latent code $z$ (optional), camera pose $\theta$, and viewing direction. Output: rendered image $I_{gen} = G(z, \theta)$ [S1, S2, S3].
*   **Discriminator ($D$):** A convolutional neural network (often multi-scale) [S2]. Input: image (real or generated). Output: scalar score indicating probability of being real [S1].
*   **Ground Truth:** Real images $I_{gt}$ from the training dataset [S2].

**Data Structures:**
*   **Discriminator Architecture:** Typically a multi-scale discriminator with $N_s$ branches, each processing the image at a different resolution [S2].
*   **Pose Encoder:** An MLP that maps camera parameters $\theta$ to a pose embedding $p_\theta$ [S3].
*   **Discriminator Pose Branch:** A sub-network $d_p$ that estimates a pose embedding $p_I$ from an input image [S3].

**Numbered Steps:**
1.  **Initialize:** Initialize generator parameters $\theta$ and discriminator parameters $\phi$ [G]. If using contrastive pose learning, initialize the pose encoder and discriminator pose branch [G].
2.  **Sample Data:** Sample a batch of ground truth images $I_{gt}$ and corresponding camera poses $\theta$ [G]. Sample latent codes $z$ from prior $P_z$ if applicable [S3].
3.  **Generate:** Render fake images $I_{gen} = G(z, \theta)$ using the current generator [S1, S2, S3].
4.  **Discriminator Update:**
    *   Compute discriminator scores for real images $D(I_{gt})$ and fake images $D(I_{gen})$ [S1, S2].
    *   Compute adversarial loss $L_{adv}$ for the discriminator [S2, S3].
    *   If using contrastive pose learning, compute pose embeddings $p_I = d_p(I_{gt})$ and $p_\theta$ from $\theta$ [S3]. Compute pose loss $L_{pose}$ using real data [S3].
    *   Update $\phi$ to minimize $L_{adv}$ and $L_{pose}$ (for real data) [S3].
5.  **Generator Update:**
    *   Compute discriminator scores for fake images $D(I_{gen})$ [S1, S2].
    *   Compute adversarial loss $L_{adv}$ for the generator [S1, S3].
    *   If using contrastive pose learning, compute pose loss $L_{pose}$ using fake data to encourage consistency between generated image pose and camera pose [S3].
    *   If using 3D Gaussian regularization, compute position regularization losses $L_{center}$ and $L_{knn}$ based on the generated Gaussian parameters [S3].
    *   Update $\theta$ to minimize the total loss $L = L_{adv} + \lambda_{pose} L_{pose} + \lambda_{center} L_{center} + \lambda_{knn} L_{knn}$ [S3].
6.  **Test Time:** Remove the discriminator $D$ and pose branches to avoid adding extra complexity [S2]. Use only the generator $G$ for inference [S2].

**Formulas:**

*   **Discriminator Loss (LSGAN variant):**
    $$ L_{adv}^\phi = \sum_{i=1}^{N_s} \left[ \sum_{t=1}^{T} D_\phi(R_\theta(S_t^{(i)}))^2 + (D_\phi(I_{gt}^{(i)}) - 1)^2 \right] $$
    Where $N_s$ is the number of discriminator scales, $I_{gt}^{(i)}$ is the scale-adjusted ground-truth image, and $S_t^{(i)}$ is the rasterized raw image at resolution level $t$ and scale $i$ [S2].

*   **Discriminator Loss (Standard Log-Loss variant):**
    $$ L_{GAN,D} = - \log(D(x)) - \log(1 - D(G(z))) $$
    Where $x$ is real data, $G(z)$ is generated data, and $D(\cdot)$ is the discriminator score [S1].

*   **Generator Adversarial Loss (Non-saturating with R1 Regularization):**
    $$ L_{adv} = \mathbb{E}_{z \sim P_z, \theta \sim P_\theta} [f(d(g(z, \theta)))] + \mathbb{E}_{I_r \sim P_{I_r}} [f(-d(I_r)) + \lambda \|\nabla_{I_r} d(I_r)\|^2] $$
    Where $f(t) = -\log(1 + \exp(-t))$ is the softplus function, $d(\cdot)$ is the discriminator, and $\lambda$ is the R1 regularization strength [S3].

*   **Generator Loss (Simple):**
    $$ L_{GAN,G} = - \log(D(G(z))) $$
    [S1].

*   **Contrastive Pose Loss:**
    $$ L_{pose} = -\log \left( \frac{\exp(\text{sim}(p_I, p_\theta^+) / \tau)}{\sum_{b=1}^{B} \exp(\text{sim}(p_I, p_\theta^{(b)}) / \tau)} \right) $$
    Where $\text{sim}(\cdot, \cdot)$ is cosine similarity, $\tau$ is temperature, $B$ is batch size, and $p_\theta^+$ is the positive sample corresponding to $p_I$ [S3].

*   **3D Gaussian Position Regularization:**
    $$ L_{center} = \frac{1}{N} \sum_{j=1}^{N} \|\mu_{A,j}^0\|^2 $$
    $$ L_{knn} = \frac{1}{NK} \sum_{j=1}^{N} \sum_{k=1}^{K} \|\mu_{A,j}^0 - \text{KNN}(\mu_{A,j}^0, k)\|^2 $$
    Where $\mu_{A,j}^0$ is the position of the $j$-th anchor Gaussian at the coarsest level, and $\text{KNN}(\cdot, k)$ returns the position of the $k$-th nearest neighbor [S3].

*   **Total Generator Loss:**
    $$ L = L_{adv} + \lambda_{pose} L_{pose} + \lambda_{center} L_{center} + \lambda_{knn} L_{knn} $$
    [S3].

**Parameters:**
*   $N_s$: Total number of discriminator scales. Typical value: 5 [S2].
*   $\lambda$: R1 regularization strength [S3].
*   $\tau$: Temperature scaling parameter in contrastive loss [S3].
*   $K$: Number of nearest neighbors for $L_{knn}$ [S3].
*   $\lambda_{pose}, \lambda_{center}, \lambda_{knn}$: Strengths of pose, center, and KNN regularization losses [S3].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import random
import math

def sample_latent(dim):
    return [random.gauss(0, 1) for _ in range(dim)]

def compute_gradient(output, input):
    # Computes the gradient of output with respect to input
    return gradient(output, input)

def cosine_similarity(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    return dot / (norm_a * norm_b)

def knn_search(points, k):
    n = len(points)
    neighbors = []
    for i in range(n):
        dists = []
        for j in range(n):
            if i != j:
                dists.append(math.sqrt(sum((p1 - p2)**2 for p1, p2 in zip(points[i], points[j]))))
        dists.sort()
        neighbors.append(dists[:k])
    return neighbors

def train_adversarial_scene_representation(generator, discriminator, pose_encoder, 
                                         discriminator_pose_branch, optimizer_G, 
                                         optimizer_D, dataset, config):
    """
    Joint adversarial training loop for scene representation.
    
    Args:
        generator: Scene representation network (G).
        discriminator: Multi-scale discriminator (D).
        pose_encoder: MLP encoding camera parameters to pose embedding.
        discriminator_pose_branch: MLP estimating pose embedding from image.
        optimizer_G: Optimizer for generator parameters theta.
        optimizer_D: Optimizer for discriminator parameters phi.
        dataset: Iterable yielding (image_gt, camera_pose_theta).
        config: Configuration dictionary containing lambda weights and Ns.
    """
    lambda_pose = config.get('lambda_pose', 0.1)
    lambda_center = config.get('lambda_center', 0.0)
    lambda_knn = config.get('lambda_knn', 0.0)
    lambda_r1 = config.get('lambda_r1', 10.0)
    tau = config.get('tau', 0.07)
    Ns = config.get('Ns', 5)
    K = config.get('K', 5)
    latent_dim = config.get('latent_dim', 128)
    
    def softplus(t):
        return -math.log(1 + math.exp(-t))

    for batch in dataset:
        I_gt, theta = batch
        
        # 1. Generator Forward Pass
        z = sample_latent(latent_dim)
        I_gen = generator(z, theta)
        
        # 2. Discriminator Forward Pass
        D_real = discriminator(I_gt)
        D_fake = discriminator(I_gen.detach())
        
        # 3. Discriminator Loss Calculation (LSGAN + R1)
        loss_adv_D = 0.0
        for i in range(Ns):
            D_real_i = D_real[i] if isinstance(D_real, list) else D_real
            D_fake_i = D_fake[i] if isinstance(D_fake, list) else D_fake
            loss_adv_D += (D_fake_i ** 2) + ((D_real_i - 1) ** 2)
            
        # R1 regularization: lambda * || grad D(I_gt) ||^2
        grad_real = compute_gradient(D_real, I_gt)
        r1_reg = lambda_r1 * sum(g ** 2 for g in grad_real)
        loss_D = loss_adv_D + r1_reg
        
        # Contrastive Pose Loss for Discriminator
        if lambda_pose > 0:
            p_I_gt = discriminator_pose_branch(I_gt)
            p_theta_gt = pose_encoder(theta)
            sim_pos = cosine_similarity(p_I_gt, p_theta_gt)
            sims_neg = [cosine_similarity(p_I_gt, pose_encoder(theta_b)) for b, theta_b in enumerate(theta) if b != 0]
            exp_pos = math.exp(sim_pos / tau)
            exp_negs = sum(math.exp(s / tau) for s in sims_neg)
            loss_pose_D = -math.log(exp_pos / (exp_pos + exp_negs))
            loss_D += lambda_pose * loss_pose_D

        optimizer_D.zero_grad()
        loss_D.backward()
        optimizer_D.step()
        
        # 4. Generator Loss Calculation
        D_fake_gen = discriminator(I_gen)
        
        # Adversarial Loss for Generator (Non-saturating)
        loss_adv_G = sum(softplus(d) for d in D_fake_gen) / len(D_fake_gen)
        
        # Contrastive Pose Loss for Generator
        if lambda_pose > 0:
            p_I_gen = discriminator_pose_branch(I_gen)
            p_theta_gen = pose_encoder(theta)
            sim_pos_gen = cosine_similarity(p_I_gen, p_theta_gen)
            loss_pose_G = -math.log(math.exp(sim_pos_gen / tau) / (math.exp(sim_pos_gen / tau) + exp_negs))
            loss_G = loss_adv_G + lambda_pose * loss_pose_G
        else:
            loss_G = loss_adv_G
            
        # 3D Gaussian Position Regularization
        if lambda_center > 0 or lambda_knn > 0:
            mu_A_0 = generator.get_coarsest_anchor_positions()
            
            if lambda_center > 0:
                loss_center = sum(sum(m ** 2 for m in mu) for mu in mu_A_0) / len(mu_A_0)
                loss_G += lambda_center * loss_center
                
            if lambda_knn > 0:
                k_nearest = knn_search(mu_A_0, K)
                loss_knn = 0.0
                count = 0
                for j in range(len(mu_A_0)):
                    for k_dist in k_nearest[j]:
                        loss_knn += k_dist ** 2
                        count += 1
                loss_knn /= count
                loss_G += lambda_knn * loss_knn

        optimizer_G.zero_grad()
        loss_G.backward()
        optimizer_G.step()
```

**Edge Cases and Pitfalls:**
*   **Mode Collapse:** The generator may produce limited varieties of outputs [G]. R1 regularization and multi-scale discriminators help mitigate this [S2, S3].
*   **Training Instability:** GAN training is notoriously unstable [G]. Using LSGAN (Least Squares GAN) loss instead of standard log-loss can provide more stable gradients [S2].
*   **Pose Inconsistency:** Without pose guidance, the generator might produce images that look realistic but do not match the requested camera pose [G]. The contrastive pose loss addresses this [S3].
*   **Test-Time Complexity:** The discriminator must be removed at test time to avoid inference overhead [S2].

## Subtopics

### [Lighting Prediction Network Training](19342-lighting-prediction-network-training.md)
A training strategy for predicting lighting conditions in street scenes that addresses depth rendering ambiguity and encourages photorealism through adversarial supervision. It distinguishes itself from standard differentiable rendering pipelines by combining a multi-term hybrid loss (including sky regression, reconstruction, and regularization) with a PatchGAN discriminator, trained in a two-stage process (pre-training followed by joint adversarial training) to stabilize convergence.

## Operating characteristics
*   **Time Complexity:** Training is slower than reconstruction-only methods due to the alternating optimization of two networks (generator and discriminator) [S1, S2]. The multi-scale discriminator adds computational overhead proportional to the number of scales $N_s$ [S2].
*   **Memory Complexity:** Requires storing gradients for both networks [G]. The multi-scale discriminator increases training memory usage [G].
*   **Performance:** Produces sharper images with fewer artifacts and better generalization on unseen inputs compared to L1/L2-only training [S2]. Used in super-resolution tasks [S1].
*   **Strengths:** Handles high-frequency details better; reduces blurriness; improves generalization [S2].
*   **Limitations:** Harder to tune (hyperparameters for loss weights, discriminator architecture); prone to instability; requires careful balancing of adversarial and reconstruction losses [G].
*   **When to use:** When photorealism and high-frequency detail are critical, and reconstruction loss alone yields blurry results [G].
*   **When not to use:** When training stability is paramount, or when computational resources are severely limited [G].

## Background
Adversarial training in the context of volume rendering and neural graphics originates from the broader field of Generative Adversarial Networks (GANs) introduced by Goodfellow et al. [S1]. In neural rendering, it was adopted to improve the visual quality of synthesized views, particularly in point-based graphics [S2] and 3D Gaussian splatting [S3]. The integration of discriminators helps the generator learn the distribution of real images, leading to more realistic outputs [S2]. Specific applications include super-resolution of volumetric data [S1], novel view synthesis in autonomous driving scenes [S2], and hierarchical generation of 3D Gaussians [S3].

## Sources
[S1] Volumetric Isosurface Rendering with Deep Learning-Based Super ..., https://ieeexplore.ieee.org/abstract/document/8918030, fetched 2026-10-31
[S2] CE-NPBG: Connectivity Enhanced Neural Point-Based Graphics for Novel View Synthesis in Autonomous Driving Scenes, https://doi.org/10.1109/cvprw67362.2025.00240, fetched 2026-10-29
[S3] GSGAN: Adversarial Learning for Hierarchical Generation of 3D Gaussian Splats, https://doi.org/10.52202/079017-2171, fetched 2026-10-29
