# StyleGAN2 Training Configuration

Also called: 2D Noise Removal, GAN Training Configuration, GSN Training Configuration, Generative Network Training Setup, StyleGAN2 Training Setup

## Overview
This configuration defines the training protocol for StyleGAN2-based generative models, adapted for 3D-aware synthesis and radiance-field optimization [S1, S2]. It stabilizes adversarial training at high resolutions by combining equalized learning rates, a minibatch standard deviation layer in the discriminator, exponential moving averages of generator weights, and lazy R1 regularization [S1, S2]. It distinguishes itself from standard NeRF training loops by explicitly excluding path regularization and style-mixing, and by removing per-pixel 2D noise injection to preserve 3D consistency across camera viewpoints [S1][S3, unofficial].

## How it works
**Inputs and Outputs**
- **Inputs:** Training dataset (images), optional initial generator weights for fine-tuning, and hyperparameters (learning rates, regularization strengths, batch size) [S1, S2].
- **Outputs:** Trained generator weights (using the EMA version) and trained discriminator weights [S1, S2].

**Data Structures**
- **Generator ($G$):** Maps a latent code $\mathbf{w}$ to an image and contains a mapping network and a synthesis network [S1, S2].
- **Discriminator ($D$):** Maps an image to a scalar real/fake score and ends with a minibatch standard deviation layer [S1].
- **Optimizer State:** Maintains RMSprop second-moment estimates for the generator and discriminator [S2].

**Parameters**
- **Optimizer:** RMSprop [S2].
- **Learning Rate ($lr$):** 0.002 for $G$ and $D$ [S2].
- **Mapping Network LR:** $0.002 / 100 = 0.00002$ [S2].
- **RMSprop $\alpha$:** 0.99 [S2].
- **RMSprop $\epsilon$:** $10^{-8}$ [S2].
- **EMA Decay:** 0.999 [S2].
- **R1 Regularization Strength ($\lambda_{R1}$ or $\gamma$):** 1.0 [S1] or 0.01 [S2]. (Sources disagree on the magnitude; [S1] specifies $\gamma=1$ for StyleNeRF, while [S2] specifies $\lambda_{R1}=0.01$ for GSN.)
- **R1 Regularization Frequency:** Every 4 minibatches [S1] or every 16 iterations [S2]. (Sources disagree on the frequency; [S1] states 4 minibatches, while [S2] states 16 iterations.)
- **Reconstruction Loss Weight ($\lambda_{Recon}$):** 1000 [S2].
- **Truncation $\psi$:** 0.7 (for sampling/evaluation) [S1].
- **Resolution:** 64×64 (for GSN baseline) [S2].
- **Batch Size:** 32 [S2].
- **Iterations:** 500k [S2].

**Steps**
1. **Equalized Learning Rates:** Scale the gradients or weights of all trainable parameters in $G$ and $D$ by a factor equal to the inverse of the square root of the number of parameters in the layer, or use a pre-computed scale factor per layer to ensure uniform learning speed across layers [S1, S2].
2. **Discriminator Architecture:** Append a minibatch standard deviation layer to the end of the discriminator [S1]. This layer computes the standard deviation of features across the batch dimension and concatenates it as an additional channel to the input of the final convolutional layer [G].
3. **Data Augmentation:** Apply differentiable data augmentations to all discriminator inputs [S2]. This includes random translation, color jitter, and Cutout [S2].
4. **Optimization Loop:**
    a. Sample a minibatch of images $\mathbf{I}_{gt}$ and latent codes $\mathbf{w}$ [G].
    b. Generate fake images $\mathbf{I}_{fake} = G(\mathbf{w})$ [G].
    c. Compute discriminator scores $D(\mathbf{I}_{gt})$ and $D(\mathbf{I}_{fake})$ [G].
    d. Compute adversarial loss for $D$ and $G$ [G].
    e. **R1 Regularization:** If the current iteration is a multiple of the R1 frequency (4 [S1] or 16 [S2]), compute the R1 gradient penalty.
       - Calculate $\nabla_{\mathbf{I}} D(\mathbf{I})$ for real images $\mathbf{I}_{gt}$ [G].
       - Compute penalty: $\lambda_{R1} \cdot \frac{1}{2} \|\nabla_{\mathbf{I}} D(\mathbf{I}_{gt})\|^2$ [G].
       - Add penalty to discriminator loss.
    f. Update $G$ and $D$ using RMSprop [S2].
5. **Exponential Moving Average (EMA):** After each update, update the generator's EMA weights $\mathbf{w}_{ema}$:
   $$ \mathbf{w}_{ema} \leftarrow \text{decay} \cdot \mathbf{w}_{ema} + (1 - \text{decay}) \cdot \mathbf{w}_{new} $$
   where decay is 0.999 [S2].
6. **Noise Injection (Modification):** Do **not** inject per-pixel 2D noise into the generator layers [S3, unofficial]. Standard StyleGAN2/3 methods inject noise to model stochastic variations (e.g., hair), but this breaks 3D consistency as the noise does not transform with the camera [S3, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Hyperparameters
lr_g = 0.002
lr_d = 0.002
lr_mapping = 0.00002
alpha_rmsprop = 0.99
eps_rmsprop = 1e-8
ema_decay = 0.999
r1_lambda = 0.01  # Or 1.0 depending on specific variant [S1, S2]
r1_freq = 16      # Or 4 depending on specific variant [S1, S2]
batch_size = 32

# Initialization
# RMSprop second-moment estimates (standard tensor operation) [G]
v_g = {k: zeros_like(p) for k, p in G.named_parameters()}
v_d = {k: zeros_like(p) for k, p in D.named_parameters()}
v_map = {k: zeros_like(p) for k, p in mapping_network.named_parameters()}

ema_weights = {k: p.clone() for k, p in G.named_parameters()}

for iteration in range(500000):
    # 1. Sample data
    images_gt = sample_dataset(batch_size)
    latent_codes = sample_latent(batch_size)

    # 2. Data Augmentation for Discriminator
    images_gt_aug = apply_augmentations(images_gt)  # Random translation, color jitter, Cutout [S2]

    # 3. Forward Pass
    images_fake = G(latent_codes)

    # 4. Discriminator Loss
    scores_real = D(images_gt_aug)
    scores_fake = D(images_fake.detach())
    loss_d = -mean(scores_real) + mean(scores_fake)

    # 5. R1 Regularization (Lazy)
    if iteration % r1_freq == 0:
        images_gt_aug.requires_grad = True
        scores_real_reg = D(images_gt_aug)
        grad_real = compute_gradient(scores_real_reg.sum(), images_gt_aug)
        r1_penalty = r1_lambda * 0.5 * grad_real.pow(2).view(grad_real.size(0), -1).mean().sum()
        loss_d += r1_penalty
        images_gt_aug.requires_grad = False

    # 6. Update Discriminator
    zero_grad(D)
    loss_d.backward()
    for name, param in D.named_parameters():
        v_d[name] = alpha_rmsprop * v_d[name] + (1 - alpha_rmsprop) * param.grad ** 2
        param.data -= lr_d * param.grad / (sqrt(v_d[name]) + eps_rmsprop)

    # 7. Generator Loss
    scores_fake_gen = D(images_fake)
    loss_g = -mean(scores_fake_gen)

    # 8. Update Generator
    zero_grad(G)
    loss_g.backward()
    for name, param in G.named_parameters():
        v_g[name] = alpha_rmsprop * v_g[name] + (1 - alpha_rmsprop) * param.grad ** 2
        param.data -= lr_g * param.grad / (sqrt(v_g[name]) + eps_rmsprop)

    # 9. Update EMA Weights
    for name, param_new in G.named_parameters():
        ema_weights[name].mul_(ema_decay).add_(param_new, alpha=1 - ema_decay)
```
*(Note: `zeros_like`, `clone`, `named_parameters`, `compute_gradient`, `mean`, `sqrt`, `mul_`, `add_` are standard tensor operations [G]. `sample_dataset`, `sample_latent`, `apply_augmentations`, `zero_grad` are standard training loop helpers [G].)*

**Edge Cases and Pitfalls**
- **Small Datasets:** For small datasets like AFHQ, fine-tuning a generator pretrained on FFHQ is required [S1]. Use $R_I=128$ and $R_G=32$ (before pruning) [S1].
- **Mixed Precision:** Apply mixed precision to the generator for speed and memory reduction [S1, S2]. Do **not** apply mixed precision to the discriminator if training stability decreases, as noted in [S2].
- **3D Consistency:** Injecting 2D noise causes inconsistency when the camera moves [S3, unofficial]. Remove it to preserve 3D consistency [S3, unofficial].
- **Path Regularization:** Do not use path regularization or style-mixing [S1].

## Subtopics

### [Conditional Discriminator with Skip Connections for Progressive Growing](12991-conditional-discriminator-with-skip-connections-for-progress.md)
This method implements the discriminator architecture for StyleGAN2-based training, adapted for conditional generation and progressive growing. It stabilizes adversarial training at high resolutions by integrating a skip connection architecture that adds a downsampled version of the input image to each layer's input. It distinguishes itself from standard discriminators by explicitly conditioning on semantic inputs and using this skip pattern to facilitate the gradual introduction of high-resolution layers during training.

### Efficient Path Length Regularization
A regularizer encouraging orthogonality between latent space W and output space Y to facilitate inversion, applied only up to the three orthogonal planes to reduce cost [S4]. It computes the path length penalty up to the three orthogonal planes, leaving the triplanar decoder unregularized [S4]. Applying path length regularization on the full backbone is prohibitively expensive due to double differentiation requirements [S4]. This compromise provides desired benefits without significant added computational cost because the triplanar decoder is the main bottleneck [S4].

## Operating characteristics
- **Time Complexity:** Training 64×64 models takes approximately 4 days on two NVIDIA A100 GPUs (40GB each) for 500k iterations with batch size 32 [S2].
- **Memory Complexity:** Mixed precision is applied to the generator to reduce memory cost and training time [S2]. R1 regularization is applied lazily (every 4 or 16 iterations) to reduce computational cost and overall memory usage [S1, S2].
- **Scaling:** The method scales to high resolutions via progressive growing (implied by the skip-connection subtopic) and equalized learning rates [S1, S2].
- **Strengths:** Stabilizes training at high resolutions; preserves 3D consistency by removing 2D noise; efficient via lazy R1 and mixed precision [S1, S2][S3, unofficial].
- **Limitations:** Requires careful tuning of R1 frequency and strength; small datasets require pretraining/fine-tuning; mixed precision may destabilize the discriminator [S1, S2].
- **When to use:** When training StyleGAN2-based 3D-aware generators (e.g., StyleNeRF, VoxGRAF) where 3D consistency is critical [S1][S3, unofficial].
- **When not to use:** When 2D stochastic variation (e.g., hair texture) is more important than 3D consistency, or when computational resources are extremely limited and lazy R1 cannot be afforded [S3, unofficial].

## Background
Originating from the StyleGAN2 framework [S1, S2], this configuration was adapted for 3D-aware image synthesis and radiance-field optimization by researchers such as Karras et al. (StyleNeRF, VoxGRAF) and others [S1][S3, unofficial]. The removal of 2D noise injection was specifically highlighted in StyleNeRF to preserve 3D consistency [S3, unofficial]. The use of lazy R1 regularization and equalized learning rates are standard practices in modern GAN training [S1, S2]. The efficient path length regularization variant was introduced to facilitate latent space inversion without prohibitive computational cost [S4].

## Sources
[S1] VoxGRAF: Fast 3D-Aware Image Synthesis with Sparse Voxel Grids, https://doi.org/10.52202/068431-2464, fetched 2026-10-26
[S2] Unconstrained Scene Generation with Locally Conditioned Radiance Fields, https://doi.org/10.1109/iccv48922.2021.01404, fetched 2026-10-26
[S3] StyleNeRF: A Style-based 3D-Aware Generator for High-resolution Image Synthesis, https://doi.org/10.48550/arxiv.2110.08985, fetched 2026-10-26 (unofficial)
[S4] Shape, Pose, and Appearance from a Single Image via Bootstrapped Radiance Field Inversion, https://doi.org/10.1109/cvpr52729.2023.00427, fetched 2026-10-26
