# StyleGAN2 Training Configuration

Also called: 2D Noise Removal, GAN Training Configuration, GSN Training Configuration, Generative Network Training Setup, StyleGAN2 Training Setup

## Overview
This configuration specifies the training protocol for 3D-aware radiance field synthesis based on the StyleGAN2 framework [S1, S2]. It utilizes equalized learning rates, mixed-precision training, exponential moving average (EMA) of generator weights, and R1 regularization to stabilize adversarial training in a volumetric setting [S1, S2]. A key modification removes per-pixel 2D noise injection to preserve 3D geometric consistency across camera viewpoints [S3, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Real images $\mathbf{I}$, camera poses $\mathbf{P}$, and latent codes $\mathbf{z}$ sampled from a standard Gaussian distribution [S2][S3, unofficial].
*   **Outputs:** Generated images $\hat{\mathbf{I}}$ and discriminator scores [S1, S2].

**Data Structures:**
*   **Generator ($G$):** Maps latent codes $\mathbf{w}$ to radiance field parameters (density $\sigma$, color $\mathbf{c}$) and renders images via the volume rendering integral [S1][S3, unofficial].
*   **Discriminator ($D$):** Maps rendered images to scalar realism scores [S1].
*   **Mapping Network:** A separate MLP transforming $\mathbf{z}$ to intermediate latent space $\mathbf{w}$, trained with a learning rate $100\times$ lower than the main network [S2].

**Numbered Steps:**
1.  **Equalized Learning Rates:** Scale the gradients or weights of all trainable parameters in the generator and discriminator to ensure uniform learning dynamics across layers [S1, S2].
2.  **Minibatch Standard Deviation:** Append a minibatch standard deviation layer to the end of the discriminator. This computes the standard deviation of features across the batch dimension and concatenates it as an additional channel, allowing the discriminator to detect global artifacts [S1].
3.  **Exponential Moving Average (EMA):** Maintain a shadow copy of the generator weights $\theta_{\text{ema}}$ updated as:
    $$ \theta_{\text{ema}} \leftarrow \alpha \theta_{\text{ema}} + (1 - \alpha) \theta $$
    where $\alpha = 0.999$ [S1, S2]. Use $\theta_{\text{ema}}$ for inference and evaluation [S1, S2].
4.  **Mixed Precision:** Perform forward and backward passes using FP16 to reduce memory usage and accelerate training [S1]. Some implementations apply mixed precision only to the generator to maintain training stability [S2].
5.  **Noise Injection Removal:** Do **not** inject per-pixel 2D noise into the generator's feature maps. Standard StyleGAN2 uses noise to model stochastic variations (e.g., hair), but this noise is 2D and does not transform consistently with camera motion, breaking 3D consistency [S3, unofficial].
6.  **No Path Regularization or Style-Mixing:** Disable path length regularization and style-mixing techniques used in original StyleGAN2, as they are not required or are handled differently in the 3D-aware context [S1].
7.  **R1 Regularization:** Apply R1 gradient penalty to the discriminator to enforce smoothness. To save compute, apply this penalty only once every $k$ minibatches (lazy regularization) [S1, S2].
8.  **Data Augmentation:** Apply differentiable augmentations (random translation, color jitter, Cutout) to all inputs fed to the discriminator to prevent overfitting [S2].

**Parameters:**
*   **Optimizer:** RMSprop [S2].
*   **Learning Rate:** $0.002$ for generator and discriminator [S2].
*   **Mapping Network LR:** $100\times$ lower than the main network ($0.00002$) [S2].
*   **R1 Regularization Strength ($\lambda_{R1}$):** $1.0$ in VoxGRAF [S1]; $0.01$ in GSN [S2].
*   **R1 Frequency:** Every 4 minibatches in VoxGRAF [S1]; every 16 iterations in GSN [S2].
*   **Reconstruction Loss Weight ($\lambda_{\text{Recon}}$):** $1000$ (if used alongside adversarial loss) [S2].
*   **EMA Decay:** $0.999$ [S2].
*   **RMSprop Parameters:** $\alpha = 0.99$, $\epsilon = 10^{-8}$ [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class Generator:
    def forward(self, w, poses):
        # Maps latent codes w and camera poses to rendered images
        # Uses equalized learning rates and no 2D noise injection [S1][S3, unofficial]
        return rendered_images

class Discriminator:
    def __init__(self):
        # Includes minibatch standard deviation layer at the end [S1]
        pass
    def forward(self, images):
        return scores

class MappingNetwork:
    def forward(self, z):
        # Maps standard Gaussian z to intermediate latent space w
        # Uses 100x lower learning rate [S2]
        return w

class RMSpropOptimizer:
    def __init__(self, params, lr=0.002, alpha=0.99, eps=1e-8):
        self.params = list(params)
        self.lr = lr
        self.alpha = alpha
        self.eps = eps
        self.state = {p: {'ms': [0.0] * len(p)} for p in self.params}
        self.step_count = {p: 0 for p in self.params}

    def step(self):
        for p in self.params:
            ms = self.state[p]['ms']
            for i, (grad_val, old_ms) in enumerate(zip(p.grad, ms)):
                new_ms = old_ms * self.alpha + grad_val ** 2 * (1 - self.alpha)
                ms[i] = new_ms
            bias_correction = 1 - self.alpha ** (self.step_count[p] + 1)
            self.step_count[p] += 1
            denom = [math.sqrt(m) / math.sqrt(bias_correction) + self.eps for m in ms]
            for i, param_val in enumerate(p.data):
                p.data[i] = param_val - self.lr * p.grad[i] / denom[i]
            p.grad = [0.0] * len(p)

# Initialization
generator = Generator()
discriminator = Discriminator()
mapping_network = MappingNetwork()
optimizer_G = RMSpropOptimizer(generator.parameters(), lr=0.002)
optimizer_D = RMSpropOptimizer(discriminator.parameters(), lr=0.002)
optimizer_M = RMSpropOptimizer(mapping_network.parameters(), lr=0.00002)
ema_decay = 0.999
ema_weights = [list(p.data) for p in generator.parameters()]
r1_frequency = 4  # VoxGRAF [S1] or 16 [S2]
lambda_r1 = 1.0   # VoxGRAF [S1] or 0.01 [S2]
lambda_recon = 1000.0 # GSN [S2]
batch_size = 32
num_iterations = 500000

# Training Loop
for iteration in range(num_iterations):
    # 1. Load batch
    real_images = load_batch(batch_size)
    poses = load_poses(batch_size)

    # 2. Sample latent codes
    z = sample_gaussian(batch_size)
    w = mapping_network(z)

    # 3. Forward Pass Generator
    rendered_images = generator(w, poses)

    # 4. Forward Pass Discriminator
    # Apply differentiable augmentations [S2]
    augmented_real = augment(real_images)
    augmented_rendered = augment(rendered_images)

    score_real = discriminator(augmented_real)
    score_fake = discriminator(augmented_rendered.detach())

    # 5. Compute Losses
    loss_D_adv = -mean(score_real) + mean(score_fake)
    loss_G_adv = -mean(score_fake)

    loss_recon = mean((rendered_images - real_images) ** 2)

    # R1 Regularization (Lazy: every k steps) [S1, S2]
    if iteration % r1_frequency == 0:
        augmented_real.requires_grad = True
        score_real_reg = discriminator(augmented_real)
        grad_real = compute_gradient(score_real_reg, augmented_real)
        r1_penalty = mean(grad_real ** 2)
        loss_r1 = r1_penalty * lambda_r1
    else:
        loss_r1 = 0.0

    loss_D = loss_D_adv + loss_r1
    loss_G = loss_G_adv + lambda_recon * loss_recon

    # 6. Backward Pass
    optimizer_D.step()
    optimizer_G.step()
    optimizer_M.step()

    # 7. Update EMA Weights [S1, S2]
    for p_ema, p in zip(ema_weights, generator.parameters()):
        for i in range(len(p_ema)):
            p_ema[i] = ema_decay * p_ema[i] + (1 - ema_decay) * p.data[i]
```

**Edge Cases and Pitfalls:**
*   **Small Datasets:** For small datasets like AFHQ, finetune a generator pretrained on FFHQ. Use specific resolution parameters ($R_I=128, R_G=32$) before pruning the representation [S1].
*   **3D Consistency:** Injecting per-pixel noise increases modeling capability for stochastic variation (e.g., hairs) but exists only in the image plane, causing inconsistency when the camera moves [S3, unofficial]. Removing it is the default solution for 3D consistency [S3, unofficial].
*   **Numerical Stability:** As per the parent method, clamp $\sigma_i \delta_i$ to prevent underflow/overflow in transmittance calculations [G].

## Subtopics

### [Conditional Discriminator with Skip Connections for Progressive Growing](12991-conditional-discriminator-with-skip-connections-for-progress.md)
A conditional discriminator based on StyleGAN2 that uses skip connections for progressive growing. It integrates conditional inputs and adds a downsampled version of the input image to the input of each layer. It differs from alternative progressive methods like Progressive Up-sampling by requiring linear fading of newly added layers rather than inserting upsample operations.

### Efficient Path Length Regularization
A regularizer encouraging orthogonality between latent space W and output space Y to facilitate inversion, applied only up to the three orthogonal planes to reduce cost [S4]. It computes the path length penalty up to the three orthogonal planes, leaving the triplanar decoder unregularized [S4]. Applying path length regularization on the full backbone is prohibitively expensive due to double differentiation requirements [S4]. This compromise provides desired benefits without significant added computational cost because the triplanar decoder is the main bottleneck [S4].

## Operating characteristics
*   **Time Complexity:** Training is computationally intensive. 64×64 models trained for 500k iterations take approximately 4 days on two NVIDIA A100 GPUs (40GB each) [S2].
*   **Memory Complexity:** Mixed precision training is applied to the generator to reduce memory cost [S2]. R1 regularization is applied lazily (every 4 or 16 steps) to reduce computational cost and overall memory usage [S1, S2].
*   **Performance:** StyleNeRF achieves high quality and 3D consistency at 256² resolution [S3, unofficial].
*   **Strengths:** Improved 3D consistency by removing 2D noise [S3, unofficial]; stable training via equalized learning rates and EMA [S1, S2]; efficient regularization [S1, S4].
*   **Limitations:** Removal of noise injection trades off modeling capability for stochastic variations [S3, unofficial]; full path length regularization is too expensive [S4].
*   **When to Use:** When training 3D-aware generative models where geometric consistency across viewpoints is critical [S3, unofficial].
*   **When Not to Use:** When stochastic, non-geometric details (like hair texture) are the primary focus and 3D consistency is less important [S3, unofficial].

## Background
This configuration adapts the StyleGAN2 training protocol for 3D-aware radiance field synthesis [S1, S2]. StyleNeRF specifically addressed the issue of 2D noise injection breaking 3D consistency [S3, unofficial]. VoxGRAF adopted the equalized learning rates and R1 regularization strategies for sparse voxel grids [S1]. The Efficient Path Length Regularization variant was proposed to facilitate latent space inversion in 3D radiance fields [S4].

## Sources
[S1] VoxGRAF: Fast 3D-Aware Image Synthesis with Sparse Voxel Grids, https://doi.org/10.52202/068431-2464, fetched 2026-10-26
[S2] Unconstrained Scene Generation with Locally Conditioned Radiance Fields, https://doi.org/10.1109/iccv48922.2021.01404, fetched 2026-10-26
[S3] StyleNeRF: A Style-based 3D-Aware Generator for High-resolution Image Synthesis, https://doi.org/10.48550/arxiv.2110.08985, fetched 2026-10-26 (unofficial)
[S4] Shape, Pose, and Appearance from a Single Image via Bootstrapped Radiance Field Inversion, https://doi.org/10.1109/cvpr52729.2023.00427, fetched 2026-10-26
