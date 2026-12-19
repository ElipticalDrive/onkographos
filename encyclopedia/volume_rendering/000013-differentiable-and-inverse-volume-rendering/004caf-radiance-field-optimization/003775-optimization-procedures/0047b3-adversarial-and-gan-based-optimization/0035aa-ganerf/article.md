# GANeRF

Also called: Adversarial Loss for GANerf, Adversarial NeRF Training, GAN-based NeRF Optimization, GANeRF Adversarial Training Loop, GANeRF

## Overview
GANeRF optimizes a 3D radiance field representation by integrating a 2D adversarial loss into the training loop, where a discriminator evaluates rendered image patches to enforce 3D-consistent photorealism [S1][S2, unofficial]. It distinguishes itself from non-adversarial artifact correction methods like NeRFLiX by using direct backpropagation from a discriminator to the full-resolution NeRF, avoiding the need for multi-scene training or hand-crafted noise simulation models [S1].

## How it works
**Inputs and Outputs:**
- **Inputs:** A set of posed input images capturing a static 3D scene; a base NeRF architecture (e.g., Nerfacto [S1]).
- **Outputs:** An optimized 3D radiance field (NeRF) and optionally refined 2D renderings via a generator [S1].

**Data Structures:**
- **Discriminator:** A 2D patch discriminator that accepts image patches of size $P \times P$ with $C=3$ channels [S2, unofficial]. If the input image resolution $H \times W$ exceeds the discriminator's internal resolution $D_{img}$, the input is unfolded into non-overlapping patches of size $D_{img} \times D_{img}$ [S2, unofficial].
- **Parameters:**
  - `adv_loss_mult`: Multiplier for adversarial loss. Default: 0.0003 [S2, unofficial].
  - `vgg_loss_mult`: Multiplier for VGG perceptual loss. Default: 0.0003 [S2, unofficial].
  - `gp_loss_mult`: Multiplier for gradient penalty loss. Default: 0.2 [S2, unofficial].

**Numbered Steps:**
1. **Initialization:** Initialize the NeRF parameters $\theta_{nerf}$ and the discriminator parameters $\theta_{disc}$ [S2, unofficial].
2. **Forward Pass (NeRF):** Render the scene using the current NeRF parameters to generate predicted RGB images [S2, unofficial].
3. **Patch Extraction:** Extract real patches from ground-truth images and fake patches from the rendered NeRF outputs [S1]. Patches are reshaped to $(B, C, P, P)$ and normalized to $[-1, 1]$ if required by the discriminator [S2, unofficial].
4. **Discriminator Loss:**
   - Compute predictions for real patches: $pred_{real} = D(real\_patches)$ [S2, unofficial].
   - Compute predictions for fake patches: $pred_{fake} = D(fake\_patches)$ [S2, unofficial].
   - Compute discriminator loss $L_{disc}$ using the predictions and a gradient penalty term [S2, unofficial].
5. **Discriminator Update:** Backpropagate $L_{disc}$ to update $\theta_{disc}$ [S2, unofficial].
6. **NeRF Loss:**
   - Compute reconstruction loss (e.g., MSE) between rendered and ground-truth images [S2, unofficial].
   - Compute adversarial loss for the NeRF: $L_{adv} = \text{mean}(\text{softplus}(-pred_{fake}))$ [S2, unofficial].
   - Combine losses: The sources specify the components ($L_{rec}$, $L_{adv}$, $L_{vgg}$) and their multipliers, but do not explicitly state the final combined formula as a single equation [S2, unofficial].
7. **NeRF Update:** Backpropagate $L_{nerf}$ to update $\theta_{nerf}$ [S2, unofficial].
8. **Optional Generator Refinement:** A 2D generator can be conditioned on multi-resolution NeRF renderings and adversarially trained to refine them to match the real distribution [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def softplus(x):
    return math.log(1.0 + math.exp(-abs(x))) + max(x, 0.0)

def mean(tensor):
    return sum(tensor) / len(tensor)

def l1_loss(a, b):
    return sum(abs(a[i] - b[i]) for i in range(len(a))) / len(a)

def rand(n):
    return [random.random() for _ in range(n)]

def autograd_grad(outputs, inputs, create_graph=True):
    # Standard reverse-mode automatic differentiation
    return compute_gradients(outputs, inputs, create_graph=create_graph)

def extract_patches(image_tensor, patch_size):
    B, H, W, C = image_tensor.shape
    H_padded = (H // patch_size) * patch_size
    W_padded = (W // patch_size) * patch_size
    image_tensor = image_tensor[:H_padded, :W_padded, :]
    patches = []
    for i in range(0, H_padded, patch_size):
        for j in range(0, W_padded, patch_size):
            patches.append(image_tensor[i:i+patch_size, j:j+patch_size, :])
    # Reshape to (B, N, C, P, P)
    return torch_like_array(patches)

def normalize(tensor):
    return tensor * 2.0 - 1.0

def ganerf_training_step(batch, nerf_model, discriminator, optimizer_nerf, optimizer_disc, config):
    optimizer_nerf.zero_grad()
    optimizer_disc.zero_grad()

    ray_bundle = generate_rays(batch['cameras'])
    nerf_outputs = nerf_model(ray_bundle)
    fake_rgb = nerf_outputs['rgb']

    real_patches = extract_patches(batch['image'], config.patch_size)
    fake_patches = extract_patches(fake_rgb, config.patch_size)
    
    real_patches = normalize(real_patches)
    fake_patches = normalize(fake_patches)

    pred_real = discriminator(real_patches)
    pred_fake = discriminator(fake_patches)
    
    adv_loss_disc = mean(softplus(-pred_real)) + mean(softplus(pred_fake))
    
    alpha = rand(real_patches.size(0))
    interpolated_patches = [alpha[i] * real_patches[i] + (1 - alpha[i]) * fake_patches[i] for i in range(len(alpha))]
    interpolated_patches.requires_grad_(True)
    pred_interpolated = discriminator(interpolated_patches)
    gradients = autograd_grad([pred_interpolated.sum()], [interpolated_patches], create_graph=True)[0]
    gradient_penalty = mean([(g.view(-1).norm(2) - 1)**2 for g in gradients])
    
    d_loss = adv_loss_disc + config.gp_loss_mult * gradient_penalty
    
    d_loss.backward()
    optimizer_disc.step()
    optimizer_disc.zero_grad()

    rec_loss = l1_loss(fake_rgb, batch['image'])
    adv_loss_nerf = mean(softplus(-pred_fake))
    vgg_loss = compute_vgg_perceptual_loss(fake_rgb, batch['image']) if config.vgg_loss_mult > 0 else 0.0
    
    loss_nerf = rec_loss + config.adv_loss_mult * adv_loss_nerf + config.vgg_loss_mult * vgg_loss
    
    loss_nerf.backward()
    optimizer_nerf.step()
    optimizer_nerf.zero_grad()

    return loss_nerf, d_loss
```

**Edge Cases and Pitfalls:**
- **Precision:** Discriminator inputs must be normalized consistently (e.g., $[-1, 1]$) to match the training distribution [S2, unofficial].
- **Degenerate Input:** If the discriminator is not trained (e.g., `adv_loss_mult == 0`), the adversarial loss term is skipped [S2, unofficial].

## Subtopics

### [Conditional Adversarial Loss](17047-conditional-adversarial-loss.md)
Conditional Adversarial Loss is a regularization term used in differentiable volume rendering optimization to enforce photorealism and suppress blurry or distorted artifacts in rendered novel views. It distinguishes itself from standard reconstruction losses by employing a conditional discriminator that evaluates image pairs from the same viewpoint, thereby preventing GAN mode collapse and ensuring 3D consistency across edited scenes.

### FENeRF
FENeRF uses semantic masks to edit the volume field via GAN inversion to enhance 3D GAN perception technology editability [S3].

## Operating characteristics
- **Time Complexity:** Adds the cost of discriminator forward/backward passes to the standard NeRF training loop [G]. The discriminator operates on patches [S1][S2, unofficial].
- **Memory Complexity:** Requires storing gradients for both NeRF and discriminator parameters [G]. Patch extraction increases memory usage temporarily [S2, unofficial].
- **Measured Performance:** Evaluated on challenging indoor scenes from ScanNet++ and Tanks and Temples datasets [S1]. Achieves significant improvements in perceptual metrics like LPIPS (reductions between 28-48%) while maintaining better PSNR and SSIM scores compared to baselines [S1].
- **Strengths:** Mitigates quality degradation in novel view synthesis due to imperfect input data (limited coverage, distortion, illumination changes) [S1]. Enforces 3D-consistent photorealism [S1].
- **Limitations:** Requires careful tuning of loss multipliers (`adv_loss_mult`, `vgg_loss_mult`, `gp_loss_mult`) [S2, unofficial].
- **When to use:** When standard NeRF training results in blurry or unrealistic textures, especially in regions with limited observations [S1].
- **When not to use:** When computational resources are extremely limited, or when the input data is already high-quality and consistent [S1].

## Background
GANeRF was introduced by Barbara Roessle, Norman Müller, Lorenzo Porzi, Samuel Rota Bulò, Peter Kontschieder, and Matthias Nießner [S1]. It builds on the Nerfacto model [S2, unofficial] and leverages generative adversarial networks to improve NeRF quality in challenging real-world scenarios [S1]. The method was evaluated on ScanNet++ [S1] and Tanks and Temples [S1] datasets. FENeRF, a variant, was mentioned in an overview of NeRF technology and applications [S3].

## Sources
[S1] GANeRF: Leveraging Discriminators to Optimize Neural Radiance Fields, https://doi.org/10.1145/3618402, fetched 2026-10-26
[S2] barbararoessle/ganerf, https://github.com/barbararoessle/ganerf, fetched 2026-10-27 (unofficial)
[S3] Overview of NeRF technology and applications, https://www.jcad.cn/en/article/doi/10.3724/SP.J.1089.2023-00759, fetched 2026-10-31
