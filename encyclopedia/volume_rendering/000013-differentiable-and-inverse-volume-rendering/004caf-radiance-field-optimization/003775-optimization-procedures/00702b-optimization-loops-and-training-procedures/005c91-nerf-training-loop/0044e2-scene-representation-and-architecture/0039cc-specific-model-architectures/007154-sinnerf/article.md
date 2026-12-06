# SinNeRF

Also called: Sinusoidal NeRF

## Overview
SinNeRF reconstructs Neural Radiance Fields (NeRF) from a single input image, addressing the severe ambiguity inherent in single-view scene reconstruction [S1]. It distinguishes itself from other single-view methods by combining image warping for depth supervision, adversarial training for local texture fidelity, and global perceptual features from a Vision Transformer (ViT) to enforce structural consistency [S1, S4]. SinNeRF propagates pseudo-labels from limited data via an implicit inverse process, though this approach is noted as risky because pseudo-label confidence is not considered [S2].

## How it works
**Inputs and Outputs:**
*   **Input:** A single reference image $I_{\text{ref}}$ with known camera intrinsics and pose.
*   **Output:** A trained NeRF MLP that predicts volume density $\sigma$ and view-dependent color $\mathbf{c}$ for any 3D point and viewing direction [G].

**Data Structures:**
*   **NeRF MLP:** Follows the architecture of the original NeRF paper [S4].
*   **Discriminator:** A CNN discriminator for patch-wise texture supervision [S1].
*   **Feature Extractor:** A pretrained Vision Transformer (ViT), specifically DINO-ViT, for global feature extraction [S4].

**Parameters:**
*   **Patch Sizes:** $64 \times 64$ for NeRF Synthetic (Blender) dataset; $84 \times 63$ for LLFF dataset; $70 \times 56$ for DTU dataset [S4].
*   **ViT Input Resolution:** Rendered patches are resized to $224 \times 224$ to fit DINO-ViT input [S4].
*   **Optimizer:** RAdam with initial learning rate $10^{-3}$ [S4].
*   **Learning Rate Decay:** Halved every 10,000 iterations [S4].
*   **Discriminator LR:** 20% of the MLP’s learning rate [S4].
*   **Stride Schedule:** Starts at 6, reduces by 2 every 10,000 iterations [S4].
*   **Loss Weights:** $\lambda_1, \lambda_2, \lambda_3$ initialized to $8, 0.1, 0$ respectively. $\lambda_2$ linearly decreases to $0$, $\lambda_3$ linearly increases to $0.1$ during training [S4].

**Algorithm Steps:**
1.  **Reference Depth Generation:** Use the known camera intrinsics and poses of the single reference image to warp the image and create a reference depth map for depth supervision of unseen views [S1].
2.  **Patch Sampling:** Randomly sample two patches of rays: one from the reference view and one from a randomly sampled unseen view [S4].
3.  **Rendering:** Render the color and density for the sampled rays using the current NeRF model [S4].
4.  **Feature Extraction:** Resize the rendered patches to $224 \times 224$ and pass them through the pretrained DINO-ViT to extract global image features [S4].
5.  **Loss Calculation:**
    *   **Adversarial Loss:** Pass rendered patches to the CNN discriminator to compute adversarial loss for patch-wise texture supervision [S1].
    *   **Perceptual Loss:** Compare features from the reference patch and the unseen patch using the ViT. Compute an L2 loss on these global features to enforce a global structure prior [S1].
    *   **Depth/Geometric Loss:** Use the reference depth map to constrain the unobserved views via adversarial and perceptual losses related to depth consistency [S3, unofficial].
    *   **Total Loss:** Combine losses with weights $\lambda_1, \lambda_2, \lambda_3$ [S4].
6.  **Optimization:** Update the NeRF MLP and Discriminator weights using RAdam [S4].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class NeRFMLP:
    def __init__(self): self.params = []
    def forward(self, rays): return self._render(rays)  # Returns color, density tensors

class CNNDiscriminator:
    def __init__(self): self.params = []
    def forward(self, img): return self._classify(img)

class DINOViT:
    def __init__(self): self.params = []
    def forward(self, img): return self._extract_features(img)

class RAdam:
    def __init__(self, params, lr): self.params = params; self.lr = lr
    def step(self):
        for p in self.params:
            if p.grad is not None: p.data -= self.lr * p.grad
    def zero_grad(self):
        for p in self.params:
            if p.grad is not None: p.grad.zero_()

def sample_rays(image, pose, patch_size, stride):
    # Returns ray origins and directions for a grid of rays based on patch size and stride
    return torch.rand(2, patch_size[0] * patch_size[1], 3)

def resize(img, size):
    return torch.nn.functional.interpolate(img.unsqueeze(0), size=size, mode='bilinear').squeeze(0)

def adversarial_loss(real_out, fake_out):
    return torch.mean((real_out - 1)**2 + fake_out**2)

def l2_loss(a, b):
    return torch.mean((a - b)**2)

def depth_consistency_loss(density, ref_depth):
    return torch.mean(torch.abs(density - ref_depth))

# Initialization
nerf_mlp = NeRFMLP()
discriminator = CNNDiscriminator()
vit = DINOViT()
optimizer = RAdam(nerf_mlp.params, lr=1e-3)
disc_optimizer = RAdam(discriminator.params, lr=1e-3 * 0.2)

patch_sizes = {'blender': (64, 64), 'llff': (84, 63), 'dtu': (70, 56)}
vit_input_size = (224, 224)
stride = 6
lambda_1, lambda_2, lambda_3 = 8.0, 0.1, 0.0
total_iterations = 100000

for iteration in range(total_iterations):
    ref_patch_rays = sample_rays(reference_image, reference_pose, patch_sizes[dataset], stride)
    unseen_patch_rays = sample_rays(unseen_pose, random_pose, patch_sizes[dataset], stride)
    
    ref_colors, ref_densities = nerf_mlp(ref_patch_rays)
    unseen_colors, unseen_densities = nerf_mlp(unseen_patch_rays)
    
    ref_patch_img = resize(ref_colors, vit_input_size)
    unseen_patch_img = resize(unseen_colors, vit_input_size)
    
    ref_features = vit(ref_patch_img)
    unseen_features = vit(unseen_patch_img)
    
    ref_disc_out = discriminator(ref_patch_img)
    unseen_disc_out = discriminator(unseen_patch_img)
    adv_loss = adversarial_loss(ref_disc_out, unseen_disc_out)
    
    perceptual_loss = l2_loss(ref_features, unseen_features)
    depth_loss = depth_consistency_loss(unseen_densities, reference_depth_map)
    
    total_loss = lambda_1 * adv_loss + lambda_2 * perceptual_loss + lambda_3 * depth_loss
    
    optimizer.zero_grad()
    disc_optimizer.zero_grad()
    total_loss.backward()
    optimizer.step()
    disc_optimizer.step()
    
    if iteration % 10000 == 0:
        optimizer.lr *= 0.5
        disc_optimizer.lr *= 0.5
        stride = max(1, stride - 2)
        lambda_2 = max(0.0, lambda_2 - 0.1 * (iteration / total_iterations))
        lambda_3 = min(0.1, lambda_3 + 0.1 * (iteration / total_iterations))
```

**Edge Cases and Pitfalls:**
*   **Pseudo-label Confidence:** The method propagates pseudo-labels from limited data without considering their confidence. This can amplify geometric errors in a self-reinforcing loop [S2].
*   **Local-Global Conflict:** The combination of local adversarial loss and global perceptual loss can induce contradictory gradient directions, potentially slowing convergence [S2].

## Subtopics

### SinNeRF Implementation Configuration
This variant refers to the specific hyperparameter settings and hardware configuration used in the original implementation [S4]. It uses the same NeRF architecture as the original paper, RAdam optimizer with specific learning rate schedules, and DINO-ViT for feature extraction [S4]. The stride for patch sampling starts at 6 and reduces by 2 every 10k iterations [S4]. Experiments were conducted on NVIDIA RTX A6000 GPUs [S4].

## Operating characteristics
*   **Time Complexity:** Training takes several hours per scene [S4].
*   **Memory Complexity:** Not given in the sources [S4].
*   **Performance:** Outperforms DS-NeRF, PixelNeRF, and DietNeRF on NeRF Synthetic, DTU, and LLFF Forward Facing datasets [S1].
*   **Strengths:** Effective at reconstructing complex scenes from a single image by leveraging multiple priors (depth, texture, global structure) [S1].
*   **Limitations:** Susceptible to geometric bias due to the self-reinforcing loop of pseudo-labels [S2]. The local-global strategy may cause gradient conflicts [S2].

## Background
SinNeRF was introduced in April 2022 in the paper "SinNeRF: Training Neural Radiance Fields on Complex Scenes from a Single Image" [S1, S4]. It was developed to address the challenges of single-view NeRF reconstruction, which typically suffers from ambiguity and lack of geometric constraints [S1]. The method builds on the principles of differentiable volume rendering and inverse graphics [G].

## Sources
[S1] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S2] Implicit vs. explicit a comparative survey on NeRF and 3DGS for large-scale aerial scene editing, https://link.springer.com/article/10.1007/s10791-026-10029-9, fetched 2026-10-26
[S3] NeRF的基础及后续扩展, https://pengsida.net/files/NeRF_Tutorial.pdf, fetched 2026-10-30 (unofficial)
[S4] SinNeRF: Training Neural Radiance Fields on Complex Scenes from a Single Image, https://doi.org/10.1007/978-3-031-20047-2_42, fetched 2026-10-26
