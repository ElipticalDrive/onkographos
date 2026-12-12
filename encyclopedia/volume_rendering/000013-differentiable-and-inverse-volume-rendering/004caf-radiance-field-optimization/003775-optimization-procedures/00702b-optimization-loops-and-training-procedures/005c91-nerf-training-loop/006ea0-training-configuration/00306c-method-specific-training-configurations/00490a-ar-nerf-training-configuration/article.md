# AR-NeRF Training Configuration

Also called: AR-NeRF Implementation Details, AR-NeRF architecture and training configuration

## Overview
AR-NeRF is an unsupervised method that learns depth and defocus effects from natural images by integrating aperture rendering into a Neural Radiance Field (NeRF) framework [S1]. It differs from standard NeRF variants by explicitly modeling the camera aperture and focus distance as continuous control parameters, allowing for the generation of images with varying depth of field [S1]. Unlike [ActiveNeRF Training Configuration](16179-activenerf-training-configuration.md) which focuses on active camera selection, AR-NeRF focuses on synthesizing novel views with realistic optical blur from a single or few unposed images [S1].

## How it works
The method extends the [pi-GAN](https://arxiv.org/abs/2106.07246) architecture by replacing the standard volume rendering with an aperture-aware rendering process that simulates light rays passing through a circular aperture [S1].

### Inputs and Outputs
*   **Inputs:** A set of unposed 2D images (e.g., flowers, birds, faces); a latent code $\mathbf{z}$ sampled from a standard normal distribution; control parameters for aperture size $s$ and focus distance $f$.
*   **Outputs:** A synthesized 2D image with specified defocus blur and depth characteristics.

### Data Structures
The model consists of three main neural networks:

1.  **Mapping Network:**
    *   **Structure:** MLP with 3 hidden layers.
    *   **Units:** 256 units per layer.
    *   **Activation:** Leaky ReLU (LReLU) with negative slope 0.2.
    *   **Latent Dimension:** 256.
    *   **Purpose:** Maps the input latent code $\mathbf{z}$ to intermediate latent codes for the synthesis network [S1].

2.  **Foreground Synthesis Network:**
    *   **Structure:** MLP with 8 hidden layers.
    *   **Units:** 128 units per layer (reduced from 256 in pi-GAN to allow more points per ray) [S1].
    *   **Activation:** FiLM-SIREN (Fourier Feature Modulated Implicit Neural Representation) [S1].
    *   **Purpose:** Predicts density and color for foreground objects [S1].

3.  **Background Synthesis Network:**
    *   **Structure:** MLP with 8 hidden layers.
    *   **Units:** 64 units per layer.
    *   **Activation:** FiLM-SIREN [S1].
    *   **Purpose:** Predicts density and color for the background, assuming simpler geometry than the foreground [S1].

4.  **Discriminator:**
    *   **Structure:** Convolutional network with residual blocks.
    *   **Variation:** For FFHQ, includes CoordConv layers. For Oxford Flowers and CUB-200-2011, CoordConv layers are removed due to lack of strict alignment in non-face subjects [S1].

### Numbered Steps

1.  **Latent Code Generation:** Sample a latent vector $\mathbf{z} \sim \mathcal{N}(0, I)$ with dimension 256.
2.  **Mapping:** Pass $\mathbf{z}$ through the Mapping Network to produce intermediate latent codes $\mathbf{w}$ [S1].
3.  **Ray Sampling:** For each pixel in the target image resolution, generate a ray. The ray origin and direction are determined by the camera pose associated with the input image or synthesized during training. Crucially, the ray sampling accounts for the aperture size $s$ and focus distance $f$ [S1].
    *   *Note:* The number of points along the ray is increased compared to standard NeRF to handle the higher resolution and defocus effects [S1].
4.  **Network Query:**
    *   Query the **Foreground Synthesis Network** with the 3D point coordinates and viewing direction (modulated by $\mathbf{w}$) to obtain foreground density $\sigma_f$ and color $\mathbf{c}_f$.
    *   Query the **Background Synthesis Network** similarly to obtain background density $\sigma_b$ and color $\mathbf{c}_b$ [S1].
5.  **Aperture Rendering:** Integrate the density and color along the ray. The integration weights are modulated by the aperture size $s$ and focus distance $f$. This step simulates the optical blur caused by the camera lens [S1].
    *   The defocus blur is computed by accumulating contributions from rays passing through different points on the aperture plane [S1].
6.  **Image Composition:** Combine foreground and background contributions to produce the final pixel color $\hat{C}$ [S1].
7.  **Loss Computation:**
    *   **Reconstruction Loss:** Compute the difference between the generated image $\hat{C}$ and the input image $C_{gt}$ (e.g., L1 or L2 loss).
    *   **R1 Regularization:** Apply R1 gradient penalty to the discriminator with weight $\lambda_{R1} = 0.2$ [S1].
    *   **Identity Regularization:** Apply an identity regularizer with weight $\lambda_{id} = 15$ to ensure consistency of the subject's identity across different viewpoints and defocus settings [S1].
8.  **Optimization:** Update the network parameters using the Adam optimizer [S1].

### Formulas
*   **R1 Regularization Loss:**
    $$ \mathcal{L}_{R1} = \lambda_{R1} \mathbb{E}_{x \sim p_{data}} [\|\nabla_x D(x)\|_2^2] $$
    Where $D(x)$ is the discriminator output and $\lambda_{R1} = 0.2$ [S1].

*   **Identity Regularization Loss:**
    $$ \mathcal{L}_{id} = \lambda_{id} \| \text{Identity}(C_{gt}) - \text{Identity}(\hat{C}) \|_2^2 $$
    Where $\text{Identity}(\cdot)$ is a pre-trained face recognition network (e.g., ArcFace) and $\lambda_{id} = 15$ [S1].

### Parameters
*   **Learning Rate:** 0.00006 [S1].
*   **Optimizer:** Adam [S1].
*   **Training Iterations:** 200,000 [S1].
*   **R1 Weight:** 0.2 [S1].
*   **Identity Regularizer Weight:** 15 [S1].
*   **Foreground Network Units:** 128 [S1].
*   **Background Network Units:** 64 [S1].
*   **Mapping Network Units:** 256 [S1].

### Edge Cases and Pitfalls
*   **CoordConv Usage:** Using CoordConv layers in the discriminator for datasets like Oxford Flowers and CUB-200-2011 yields negative effects because these subjects are not strictly aligned like faces in FFHQ [S1].
*   **Ray Count:** Processing time and memory increase with the number of rays. A balance must be struck; too few rays result in poor defocus quality, while too many increase computational cost [S1].
*   **Resolution Scaling:** For higher-resolution images, the number of points along the ray may need to be increased further [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.optim as optim

class ARNeRF:
    def __init__(self, latent_dim=256, fg_units=128, bg_units=64):
        # Mapping Network: 3 hidden layers, 256 units, LReLU(0.2)
        self.mapping_net = MappingNetwork(latent_dim=latent_dim, hidden_dim=256, num_layers=3)
        
        # Foreground Synthesis Network: 8 FiLM-SIREN layers, 128 units
        self.fg_net = FiLMSIRENMLP(num_layers=8, units=fg_units)
        
        # Background Synthesis Network: 8 FiLM-SIREN layers, 64 units
        self.bg_net = FiLMSIRENMLP(num_layers=8, units=bg_units)
        
        # Discriminator: CoordConv + ResBlocks (for FFHQ) or ResBlocks only (for others)
        self.discriminator = Discriminator(use_coordconv=True)
        
        # Hyperparameters
        self.lr = 0.00006
        self.lambda_r1 = 0.2
        self.lambda_id = 15
        self.optimizer = optim.Adam(list(self.mapping_net.parameters()) + 
                                    list(self.fg_net.parameters()) + 
                                    list(self.bg_net.parameters()), lr=self.lr)
        self.disc_optimizer = optim.Adam(self.discriminator.parameters(), lr=self.lr)
        
        # Identity network (pre-trained)
        self.identity_net = load_pretrained_identity_network()

    def forward(self, z, aperture_size, focus_distance, ray_origins, ray_directions):
        """
        Generate image given latent code and optical parameters.
        """
        # 1. Map latent code
        w = self.mapping_net(z)
        
        # 2. Sample points along rays
        # Points are sampled considering aperture_size and focus_distance
        points = sample_points_along_ray(ray_origins, ray_directions, 
                                         aperture_size=aperture_size, 
                                         focus_distance=focus_distance)
        
        # 3. Query networks
        fg_density, fg_color = self.fg_net(points, ray_directions, w)
        bg_density, bg_color = self.bg_net(points, ray_directions, w)
        
        # 4. Composite foreground and background
        # Assuming foreground is rendered first, then background is blended
        # Or using alpha compositing based on density
        alpha = 1 - torch.exp(-fg_density)
        fg_contrib = alpha * fg_color
        
        alpha_bg = 1 - torch.exp(-bg_density)
        bg_contrib = (1 - alpha) * alpha_bg * bg_color
        
        # 5. Render final color
        # Integrate along ray (simplified for pseudocode)
        image = fg_contrib + bg_contrib
        
        return image

    def compute_loss(self, generated_image, gt_image, discriminator_output):
        """
        Compute total loss including reconstruction, R1, and Identity regularization.
        """
        # Reconstruction Loss (L1 or L2)
        recon_loss = torch.mean(torch.abs(generated_image - gt_image))
        
        # Identity Regularization
        id_loss = torch.mean((self.identity_net(generated_image) - self.identity_net(gt_image)) ** 2)
        
        # R1 Regularization for Discriminator
        # Gradient penalty term
        grad = torch.autograd.grad(outputs=discriminator_output, 
                                   inputs=generated_image, 
                                   grad_outputs=torch.ones_like(discriminator_output), 
                                   create_graph=True, retain_graph=True)[0]
        grad_norm = grad.view(grad.size(0), -1).norm(2, dim=1)
        r1_loss = self.lambda_r1 * (grad_norm ** 2).mean()
        
        total_loss = recon_loss + self.lambda_id * id_loss + r1_loss
        return total_loss

    def train_step(self, z, gt_image, aperture_size, focus_distance, ray_origins, ray_directions):
        """
        Single training step.
        """
        # Generator step
        self.optimizer.zero_grad()
        generated_image = self.forward(z, aperture_size, focus_distance, ray_origins, ray_directions)
        
        # Discriminator step
        self.disc_optimizer.zero_grad()
        disc_real = self.discriminator(gt_image)
        disc_fake = self.discriminator(generated_image.detach())
        
        # GAN Loss (Non-saturating)
        gan_loss = torch.mean((disc_fake - 1) ** 2) # Example non-saturating loss
        
        # Total Generator Loss
        gen_loss = gan_loss + self.compute_loss(generated_image, gt_image, disc_fake)
        gen_loss.backward()
        self.optimizer.step()
        
        # Total Discriminator Loss
        disc_loss = gan_loss + self.compute_loss(generated_image, gt_image, disc_fake) # Simplified
        disc_loss.backward()
        self.disc_optimizer.step()
        
        return gen_loss.item(), disc_loss.item()
```

## Subtopics

### AR-NeRF-R
A defocus renderer trained on images generated by AR-NeRF, allowing continuous and intuitive manipulation of defocus strength and focus distance given an input image [S1].
*   **Definition:** A conditional U-Net that takes an image and auxiliary parameters (aperture size $s$, focus distance $f$) to output a defocused image [S1].
*   **Step:** 1. Generate training images at 128×128 resolution using AR-NeRF by increasing input point density. 2. Train a conditional U-Net on these images. 3. Feed aperture size $s$ and focus distance $f$ as auxiliary information to the U-Net. 4. Output defocused images by varying $s$ and $f$ continuously [S1].
*   **Layout:** U-Net architecture with two auxiliary scalar inputs ($s, f$) concatenated or injected as conditioning signals [S1].
*   **Comparison:** Unlike AR-GAN-DR, where defocus parameters are uniquely determined by the input image, AR-NeRF-R allows continuous interactive adjustment of $s$ and $f$ via auxiliary inputs [S1].
*   **Usage:** Trained on Oxford Flowers dataset using 128×128 images generated by AR-NeRF; evaluated on iPhone2DSLR Flower dataset [S1].

### RegNeRF Training Configuration
An adaptation of RegNeRF using default DTU dataset settings with specific adjustments for the AR-NeRF context [S2].
*   **Definition:** A baseline configuration for RegNeRF used in comparative studies [S2].
*   **Step:** 1. Use default settings provided by authors for the DTU dataset. 2. Adjust the near and far planes and scene scaling. 3. Disable the loss from the appearance regularizer [S2].
*   **Usage:** Used for comparison in studies involving volumetric priors for face synthesis [S2].

## Operating characteristics
*   **Time and Memory Complexity:** Processing time and memory increase with the number of rays and points along the ray. The reduction of units in the synthesis network (128 for foreground, 64 for background) allows for a larger number of points per ray, improving performance without significantly affecting output quality [S1].
*   **Measured Performance:** Evaluated on Oxford Flowers (8,189 images), CUB-200-2011 (11,788 images), and FFHQ (70,000 images) [S1]. AR-NeRF achieves lower FID and KID scores compared to baseline GANs (AR-GAN, AR-GAN++, RGBD-GAN) on these datasets [S1].
*   **Strengths:** Ability to generate images with realistic defocus blur; unsupervised learning from natural images; continuous control of depth of field [S1].
*   **Limitations:** Requires careful tuning of hyperparameters (e.g., CoordConv usage); computational cost increases with resolution and ray count [S1].
*   **When to use:** When the goal is to synthesize novel views with realistic depth of field effects from unposed images, particularly for objects like flowers, birds, or faces [S1].
*   **When not to use:** When strict alignment of subjects is not present and CoordConv layers are inadvertently used (for non-face datasets); when computational resources are severely limited and high-resolution defocus is required [S1].

## Background
AR-NeRF was introduced in the paper "AR-NeRF: Unsupervised Learning of Depth and Defocus Effects from Natural Images with Aperture Rendering Neural Radiance Fields" [S1]. It builds upon the pi-GAN architecture, which itself is a generative variant of NeRF [S1]. The method was developed to address the limitation of standard NeRF in modeling optical effects such as defocus blur, which are common in natural images but absent in standard volume rendering pipelines [S1]. The authors applied the method to three datasets: Oxford Flowers, CUB-200-2011, and FFHQ [S1].

## Sources
[S1] AR-NeRF: Unsupervised Learning of Depth and Defocus Effects from Natural Images with Aperture Rendering Neural Radiance Fields, https://arxiv.org/abs/2206.06100v1, fetched 2026-10-26
[S2] Preface: A Data-driven Volumetric Prior for Few-shot Ultra High-resolution Face Synthesis, https://doi.org/10.1109/iccv51070.2023.00315, fetched 2026-10-27
