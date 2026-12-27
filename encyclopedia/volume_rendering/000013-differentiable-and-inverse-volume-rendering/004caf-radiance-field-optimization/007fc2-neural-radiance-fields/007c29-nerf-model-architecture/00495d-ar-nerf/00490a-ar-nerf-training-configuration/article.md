# AR-NeRF Training Configuration

Also called: AR-NeRF Implementation Details, AR-NeRF architecture and training configuration

## Overview
AR-NeRF is an unsupervised method that learns depth and defocus effects from natural images by integrating aperture rendering into a Neural Radiance Field framework [S1]. It differs from standard NeRF variants by explicitly modeling the camera aperture and focus distance as continuous control parameters, allowing for the generation of images with varying depth of field [S1]. Unlike [ActiveNeRF Training Configuration](16179-activenerf-training-configuration.md) which focuses on active camera selection, AR-NeRF focuses on synthesizing novel views with realistic optical blur from unposed images [S1].

## How it works
AR-NeRF builds upon the pi-GAN architecture, which uses SIREN-based implicit radiance fields for synthesis [S1].

### Inputs and Outputs
*   **Inputs:** A set of unposed 2D images (e.g., flowers, birds, faces); a latent code $\mathbf{z}$ sampled from a standard normal distribution; control parameters for aperture size $s$ and focus distance $f$ [S1].
*   **Outputs:** A synthesized 2D image with specified defocus blur and depth characteristics [S1].

### Data Structures
The model consists of three main neural networks:

1.  **Mapping Network:**
    *   **Structure:** MLP with 3 hidden layers [S1].
    *   **Units:** 256 units per layer [S1].
    *   **Activation:** Leaky ReLU (LReLU) with negative slope 0.2 [S1].
    *   **Latent Dimension:** 256 [S1].
    *   **Purpose:** Maps the input latent code $\mathbf{z}$ to intermediate latent codes for the synthesis network [S1].

2.  **Foreground Synthesis Network:**
    *   **Structure:** MLP with 8 hidden layers [S1].
    *   **Units:** 128 units per layer (reduced from 256 in pi-GAN to allow more points per ray) [S1].
    *   **Activation:** FiLM-SIREN (Fourier Feature Modulated Implicit Neural Representation) [S1].
    *   **Purpose:** Synthesizes foreground density and color conditioned on the latent code [S1].

3.  **Background Synthesis Network:**
    *   **Structure:** MLP with 8 hidden layers [S1].
    *   **Units:** 64 units per layer [S1].
    *   **Activation:** FiLM-SIREN [S1].
    *   **Purpose:** Synthesizes background density and color, assuming simpler geometry than the foreground [S1].

4.  **Discriminator:**
    *   **Structure:** CoordConv layers followed by residual blocks for FFHQ; CoordConv layers are removed for Oxford Flowers and CUB-200-2011 due to lack of strict subject alignment [S1].

### Numbered Steps

1.  **Latent Code Generation:** Sample a latent vector $\mathbf{z} \sim \mathcal{N}(0, I)$ with dimension 256 [S1].
2.  **Mapping:** Pass $\mathbf{z}$ through the Mapping Network to produce intermediate latent codes $\mathbf{w}$ [S1].
3.  **Ray Sampling:** For each pixel in the target image resolution, generate a ray [G]. The number of sampling points along the ray is increased compared to standard configurations to handle higher resolutions and defocus effects [S1].
4.  **Network Query:** Query the Foreground Synthesis Network with the 3D point coordinates and viewing direction (modulated by $\mathbf{w}$) to obtain foreground density $\sigma_f$ and color $\mathbf{c}_f$ [S1]. Query the Background Synthesis Network similarly to obtain background density $\sigma_b$ and color $\mathbf{c}_b$ [S1].
5.  **Aperture Rendering:** Integrate the density and color along the ray [G]. The integration weights are modulated by the aperture size $s$ and focus distance $f$ to model depth of field effects [S1].
6.  **Image Composition:** Combine foreground and background contributions to produce the final pixel color $\hat{C}$ [G].
7.  **Loss Computation:** Compute the difference between the generated image $\hat{C}$ and the input image $C_{gt}$ (e.g., L1 or L2 loss) [G]. Apply R1 gradient penalty to the discriminator with weight $\lambda_{R1} = 0.2$ [S1]. Apply an identity regularizer with weight $\lambda_{id} = 15$ to ensure consistency of the subject's identity across different viewpoints and defocus settings [S1].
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
*   **Ray Count:** Processing time and memory increase with the number of rays [S1]. A balance must be struck; too few rays result in poor defocus quality, while too many increase computational cost [S1].
*   **Resolution Scaling:** For higher-resolution images, the number of points along the ray may need to be increased further [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def mapping_network(z, latent_dim=256, hidden_dim=256, num_layers=3):
    """MLP with 3 hidden layers, 256 units, LReLU activation (slope 0.2) [S1]."""
    out = z
    for _ in range(num_layers):
        out = [max(0.2 * x, x) for x in out]  # LReLU
    return out

def film_siren_mlp(points, dirs, w, num_layers=8, units=128):
    """Foreground/Background synthesis network with 8 FiLM-SIREN layers [S1]."""
    out = points
    for i in range(num_layers):
        out = [math.sin(x + w[i]) for x in out]  # SIREN activation with FiLM modulation
    return out, out  # Returns density and color

def sample_points_along_ray(origins, directions, num_points=128):
    """Uniform sampling along ray [G]."""
    t = [i / num_points for i in range(num_points)]
    return [[origins[j] + directions[j] * t_val for j in range(3)] for t_val in t]

def volume_render(points, density, color):
    """Differentiable volume rendering integration [G]."""
    alpha = [1.0 - math.exp(-d) for d in density]
    weight = [a * (1.0 - sum(alpha[:i])) for i, a in enumerate(alpha)]
    return sum(w * c for w, c in zip(weight, color))

def compute_r1_loss(discriminator_output, inputs):
    """R1 gradient penalty with weight 0.2 [S1]."""
    # Gradient computation via standard backpropagation [G]
    grad = compute_gradient(discriminator_output, inputs)
    grad_norm_sq = sum(g**2 for g in grad)
    return 0.2 * grad_norm_sq

def compute_identity_loss(identity_net, img1, img2):
    """Identity regularizer with weight 15 [S1]."""
    return 15.0 * sum((identity_net(img1)[i] - identity_net(img2)[i])**2 for i in range(len(img1)))

class ARNeRF:
    def __init__(self):
        self.lr = 0.00006
        self.lambda_r1 = 0.2
        self.lambda_id = 15
        self.optimizer = None  # Adam optimizer [S1]

    def forward(self, z, ray_origins, ray_directions, num_points=128):
        w = mapping_network(z)
        points = sample_points_along_ray(ray_origins, ray_directions, num_points)
        fg_density, fg_color = film_siren_mlp(points, ray_directions, w, num_layers=8, units=128)
        bg_density, bg_color = film_siren_mlp(points, ray_directions, w, num_layers=8, units=64)
        fg_rendered = volume_render(points, fg_density, fg_color)
        bg_rendered = volume_render(points, bg_density, bg_color)
        return fg_rendered + bg_rendered

    def train_step(self, z, gt_image, ray_origins, ray_directions):
        generated_image = self.forward(z, ray_origins, ray_directions)
        disc_real = self.discriminator(gt_image)
        disc_fake = self.discriminator(generated_image)
        gan_loss = sum((disc_fake - 1.0)**2)
        gen_loss = gan_loss + compute_identity_loss(self.identity_net, generated_image, gt_image)
        r1_loss = compute_r1_loss(disc_fake, generated_image)
        total_gen_loss = gen_loss + r1_loss
        # Update generator
        self.optimizer.step(total_gen_loss)
        # Update discriminator
        disc_loss = gan_loss + r1_loss
        self.optimizer.step(disc_loss)
        return total_gen_loss, disc_loss
```

## Subtopics

### AR-NeRF-R
A defocus renderer trained on images generated by AR-NeRF, allowing continuous and intuitive manipulation of defocus strength and focus distance given an input image [S1].
*   **Definition:** A conditional U-Net that takes an image and auxiliary parameters (aperture size $s$, focus distance $f$) to output a defocused image [S1].
*   **Step:** 1. Generate training images at 128×128 resolution using AR-NeRF by increasing input point density [S1]. 2. Train a conditional U-Net on these images [S1]. 3. Feed aperture size $s$ and focus distance $f$ as auxiliary information to the U-Net [S1]. 4. Output defocused images by varying $s$ and $f$ continuously [S1].
*   **Layout:** U-Net architecture with two auxiliary scalar inputs ($s, f$) concatenated or injected as conditioning signals [S1].
*   **Comparison:** Unlike AR-GAN-DR, where defocus parameters are uniquely determined by the input image, AR-NeRF-R allows continuous interactive adjustment of $s$ and $f$ via auxiliary inputs [S1].
*   **Usage:** Trained on Oxford Flowers dataset using 128×128 images generated by AR-NeRF; evaluated on iPhone2DSLR Flower dataset [S1].

### RegNeRF Training Configuration
An adaptation of RegNeRF using default DTU dataset settings with specific adjustments for the AR-NeRF context [S2].
*   **Definition:** A baseline configuration for RegNeRF used in comparative studies [S2].
*   **Step:** 1. Use default settings provided by authors for the DTU dataset [S2]. 2. Adjust the near and far planes and scene scaling [S2]. 3. Disable the loss from the appearance regularizer [S2].
*   **Usage:** Used for comparison in studies involving volumetric priors for face synthesis [S2].

## Operating characteristics
*   **Time and Memory Complexity:** Processing time and memory increase with the number of rays and points along the ray [S1]. The reduction of units in the synthesis network (128 for foreground, 64 for background) allows for a larger number of points per ray, improving performance without significantly affecting output quality [S1].
*   **Measured Performance:** Evaluated on Oxford Flowers (8,189 images), CUB-200-2011 (11,788 images), and FFHQ (70,000 images) [S1]. AR-NeRF achieves lower FID and KID scores compared to baseline GANs (AR-GAN, AR-GAN++, RGBD-GAN) on these datasets [S1].
*   **Strengths:** Ability to generate images with realistic defocus blur; unsupervised learning from natural images; continuous control of depth of field [S1].
*   **Limitations:** Requires careful tuning of hyperparameters (e.g., CoordConv usage); computational cost increases with resolution and ray count [S1].
*   **When to use:** When the goal is to synthesize novel views with realistic depth of field effects from unposed images, particularly for objects like flowers, birds, or faces [S1].
*   **When not to use:** When subjects lack strict alignment and CoordConv layers are required by the discriminator architecture; when computational resources are severely limited and high-resolution defocus is required [S1].

## Background
AR-NeRF was introduced in the paper "AR-NeRF: Unsupervised Learning of Depth and Defocus Effects from Natural Images with Aperture Rendering Neural Radiance Fields" [S1]. It builds upon the pi-GAN architecture, which itself is a generative variant of NeRF [S1]. The method was developed to address the limitation of standard NeRF in modeling optical effects such as defocus blur, which are common in natural images but absent in standard volume rendering pipelines [S1]. The authors applied the method to three datasets: Oxford Flowers, CUB-200-2011, and FFHQ [S1].

## Sources
[S1] AR-NeRF: Unsupervised Learning of Depth and Defocus Effects from Natural Images with Aperture Rendering Neural Radiance Fields, https://arxiv.org/abs/2206.06100v1, fetched 2026-10-26
[S2] Preface: A Data-driven Volumetric Prior for Few-shot Ultra High-resolution Face Synthesis, https://doi.org/10.1109/iccv51070.2023.00315, fetched 2026-10-27
