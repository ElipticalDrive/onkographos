# Generative and Style-based Models


## Overview
Generative and Style-based Models synthesize novel, photorealistic 3D-consistent images by learning a mapping from a latent space to a radiance field, rather than optimizing a single scene representation for a fixed dataset [G]. This family addresses the limitation of single-scene reconstruction by training a generator network to approximate the distribution of a scene class [G]. Unlike standard NeRF training which fits a single MLP to a specific set of views, these methods enable unconditional or conditional generation of diverse scenes [G]. They are distinguished from sibling methods like [SinNeRF](6199-sinnerf.md) or [CLIP-NeRF](8661-clip-nerf.md) by their primary focus on generative priors (GANs, Diffusion, or Latent Optimization) rather than semantic or text-based conditioning, although some hybrids exist [S1, S3].

## Shared principles
All methods in this family share the core objective of learning a generative mapping $G: \mathcal{Z} \rightarrow \mathcal{I}$, where $\mathcal{Z}$ is a latent space (typically $\mathbb{R}^d$) and $\mathcal{I}$ is the space of rendered images [G]. The generator $G$ is parameterized by a radiance field representation (e.g., MLPs, tri-planes, or hypernetworks) that outputs density $\sigma$ and color $\mathbf{c}$ (or features) given a 3D position $\mathbf{x}$ and viewing direction $\mathbf{d}$ [S1, S3].

The training process generally involves an optimization loop that minimizes a loss function $\mathcal{L}$ over the generator parameters $\theta$ and potentially latent codes $z$ [G]. The rendering pipeline follows the standard volume rendering equation:
$$ \mathbf{C}(\mathbf{r}) = \int_0^\infty T(t) \sigma(\mathbf{r}(t)) \mathbf{c}(\mathbf{r}(t), \mathbf{d}) \, dt $$
where $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$ [G].

Key shared mechanisms include:
1.  **Latent Conditioning:** The radiance field is conditioned on a latent vector $z$ sampled from a prior (e.g., Gaussian) [G].
2.  **Adversarial or Distillation Losses:** To ensure photorealism, methods typically employ a discriminator $D$ (GAN framework) [S1, S3] or a pretrained diffusion model (Score Distillation) [S1].
3.  **Efficiency Strategies:** High-resolution synthesis is often achieved by rendering low-resolution features and upsampling them in 2D space, as seen in StyleNeRF and GIRAFFE HD [S3], or by using hypernetworks to modulate weights, as in UPST-NeRF [S2], reducing the computational cost of full 3D high-res rendering [G].

## Subtopics

### [StyleNeRF](8659-stylenerf.md)
A 3D-aware generative model that integrates a NeRF into a style-based generator (StyleGAN2 architecture) to enable high-resolution synthesis with multi-view consistency. It solves the computational bottleneck of standard NeRF generators by rendering low-resolution feature maps and upsampling them in 2D space, reducing cost by 100–1000x for $1024^2$ images. It sacrifices strict 3D consistency in the upsampling step, requiring regularization to mitigate view-inconsistent artifacts.

### [HyperNeRFGAN](8765-hypernerfgan.md)
A generative model that uses a hypernetwork to produce the weights of a simplified NeRF target network, trained via a GAN minimax objective. It solves the problem of requiring camera pose information by removing viewing directions from the NeRF input, enabling 3D-consistent generation from datasets with unknown poses. It distinguishes itself from GRAF or $\pi$-GAN by using Factorized Multiplicative Modulation (FMM) layers instead of complex conditioning mechanisms.

### [Latent-NeRF](9110-latent-nerf.md)
A method for generating 3D scenes from text or shape prompts by optimizing a NeRF to output features directly in the compact latent space of a pretrained autoencoder (Stable Diffusion). It avoids the computational burden of encoding rendered RGB images at every step. It is distinguished from standard NeRF training by its use of score distillation on latent features and explicit mapping to diffusion latent dimensions.

### [pi-GAN](10298-pi-gan.md)
A GAN that learns an unconditional 3D-aware synthesis model by embedding a conditional NeRF within a GAN framework. It solves the synthesis of photorealistic, view-consistent images from unposed 2D data by conditioning a SIREN-based field on a latent noise vector using Feature-wise Linear Modulation (FiLM). It distinguishes itself from GRAF by replacing concatenation-based conditioning with a StyleGAN-inspired mapping network and employing progressive growing.

### [GIRAFFE](11360-giraffe.md)
Represents scenes as a composition of $N$ distinct entities (foreground/background), each modeled by a separate generative neural feature field conditioned on its own latent code. This disentangles shape and appearance without explicit supervision, allowing independent control over pose, shape, and appearance. Unlike single-field models like GRAF, it explicitly models scene compositionality for complex multi-object scenes.

### [Generative Latent Optimization](11963-generative-latent-optimization.md)
A training procedure where a set of latent codes is jointly optimized with the generator's parameters to reconstruct a dataset. It addresses learning a generative model without a discriminator, functioning as a "Discriminator-less GAN." It is distinguished from sibling methods by its explicit joint optimization of latent codes $z_i$ alongside network weights, rather than relying solely on a fixed prior or adversarial feedback.

### [Adversarial Training (GAN)](14030-adversarial-training-gan.md)
Integrates a discriminator network into the optimization loop to enforce photorealism and reduce artifacts. It solves the problem of blurry outputs common in supervised reconstruction by introducing a competitive game where the discriminator classifies real vs. fake images. It is distinct from StyleNeRF or HyperNeRFGAN by specifically defining the loss mechanics (e.g., LSGAN, R1 regularization) and training dynamics of the adversarial component.

### NeRFFaceShop
A 3D-aware generative model that produces animatable and relightable human heads by training on large-scale in-the-wild videos [S1]. It deforms feature maps rather than 3D points so lighting and expression changes stay consistent during motion [S1]. It builds on a tri-plane generator, introduces a unified animation and lighting representation, extracts expression coefficients from video to learn a detailed animation space, and enables smooth, controllable head motion and relighting across humans and nonhuman domains [S1].

### UPST-NeRF
A method for 3D photorealistic style transfer that leverages a hypernetwork to control features of style images as latent codes for scene stylization [S2]. HyperNet takes features extracted by StyleEncoder with VGG as input to update the weights of HyperLiner, followed by modifying RGBNet information to update the scene style [S2]. It also trains a 2D PST network for more realistic scene presentation [S2].

### ARF
Introduces a nearest neighbor feature matching loss to impart detailed style structures onto the original NeRF [S2]. It employs a deferred back-propagation technique to optimize with full-resolution images, overcoming GPU memory constraints [S2].

### StyleNeRF / GIRAFFE HD
Retain 3D controllability of GIRAFFE while generating higher quality/resolution images (>512x512) using the StyleGAN2 architecture [S3].

## Background
Generative NeRF models emerged as an extension of the original NeRF [S1, S3]. While early NeRF focused on single-scene reconstruction, the introduction of GANs into 3D representation learning (e.g., GANeRF, GRAF) allowed for the synthesis of diverse scenes [S1]. The field has since expanded to include diffusion-based approaches (Latent-NeRF) and style-based generators (StyleNeRF, GIRAFFE) that leverage 2D generative priors to improve 3D consistency and resolution [S2, S3]. These methods are widely used in computer graphics for novel view synthesis, 3D-aware image editing, and data augmentation where large datasets of 3D data are unavailable [G].

## Sources
[S1] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S2] A survey on 3D editing based on NeRF and 3DGS, https://link.springer.com/article/10.1007/s11704-025-41176-9, fetched 2026-10-28
[S3] Semantically-aware Neural Radiance Fields for Visual Scene Understanding: A Comprehensive Review, https://link.springer.com/article/10.1007/s11263-025-02663-5, fetched 2026-10-27
