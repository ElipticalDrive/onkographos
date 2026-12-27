# Generative and Style-based Models


## Overview
Generative and Style-based Models extend radiance field optimization from reconstructing a single static scene to synthesizing novel, high-fidelity 3D-consistent images from unstructured 2D data [S1, S2]. What sets this family apart from standard NeRF reconstruction is the integration of generative priors (GANs, Diffusion) and style conditioning, allowing for controlled synthesis, editing, and high-resolution generation that overcomes the computational bottlenecks of direct volumetric rendering [S2, S3].

## Shared principles
The family shares a core mechanism where a neural radiance field (or implicit representation) is conditioned on a latent code $z$ sampled from a prior distribution (e.g., Gaussian) [G]. This conditioning is typically achieved via:
1. **Mapping Networks:** Transforming $z$ into style vectors or modulation parameters (e.g., FiLM, FMM) that control the weights or activations of the radiance field MLP [S3].
2. **Latent Space Optimization:** Optimizing latent codes jointly with network parameters [11963-generative-latent-optimization.md] or using the radiance field to output features in a pretrained latent space [9110-latent-nerf.md] for diffusion guidance.
3. **Adversarial or Distillation Losses:** Using a discriminator to enforce photorealism [S1, S3] or a pretrained diffusion model to provide score-distillation gradients [S1, S2].

Mathematically, the radiance field $F_\theta$ maps position $\mathbf{x}$ and direction $\mathbf{d}$ to density $\sigma$ and color $\mathbf{c}$, but the parameters $\theta$ or the output features are functions of the latent code $z$:
$$ \sigma(\mathbf{x}; z), \quad \mathbf{c}(\mathbf{x}, \mathbf{d}; z) $$
Rendering follows the standard volume rendering equation:
$$ \mathbf{C}(\mathbf{r}) = \int_{t_n}^{t_f} T(t) \sigma(\mathbf{r}(t); z) \mathbf{c}(\mathbf{r}(t), \mathbf{d}; z) \, dt $$
where $T(t) = \exp\left(-\int_{t_n}^{t} \sigma(\mathbf{r}(s); z) \, ds\right)$ [G].

## Subtopics

### [StyleNeRF](8659-stylenerf.md)
A 3D-aware generative model that integrates a NeRF into a style-based generator framework to synthesize high-resolution images from unstructured 2D images. It addresses computational bottlenecks by rendering low-resolution feature maps and upsampling them in 2D space, making it 100–1000 times more efficient than standard NeRF generators for $1024^2$ images. Unlike [HyperNeRFGAN](8765-hypernerfgan.md) and [Latent-NeRF](9110-latent-nerf.md), it explicitly conditions the NeRF on style vectors derived from a mapping network, allowing fine-grained appearance control while maintaining 3D geometry.

### [HyperNeRFGAN](8765-hypernerfgan.md)
A generative model using a hypernetwork to produce the weights of a simplified NeRF target network, trained with the StyleGAN2 objective. It solves 3D-aware generation when camera positions are unavailable by removing viewing direction inputs from the NeRF. Unlike siblings like GRAF and $\pi$-GAN that condition SIREN networks, it directly generates NeRF weights via a hypernetwork, avoiding complex conditioning mechanisms.

### [Latent-NeRF](9110-latent-nerf.md)
Optimizes a NeRF to render 2D feature maps directly in the latent space of a pretrained autoencoder (e.g., Stable Diffusion), rather than in RGB space. This avoids the computational burden of encoding rendered RGB images at each guidance step during score distillation. By operating in compact latent space, it enables text-guided and shape-guided 3D generation with improved efficiency compared to RGB-space diffusion methods.

### [pi-GAN](10298-pi-gan.md)
A conditional NeRF model trained via GAN to learn unsupervised 3D representations from unposed 2D images. It distinguishes itself from sibling GRAF by replacing concatenation-based conditioning with a StyleGAN-inspired mapping network that uses Feature-wise Linear Modulation (FiLM) to condition SIREN layers, and by employing progressive growing for the discriminator. It outperformed GRAF in image quality on CelebA, Cats, and CARLA datasets.

### [GIRAFFE](11360-giraffe.md)
Represents scenes as compositions of $N$ entities (foreground objects and background), each modeled by a separate generative neural feature field and an affine transformation. This allows disentanglement of individual objects' shapes and appearances from the background without explicit supervision, enabling generation of complex multi-object scenes from unposed images. It distinguishes itself from single-field models like [GRAF](9571-graf.md) or [pi-GAN](10298-pi-gan.md) by explicitly modeling scene compositionality, allowing independent control over pose, shape, and appearance of each entity.

### [Generative Latent Optimization](11963-generative-latent-optimization.md)
A training procedure where a set of randomly sampled latent codes is jointly optimized with the generator's parameters to minimize reconstruction loss against input images. It differs from standard GANs by omitting the discriminator, functioning as a discriminator-less GAN. Unlike sibling methods that use latent codes primarily for conditioning or editing, GLO treats latent codes as learnable parameters optimized alongside network weights.

### [Adversarial Training (GAN)](14030-adversarial-training-gan.md)
Integrates GANs into volume rendering to improve photorealism and reduce artifacts by learning generative capabilities that standard differentiable rendering lacks. It distinguishes itself from pure differentiable rendering by introducing a discriminator that classifies rendered images as real or fake, providing a non-pixel-wise loss signal for high-frequency detail. Unlike methods optimizing only pixel-wise errors, it explicitly models the distribution of real images, helping generalization on unseen inputs.

### NeRFFaceShop
A 3D-aware generative model that produces animatable and relightable human heads by training on large-scale in-the-wild videos [S1]. It deforms feature maps rather than 3D points so lighting and expression changes stay consistent during motion [S1]. It builds on a tri-plane generator, introduces a unified animation and lighting representation, extracts expression coefficients from video to learn a detailed animation space, and enables smooth, controllable head motion and relighting across humans and even nonhuman domains [S1].

### UPST-NeRF
A method for 3D photorealistic style transfer that leverages a hypernetwork to control features of style images as latent codes for scene stylization [S2]. HyperNet takes features extracted by StyleEncoder with VGG as input to update the weights of HyperLiner, followed by modifying RGBNet information to update the scene style [S2]. It also trains a 2D PST network for more realistic scene presentation [S2].

### ARF
Introduces a nearest neighbor feature matching loss to impart detailed style structures onto the original NeRF [S2]. It employs a deferred back-propagation technique to optimize with full-resolution images, overcoming GPU memory constraints [S2].

### StyleNeRF / GIRAFFE HD
Retain 3D controllability of GIRAFFE while generating higher quality/resolution images (>512x512) using the StyleGAN2 architecture [S3].

## Background
Generative NeRF models emerged from the convergence of radiance fields and 3D-aware generative models [G]. Early works demonstrated that NeRFs could be conditioned on latent codes to generate diverse 3D-consistent images from unposed 2D datasets [S1, S3]. The field expanded to include diffusion-based guidance via [Latent-NeRF](9110-latent-nerf.md) and [NeRDi](9112-nerdi.md) for text-to-3D generation, and compositional models like [GIRAFFE](11360-giraffe.md) for multi-object scenes [S1]. Recent developments focus on efficiency (e.g., [StyleNeRF](8659-stylenerf.md), [HyperNeRFGAN](8765-hypernerfgan.md)) and high-resolution synthesis (e.g., GIRAFFE HD, NeRFFaceShop) [S2, S3].

## Sources
[S1] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S2] A survey on 3D editing based on NeRF and 3DGS, https://link.springer.com/article/10.1007/s11704-025-41176-9, fetched 2026-10-28
[S3] Semantically-aware Neural Radiance Fields for Visual Scene Understanding: A Comprehensive Review, https://link.springer.com/article/10.1007/s11263-025-02663-5, fetched 2026-10-27
