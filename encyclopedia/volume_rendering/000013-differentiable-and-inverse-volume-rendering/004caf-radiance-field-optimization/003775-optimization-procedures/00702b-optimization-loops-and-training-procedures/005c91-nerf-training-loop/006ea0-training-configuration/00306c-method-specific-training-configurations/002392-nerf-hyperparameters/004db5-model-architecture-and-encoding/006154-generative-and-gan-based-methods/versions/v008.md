# Generative and GAN-Based Methods


## Overview
Generative and GAN-Based Methods synthesize novel 3D scenes or objects by training a Neural Radiance Field (NeRF) or occupancy field to match the distribution of a pretrained 2D Generative Adversarial Network (GAN) [S1]. Unlike inverse rendering methods that reconstruct a specific static scene from images, these methods generate new instances by sampling latent codes [S1].

## Shared principles
The family shares a core architecture where a generator network $g_\theta$ maps 3D coordinates, view directions, and latent codes to radiance field properties, trained against a discriminator [Generative Occupancy Fields (GOF)](15773-generative-occupancy-fields-gof.md).

### Generator and Discriminator
The generator $g_\theta$ predicts volume density $\sigma$ (or alpha $\alpha$) and color $\mathbf{c}$ [S1, Lifting 2D GAN to 3D Radiance Field](18126-lifting-2d-gan-to-3d-radiance-field.md), [Generative Occupancy Fields (GOF)](15773-generative-occupancy-fields-gof.md). It is conditioned on a latent code $z$ sampled from a distribution $p_z$ (typically Gaussian) and camera pose parameters [S1, Lifting 2D GAN to 3D Radiance Field](18126-lifting-2d-gan-to-3d-radiance-field.md), [Generative Occupancy Fields (GOF)](15773-generative-occupancy-fields-gof.md). The discriminator is a 2D CNN that classifies rendered images as real or fake [Generative Occupancy Fields (GOF)](15773-generative-occupancy-fields-gof.md).

### Adversarial Loss
Training uses adversarial objectives to align the radiance field with the 2D GAN distribution [Generative Occupancy Fields (GOF)](15773-generative-occupancy-fields-gof.md). The formulation uses the softplus function $f(u) = -\log(1 + \exp(-u))$ [Generative Occupancy Fields (GOF)](15773-generative-occupancy-fields-gof.md):
$$ \mathcal{L}_{GAN} = \mathbb{E}[f(D(G(z)))] + \mathbb{E}[f(-D(I_{real}))] $$

### Volumetric Rendering
Images are rendered via alpha composition along rays [S1, Lifting 2D GAN to 3D Radiance Field](18126-lifting-2d-gan-to-3d-radiance-field.md), [Generative Occupancy Fields (GOF)](15773-generative-occupancy-fields-gof.md):
$$ \tilde{C}(r, z) = \sum_{i=1}^{N} \alpha_\theta(x_i, z) \left( \prod_{j<i} (1 - \alpha_\theta(x_j, z)) \right) c_\theta(x_i, d, z) $$
where $\alpha_\theta$ is related to density $\sigma_\theta$ and step size $\delta_i$ by $\alpha_\theta = 1 - \exp(-\sigma_\theta \delta_i)$, though GOF treats $\alpha_\theta$ directly as occupancy [Generative Occupancy Fields (GOF)](15773-generative-occupancy-fields-gof.md).

## Subtopics

### [Generative Occupancy Fields (GOF)](15773-generative-occupancy-fields-gof.md)
GOF reinterprets alpha values as occupancy to locate surfaces via root-finding, solving the diffused surface problem in prior generative radiance fields [Generative Occupancy Fields (GOF)](15773-generative-occupancy-fields-gof.md). It transitions from cumulative rendering to surface-point rendering to mitigate sparse gradient convergence issues [Generative Occupancy Fields (GOF)](15773-generative-occupancy-fields-gof.md). Unlike [Lifting 2D GAN to 3D Radiance Field](18126-lifting-2d-gan-to-3d-radiance-field.md) which predicts volume densities for arbitrary poses, GOF explicitly models compact surfaces [Generative Occupancy Fields (GOF)](15773-generative-occupancy-fields-gof.md).

### [Lifting 2D GAN to 3D Radiance Field](18126-lifting-2d-gan-to-3d-radiance-field.md)
This method distills 3D structural knowledge from a pretrained 2D GAN (StyleGAN2) into a shared conditional NeRF [Lifting 2D GAN to 3D Radiance Field](18126-lifting-2d-gan-to-3d-radiance-field.md). It solves the problem of generating photorealistic 3D objects with arbitrary poses for data augmentation by jointly optimizing NeRF parameters and latent codes for all objects simultaneously (Global Optimization) [Lifting 2D GAN to 3D Radiance Field](18126-lifting-2d-gan-to-3d-radiance-field.md). Unlike naive isolated NeRF reconstruction, it leverages category-level inductive biases from the 2D GAN [Lifting 2D GAN to 3D Radiance Field](18126-lifting-2d-gan-to-3d-radiance-field.md).

### Lift3D
**Definition:** An inverted 2D-to-3D generation framework that synthesizes 3D training data by lifting a pretrained 2D GAN to a 3D generative radiance field, achieving high-resolution synthesis and accurate 3D annotations [S1].
**Steps:**
1. Use a well-disentangled 2D GAN (StyleGAN2) to generate multi-view images with corresponding pseudo pose annotations [S1].
2. Lift the generated multi-view images to a 3D representation using NeRF reconstruction [S1].
3. Distill from the pretrained 2D GAN to achieve high-quality synthesis comparable to SOTA 2D generative models [S1].
4. Decouple 3D generation from generative image synthesis to generate images tightly aligned with sampling labels [S1].
5. Synthesize images in any resolution by accumulating single-ray evaluation, avoiding 2D upsamplers [S1].
**Parameters:** Latent code $z \sim \mathcal{N}(0, I)$ with dimension $\mathbb{R}^{512}$ [S1].
**Comparison:** Unlike previous 3D GANs that rely on a 2D upsampler and suffer from trade-offs between high-resolution synthesis and 3D consistency, Lift3D inverts the pipeline to 2D-to-3D, allowing arbitrary rendering resolution and object pose sampling [S1].

## Background
The field emerged from the need to generate diverse 3D data for downstream tasks like autonomous driving perception, where labeled 3D data is scarce [S1]. Early 3D GANs suffered from fixed output resolutions and lack of explicit 3D supervision [S1]. Lift3D [S1] inverts the generation pipeline, while GOF introduces occupancy-based surface rendering. These methods are primarily used for data augmentation in 3D object detection [S1, Lifting 2D GAN to 3D Radiance Field](18126-lifting-2d-gan-to-3d-radiance-field.md).

## Sources
[S1] Lift3D: Synthesize 3D Training Data by Lifting 2D GAN to 3D Generative Radiance Field, https://doi.org/10.1109/cvpr52729.2023.00040, fetched 2026-10-29
