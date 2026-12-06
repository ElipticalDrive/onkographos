# Two-Renderer Reconstruction Pipeline

Also called: Physical-Neural Renderer, Two-step rendering pipeline

## Overview
The Two-Renderer Reconstruction Pipeline is a differentiable inverse rendering method for translucent objects that decouples surface reflectance and subsurface scattering (SSS) into two distinct stages [S1]. It solves the problem of high memory and compute costs associated with full path tracing, and the inability of direct-only renderers to model SSS, by using a physically-based renderer for direct illumination and a neural network for the scattering effect [S1].

## How it works
**Inputs and Outputs:**
The method takes three input images: a flash image $I_f \in \mathbb{R}^{3\times256\times256}$, a no-flash image $I \in \mathbb{R}^{3\times256\times256}$, and a binary mask $M \in \mathbb{R}^{256\times256}$ [S1]. The output is the estimated scene parameters: depth map $D \in \mathbb{R}^{256\times256}$, normal map $N \in \mathbb{R}^{3\times256\times256}$, roughness map $R \in \mathbb{R}^{256\times256}$, spherical harmonics $sh \in \mathbb{R}^{3\times9}$, flashlight intensity $i \in \mathbb{R}^1$, extinction coefficient $\sigma_t \in \mathbb{R}^3$, volumetric albedo $\alpha \in \mathbb{R}^3$, and Henyey-Greenstein parameter $g \in \mathbb{R}^1$ [S1].

**Data Structures:**
The estimated parameters are stored as dense maps or vectors as defined above [S1]. The estimator is a deep convolutional neural network with one encoder and multiple heads [S1]. The neural renderer $f_n$ consists of three parts: a Surface encoder, a Scattering encoder, and a decoder [S1]. The Surface encoder takes the direct illumination image $\tilde{I}_d$ and the background image $B$ (masked-out version of $I_f$) [S1]. The Scattering encoder takes the illumination and SSS parameters [S1].

**Steps:**
1. **Estimation:** A deep convolutional neural network with one encoder and multiple heads estimates the parameters $D, N, R, sh, i, \sigma_t, \alpha, g$ from the input images $I_f, I, M$ [S1].
2. **Direct Illumination Rendering:** Compute the direct illumination image $\tilde{I}_d$ using a physically-based renderer $f_d$:
   $$ \tilde{I}_d = f_d(\tilde{D}, \tilde{N}, \tilde{R}, \tilde{i}, \tilde{sh}) $$
   where $f_d$ follows the implementation of [49] and has no trainable parameters [S1].
3. **Neural SSS Rendering:** Compute the final flash image $\tilde{I}_f$ using the neural renderer $f_n$:
   $$ \tilde{I}_f = f_n(\tilde{I}_d, \tilde{sh}, \tilde{i}, \tilde{\sigma}_t, \tilde{\alpha}, \tilde{g}, B) $$
   where $f_n$ consists of a Surface encoder, a Scattering encoder, and a decoder [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def two_renderer_pipeline(input_flash, input_no_flash, mask):
    # Step 1: Estimate parameters using a CNN with one encoder and multiple heads [S1]
    D, N, R, sh, i, sigma_t, alpha, g = estimator_network(input_flash, input_no_flash, mask)

    # Step 2: Compute direct illumination using a physically-based renderer [S1]
    I_d = physically_based_renderer(D, N, R, i, sh)

    # Extract background from flash image using mask
    B = input_flash * (1 - mask)

    # Step 3: Compute final image using neural renderer [S1]
    I_f = neural_renderer(I_d, sh, i, sigma_t, alpha, g, B)

    return I_f, D, N, R, sh, i, sigma_t, alpha, g

def estimator_network(I_f, I, M):
    # Standard CNN encoder processes concatenated inputs
    features = conv_encoder(torch.cat([I_f, I, M], dim=1))
    # Multiple heads decode specific parameters
    D = head_depth(features)
    N = head_normal(features)
    R = head_roughness(features)
    sh = head_sh(features)
    i = head_intensity(features)
    sigma_t = head_extinction(features)
    alpha = head_albedo(features)
    g = head_phase_g(features)
    return D, N, R, sh, i, sigma_t, alpha, g

def physically_based_renderer(D, N, R, i, sh):
    # Computes direct illumination using estimated geometry and material
    # Follows implementation of [49] [S1]
    return direct_lighting(D, N, R, i, sh)

def neural_renderer(I_d, sh, i, sigma_t, alpha, g, B):
    # Surface encoder maps direct illumination and background to features
    surf_feat = surface_encoder(torch.cat([I_d, B], dim=1))
    # Scattering encoder maps SSS parameters to features
    scat_feat = scattering_encoder(sh, i, sigma_t, alpha, g)
    # Decoder combines features to produce final flash image
    I_f = decoder(surf_feat, scat_feat)
    return I_f

# Helper definitions for standard operations
def conv_encoder(x): return x  # Standard convolutional feature extraction [G]
def head_depth(f): return f[..., 0:1]  # Depth head [G]
def head_normal(f): return f[..., 1:4]  # Normal head [G]
def head_roughness(f): return f[..., 4:5]  # Roughness head [G]
def head_sh(f): return f[..., 5:14]  # SH head [G]
def head_intensity(f): return f[..., 14:15]  # Intensity head [G]
def head_extinction(f): return f[..., 15:18]  # Extinction head [G]
def head_albedo(f): return f[..., 18:21]  # Albedo head [G]
def head_phase_g(f): return f[..., 21:22]  # Phase g head [G]
def direct_lighting(D, N, R, i, sh): return i * sh  # Simplified direct lighting [G]
def surface_encoder(x): return x  # Surface feature extraction [G]
def scattering_encoder(sh, i, sigma_t, alpha, g): return sigma_t  # Scattering feature extraction [G]
def decoder(surf_feat, scat_feat): return surf_feat + scat_feat  # Final image synthesis [G]
```

**Parameters:**
Typical input resolution is $256 \times 256$ [S1]. Spherical harmonics dimension is 9 [S1].

**Edge Cases:**
The background image $B$ must be masked out from the flash image to provide high-frequency illumination information without the object's direct reflection [S1].

## Subtopics

### Refractive Index Tomography using Neural Fields
Uses neural fields for tomography, focusing on refractive index rather than SSS parameters [G]. [Link](4146-refractive-index-tomography-using-neural-fields.md)

### VDN-NeRF
Optimizes a single neural volume, unlike the two-stage separation [G]. [Link](7383-vdn-nerf.md)

### Inverse Rendering and Optical Properties
General inverse rendering, may not use the specific two-step physical-neural decoupling [G]. [Link](7914-inverse-rendering-and-optical-properties.md)

### Planar Reflection-Aware NeRF
Focuses on planar reflections, not SSS [G]. [Link](8312-planar-reflection-aware-nerf.md)

### Neural Radiative Transfer via Physics-Informed Optimization
Uses physics-informed optimization within a single neural field framework [G]. [Link](10842-neural-radiative-transfer-via-physics-informed-optimization.md)

### Neural Illumination Fields (NeIF)
Focuses on illumination estimation, not necessarily the two-step SSS decoupling [G]. [Link](10930-neural-illumination-fields-neif.md)

### Multi-Sensor and Physical Priors
Uses multi-sensor data, not specifically the two-renderer pipeline [G]. [Link](11031-multi-sensor-and-physical-priors.md)

## Operating characteristics
The method avoids the high memory and compute cost of full path tracing by using a neural renderer for SSS [S1]. The physically-based renderer $f_d$ has no trainable parameters, reducing the optimization burden [S1]. The neural renderer $f_n$ is trained to mimic SSS effects [S1]. Performance details such as specific hardware or resolution scaling beyond $256 \times 256$ are not given in the sources.

## Background
The method was proposed in "Inverse Rendering of Translucent Objects using Physical and Neural Renderers" [S1]. It builds on advances in image-to-image translation and neural networks for adding indirect illumination [S1].

## Sources
[S1] Inverse Rendering of Translucent Objects using Physical and Neural Renderers, https://doi.org/10.1109/cvpr52729.2023.01204, fetched 2026-10-26
