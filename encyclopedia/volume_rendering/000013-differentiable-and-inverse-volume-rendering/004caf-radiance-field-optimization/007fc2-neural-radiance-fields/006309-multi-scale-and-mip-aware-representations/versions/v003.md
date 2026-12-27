# Multi-scale and Mip-aware Representations
## Overview
This family encompasses training configurations for neural radiance fields that explicitly address aliasing and multi-scale reconstruction artifacts through specialized input encodings, activation functions, or supersampling strategies [G]. It distinguishes itself from standard NeRF configurations by modifying the optimization loop to handle frequency content and resolution mismatches, rather than relying solely on geometric primitives [G]. It builds on [Method-Specific Training Configurations](6267-method-specific-training-configurations.md) [G].
## Shared principles
Builds on [Method-Specific Training Configurations](6267-method-specific-training-configurations.md), which defines the shared optimization and rendering principles for this family [G].
## Subtopics

### [Mip-NeRF Optimization and Activation Details](3409-mip-nerf-optimization-and-activation-details.md)
Defines the specific hyperparameters, activation functions, and input preprocessing steps used to train Mip-NeRF and JaxNeRF models [G]. It sets itself apart from standard NeRF configurations by replacing the identity concatenation in MLP inputs with pure Integrated Positional Encoding (IPE), using shifted softplus and widened sigmoid activations for density and color respectively, and employing a specific warmup learning rate schedule [G]. Choose this when training stability and avoiding catastrophic failure in density prediction are priorities [G]. See [Mip-NeRF Optimization and Activation Details](3409-mip-nerf-optimization-and-activation-details.md).

### [NeRF-SR Training Configuration](15560-nerf-sr-training-configuration.md)
Enhances the resolution of Neural Radiance Fields by integrating a supersampling strategy directly into the volume rendering process, allowing the network to learn high-frequency details from low-resolution inputs without requiring high-resolution ground truth [G]. It distinguishes itself from standard NeRF by explicitly modeling the camera's point spread function during training to prevent aliasing, and from post-hoc upsampling methods by maintaining 3D consistency through differentiable rendering at multiple scales [G]. Choose this when recovering fine-grained texture details from low-resolution inputs while preserving 3D consistency [G]. See [NeRF-SR Training Configuration](15560-nerf-sr-training-configuration.md).

### [Tri-MipRF Training Configuration](11504-tri-miprf-training-configuration.md)
Optimizes a tri-plane based radiance field representation to achieve anti-aliased novel view synthesis by explicitly modeling multi-scale features [G]. It distinguishes itself from standard NeRF training by replacing the single-resolution MLP coordinate encoding with a learnable tri-plane mipmap structure, allowing the network to adaptively select the appropriate frequency detail based on the ray's footprint [G]. Choose this for efficient multi-scale feature modeling and explicit anti-aliasing in high-frequency scenes [G]. See [Tri-MipRF Training Configuration](11504-tri-miprf-training-configuration.md).

## Background
Mip-aware representations address aliasing artifacts inherent in standard NeRF training when scenes are viewed at varying scales or resolutions [G]. Mip-NeRF introduced integrated positional encoding to address this [3409-mip-nerf-optimization-and-activation-details.md]. NeRF-SR extends this concept to super-resolution tasks [15560-nerf-sr-training-configuration.md]. Tri-MipRF introduces explicit mipmap structures for efficient anti-aliasing [11504-tri-miprf-training-configuration.md].
## Sources
