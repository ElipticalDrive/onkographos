# Multi-scale and Mip-aware Representations
## Overview
This family addresses aliasing artifacts and detail loss in standard NeRF when rendering at resolutions exceeding training inputs or viewing scenes at varying distances [G]. It distinguishes itself from baseline NeRF and sibling methods by explicitly modeling multi-scale frequency content or integrating supersampling into the volume rendering pipeline to guarantee anti-aliased, high-fidelity synthesis [G].
## Shared principles
Builds on the optimization principles of [Method-Specific Training Configurations](6267-method-specific-training-configurations.md) [G]. All variants minimize photometric error via gradient-based optimization of a radiance field, but diverge in how they handle spatial frequency scaling: either through continuous cone tracing, discrete texture-based mipmaps, or explicit high-resolution ray supersampling [G].
## Subtopics

### [Mip-NeRF Optimization and Activation Details](3409-mip-nerf-optimization-and-activation-details.md)
Defines hyperparameters and activation functions (shifted softplus, widened sigmoid) to stabilize optimization and prevent gradient vanishing or saturation artifacts. It distinguishes itself by using Integrated Positional Encoding (IPE) for continuous cone tracing and removing identity encoding concatenation. Choose this method when continuous anti-aliasing without discrete sampling overhead is required.

### [Tri-MipRF Training Configuration](11504-tri-miprf-training-configuration.md)
Replaces continuous MLP coordinate encoding with discrete, texture-based tri-planar mipmaps for efficient multi-scale rendering. It distinguishes itself by explicitly scaling the photometric loss by the pixel footprint area and using a higher learning rate for mipmap parameters. Choose this method when efficient, texture-based anti-aliasing for multi-resolution scenes is needed.

### [NeRF-SR Training Configuration](15560-nerf-sr-training-configuration.md)
Synthesizes high-resolution novel views from low-resolution inputs by optimizing a neural radiance field with explicit supersampling during rendering. It distinguishes itself by relying on discrete supersampling rays and a single MLP rather than cone tracing or multi-resolution hash grids. Choose this method when explicit super-resolution from low-resolution training data is the primary goal.

## Background
Originating from the need to handle the continuous nature of radiance fields at discrete pixel resolutions, these methods evolved from standard NeRF [G]. Mip-NeRF introduced cone tracing to approximate the integral over pixel footprints [G]. Tri-MipRF adapted this concept to discrete tri-planar representations [G]. NeRF-SR focused on explicit supersampling for super-resolution tasks [G].
## Sources
