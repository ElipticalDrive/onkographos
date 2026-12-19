# Multi-scale and Mip-aware Representations


## Overview
This family encompasses training configurations designed to mitigate aliasing and resolution artifacts in Neural Radiance Fields (NeRF) by explicitly accounting for the spatial footprint of rendered pixels or by decoupling training resolution from input resolution [G]. Unlike standard NeRF training which assumes point-wise sampling, these methods integrate over conical frustums or utilize high-resolution network queries supervised by low-resolution inputs to recover high-frequency details [G].

## Shared principles
The methods in this family share the fundamental goal of minimizing the photometric error between rendered images and ground truth inputs via gradient descent [G]. All methods utilize differentiable volume rendering to compute gradients with respect to the neural network parameters [G]. Common structural elements include the use of Multi-Layer Perceptrons (MLPs) to map spatial coordinates and viewing directions to density and color, and the use of ray sampling strategies to query these networks [G]. However, the specific activation functions, sampling densities, loss formulations, and optimizer settings vary significantly to address artifacts like aliasing, dark pixels, or memory constraints [G].

## Subtopics

### [Mip-NeRF Optimization and Activation Details](3409-mip-nerf-optimization-and-activation-details.md)
Addresses aliasing through cone-based integration and specific activation functions (shifted softplus, widened sigmoid) to stabilize optimization of Integrated Positional Encoding features.

### [Tri-MipRF Training Configuration](11504-tri-miprf-training-configuration.md)
Uses orthogonal tri-planes with multi-scale mipmap encoding and scales photometric loss by pixel footprint area ("area loss") to achieve anti-aliased reconstruction.

### [NeRF-SR Training Configuration](15560-nerf-sr-training-configuration.md)
Enhances resolution by optimizing the network directly at high resolutions using low-resolution input images, relying on supersampling and optional post-processing refinement.

## Background
The concept of mip-aware rendering originates from the need to handle the frequency content of rendered pixels relative to the sampling rate, a problem well-known in computer graphics [G]. Mip-NeRF introduced the integration of positional encoding over conical frustums to provide anti-aliasing [G]. Subsequent works like Tri-MipRF and NeRF-SR adapted these principles to differentiable rendering pipelines, often leveraging efficient GPU-based texture sampling or specific loss scaling to maintain performance while improving visual fidelity [G].

## Sources
