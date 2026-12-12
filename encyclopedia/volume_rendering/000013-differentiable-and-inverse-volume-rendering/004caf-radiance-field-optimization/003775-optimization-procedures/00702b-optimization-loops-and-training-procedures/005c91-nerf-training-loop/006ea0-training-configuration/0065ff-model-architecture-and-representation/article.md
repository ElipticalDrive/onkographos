# Model Architecture and Representation
## Overview
This family defines the neural network structures and data representations used to encode 3D scenes for differentiable volume rendering [G]. It solves the problem of mapping continuous 3D coordinates to physical properties (density, color, attenuation) required for ray marching [G]. Unlike standard NeRF which uses a dense MLP for all properties, this family includes methods that condition on input images [PixelNeRF](7471-pixelnerf.md), model physical X-ray absorption [Attenuation Field](9639-attenuation-field.md), or use tensor decompositions for efficiency [TensoRF Training Configuration](18549-tensorf-training-configuration.md) [G].

## Shared principles
All methods in this family map a 3D spatial coordinate $\mathbf{x}$ to a scalar or vector output via a neural network $f_\theta$ [G]. The input $\mathbf{x}$ is typically transformed using sinusoidal positional encoding $\gamma(\mathbf{x})$ to handle high-frequency details [G]. The network output is integrated along camera rays using volume rendering techniques (alpha compositing or Beer-Lambert integration) to produce 2D image observations [G].

## Subtopics

### [PixelNeRF](7471-pixelnerf.md)
Predicts a NeRF conditioned on input images using a feature volume. Sets itself apart by enabling feed-forward novel view synthesis from sparse views without per-scene optimization. Choose when generalizing to unseen scenes from few images is required.

### [Attenuation Field](9639-attenuation-field.md)
Maps coordinates to attenuation coefficients $\mu$ for X-ray reconstruction. Sets itself apart by modeling absorption via the Beer-Lambert Law rather than emitted light. Choose for medical/industrial X-ray volume reconstruction.

### [TensoRF Training Configuration](18549-tensorf-training-configuration.md)
Uses tensor-decomposed feature grids for density and appearance. Sets itself apart by using explicit volumetric regularization and corrected density initialization to prevent overfitting in sparse views. Choose for efficient sparse-view volumetry.

## Background
The concept of neural radiance fields was introduced by Mildenhall et al. in 2020 [G]. [PixelNeRF](7471-pixelnerf.md) extended this to few-shot learning. [Attenuation Field](9639-attenuation-field.md) adapts the framework for X-ray physics. [TensoRF Training Configuration](18549-tensorf-training-configuration.md) introduces tensor factorization for efficiency.

## Sources
