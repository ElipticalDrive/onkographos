# Latent Space Representation


## Overview
Latent Space Representation methods predict 3D Gaussian parameters via a neural network conditioned on input views, encoding scene information into a compact latent space before decoding explicit geometry . Unlike sibling methods that may rely on dense view-aligned primitives or direct pixel-wise regression, this family emphasizes a structured intermediate representation (tokens or grids) to ensure global consistency and computational efficiency [G].

## Shared principles
See [Feed-forward and Generalizable Prediction](15832-feed-forward-and-generalizable-prediction.md) for the family's shared mechanism, terms, and mathematical formulation [G].

## Subtopics

### [GlobalSplat](16571-globalsplat.md)
Aggregates multi-view inputs into a compact, global latent representation of learnable tokens before decoding explicit 3D geometry, preventing representation bloat and ensuring global consistency with a fixed Gaussian budget. Choose when a strict, view-invariant budget is required regardless of input view count.

### [CodecSplat](18143-codecsplat.md)
Encodes an intermediate 2D Gaussian-generation feature into an entropy-coded scene bitstream, placing the coding bottleneck before the 2D-to-3D mapping to achieve KB-level scene sizes. Choose when storage efficiency and compression are prioritized over direct latent token decoding.

### [latentSplat](18652-latentsplat.md)
Predicts semantic 3D Gaussians in a latent space where each Gaussian stores distributions (mean and variance) for its spherical harmonic coefficients, allowing sampling of specific instances for rendering. Choose when modeling uncertainty and generative sampling from two reference views is required.

## Background
Originating from the need for generalizable, feed-forward 3D reconstruction, this approach adapts latent variable models to the 3D Gaussian Splatting framework [G]. It addresses the inefficiency of storing large numbers of explicit primitives by compressing scene information into a lower-dimensional latent space [G].

