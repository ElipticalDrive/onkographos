# Filtered Backprojection and Adjoint Methods

## Overview
This family encompasses methods that reconstruct a 3D volume from 2D projections by applying a frequency-domain filter to the sinogram data followed by a back-projection step, or by using the back-projection operator as the adjoint gradient for iterative optimization [G]. It solves the inverse problem of determining the internal density distribution from external line integrals [G]. It is distinguished from iterative solvers by its direct, closed-form (or semi-direct) nature for analytic methods, and from differentiable rendering by its specific focus on the mathematical adjoint $\mathcal{P}^T$ for gradient computation in reconstruction contexts [G].

## Shared principles
Builds on [Tomographic reconstruction as inverse rendering](45-tomographic-reconstruction-as-inverse-rendering.md).

## Subtopics

### [Back-projection](2450-back-projection.md)
Back-projection is the adjoint operator $\mathcal{P}^T$ of the forward projection $\mathcal{P}$, used to map 2D projection data (sinograms) back into a 3D volume space. It serves as the core accumulation step in both analytic reconstruction (e.g., Filtered Back-Projection) and differentiable inverse rendering, where it computes the gradient of the projection loss with respect to the volume estimate. Unlike forward projection which integrates along rays, back-projection scatters detector values into volume voxels along the corresponding ray paths. It is distinguished from its sibling [FastFDK](3315-fastfdk.md) by its general definition as the mathematical transpose, whereas FastFDK is a specific optimized approximation for cone-beam geometry [G].

### [FastFDK](3315-fastfdk.md)
FastFDK is a closed-form analytical reconstruction algorithm for cone-beam computed tomography (CT) that transforms 2D projection data into a 3D volume by filtering the sinogram and performing weighted backprojection. It solves the problem of reconstructing a 3D density field from a series of 2D X-ray projections acquired during a rotational scan, specifically addressing the geometric divergence of cone beams which simple 2D Filtered Backprojection (FBP) cannot handle. What sets it apart from its siblings, such as [Back-projection](2450-back-projection.md) (which lacks filtering) and [Coupled Optimization](20753-coupled-optimization.md) (which is iterative), is that FastFDK provides a direct, non-iterative solution with the shortest inference times among reconstruction methods, though it is susceptible to streaking artifacts in hard tissues and noise in soft tissues. It builds on [Filtered Backprojection and Adjoint Methods](19895-filtered-backprojection-and-adjoint-methods.md) by implementing the specific cone-beam weighting and ramp filtering required for accurate 3D reconstruction.

### [Coupled Optimization](20753-coupled-optimization.md)
Coupled Optimization is a tomographic reconstruction method that reconstructs fluid density and velocity fields by jointly optimizing for target image fidelity and physical transport consistency. It solves temporal incoherence in reconstruction by coupling the optimization of consecutive time steps through transport losses, significantly reducing transport error compared to forward-only reconstruction. It builds on [Filtered Backprojection and Adjoint Methods](19895-filtered-backprojection-and-adjoint-methods.md) by replacing analytic back-projection with iterative gradient-based updates that enforce physical advection constraints.

### Tomographic Reconstruction
#### definition
- [S1, unofficial] A method to reconstruct an image from its tomographic scans (projections), producing a result that may be blurry-filtered compared to the original.
#### step
- [S1, unofficial] Call reconstruct with scan data, width, and height to produce the destination image.
- [S1, unofficial] For overscanned reconstruction, call reconstruct_overscan with additional x_over and y_over parameters, then trim the result to the original dimensions.
#### number
- [S1, unofficial] RMS error between source and reconstructed image is between 59.0 and 61.0 for a 35x40 ray/angle configuration, attributed to the blurry-filtered nature of the reconstruction.
#### comparison
- [S1, unofficial] Reconstruction produces a blurry-filtered version of the original, resulting in higher RMS error compared to a perfect reconstruction, but better than a blank image baseline.

## Background
The method originates from the mathematical theory of the Radon transform and the Central Slice Theorem, which establishes that the 1D Fourier transform of a projection is a slice through the 2D Fourier transform of the object [G]. Filtered Backprojection (FBP) was developed as the inverse of the Radon transform, requiring a ramp filter in the frequency domain to correct for the $1/|\omega|$ blurring inherent in simple backprojection [S1, unofficial]. The video source notes that the filter is applied before summing across angles, and that the ramp filter can be built algebraically to avoid numerical inversion singularities [S1, unofficial]. Wikipedia identifies FBP as a relatively noisy approach compared to iterative statistical methods [S1, unofficial]. The adjoint formulation $\mathcal{P}^T$ generalizes this backprojection step for use in differentiable rendering and iterative optimization loops [G].

## Sources
[S1] simon-frankau/rediscovering-tomography, https://github.com/simon-frankau/rediscovering-tomography, fetched 2026-10-26 (unofficial)
