# Gradient Estimation and Smoothing


## Overview
Gradient Estimation and Smoothing covers methods to compute gradients for volume rendering, either in projection space (GFR) or volume space (GFS) [S1, unofficial]. This family sets itself apart from [Reparameterization Estimators](6499-reparameterization-estimators.md) by smoothing the integrand or approximating gradients via loss-aware filters rather than relying on the reparameterization trick, and from [Likelihood-Ratio Gradient Estimator](23160-likelihood-ratio-gradient-estimator.md) by using spatial or convolutional smoothing instead of likelihood ratios [6449-smooth-gradient-estimation-via-convolution.md, 6784-non-local-approximated-gradients.md, 7600-axis-aligned-neighbor-smoothing.md, 13139-trous-cross-bilateral-filtering.md].

## Shared principles

## Subtopics

### [Smooth Gradient Estimation via Convolution](6449-smooth-gradient-estimation-via-convolution.md)
Smooth Gradient Estimation via Convolution enables the differentiation of the rendering equation by smoothing the integrand via convolution with a kernel, allowing the differential operator to move inside the integral via Leibniz's rule. It solves the problem of discontinuous integrands where naive automatic differentiation yields zero gradients almost everywhere (plateaus) except at exact overlaps, causing optimization to fail to converge. It sets itself apart from its siblings by explicitly enforcing smoothness through convolution to permit the exchange of differentiation and integration, whereas [Non-local Approximated Gradients](6784-non-local-approximated-gradients.md) approximates gradients using differential filters on rendered images and [Axis-Aligned Neighbor Smoothing](7600-axis-aligned-neighbor-smoothing.md) uses local neighbor averaging [6449-smooth-gradient-estimation-via-convolution.md, 6784-non-local-approximated-gradients.md].

### [Non-local Approximated Gradients](6784-non-local-approximated-gradients.md)
Non-local approximated gradients are a technique for differentiable rendering that approximates the gradient of the rendering integrand with respect to geometric parameters by incorporating gradients backpropagated from a loss function. Unlike standard differentiable rendering methods that rely on local geometric derivatives, this approach aims to provide non-zero, directed gradients that guide optimization away from local minima by leveraging the specific optimization objective (e.g., image reconstruction).

### [Axis-Aligned Neighbor Smoothing](7600-axis-aligned-neighbor-smoothing.md)
Axis-Aligned Neighbor Smoothing is a weighted smoothing filter that averages color values along a single axis using depth, normal, and color similarity to preserve edges and reduce noise. It differs from [Smooth Gradient Estimation via Convolution](6449-smooth-gradient-estimation-via-convolution.md) by restricting the kernel to a single axis and using feature-aware weights, and from [Non-local Approximated Gradients](6784-non-local-approximated-gradients.md) by its strict axis-aligned locality and reliance on explicit geometric buffers.

### [À-trous Cross-Bilateral Filtering](13139-trous-cross-bilateral-filtering.md)
À-trous cross-bilateral filtering is a spatial filtering technique applied to gradients and their associated first and second moment buffers in inverse rendering, implemented as a sequence of à-trous filters to enable fast optimization on regular 2D or 3D grids. It differs from standard bilateral filters by using parameter values $\theta$ rather than gradient values for the data term, which prevents over-smoothing across edges while leveraging the lower noise and dynamic range of parameters. Unlike [Smooth Gradient Estimation via Convolution](6449-smooth-gradient-estimation-via-convolution.md) which uses fixed convolution kernels, this method adapts weights based on parameter similarity, and unlike [Non-local Approximated Gradients](6784-non-local-approximated-gradients.md) which approximates gradients via differential filters, it explicitly smooths the optimization state variables.

### Gradient-Based Rendering
Gradient-based rendering was introduced for homogeneous participating media by Gruson et al., taking advantage of the smoothness characteristics of rendered participating media [S2]. Four different gradient-based estimation methods were introduced: point to point, point to beam, beam to beam, and beam to light plane [S2]. With gradient domain rendering, smoother results are obtained than the original method [S2]. More recently, a deep learning based reconstruction approach for participating media has been proposed, yielding a better reconstruction solution than Poisson reconstruction [S2].

## Background
Gradient estimation for volume rendering was formalized in methods operating in either projection space (GFR) or volume space (GFS) [S1, unofficial]. In projection space, gradient components parallel to the viewing direction are scaled with $\cos\theta$ and $\sin\theta$ [S1, unofficial]. Gradient-based rendering for homogeneous participating media was introduced by Gruson et al., leveraging the smoothness characteristics of rendered media [S2]. Four estimation variants were proposed: point to point, point to beam, beam to beam, and beam to light plane [S2]. Gradient domain rendering yields smoother results than the original method [S2]. Deep learning based reconstruction for participating media has since been proposed, outperforming Poisson reconstruction [S2]. In view synthesis, methods like VGOS apply gradient-related loss terms (CAVS, DS) alongside photometric loss to improve reconstruction [S3].

## Sources
[S1] GPU-Accelerated D2VR, https://doi.org/10.2312/vg/vg06/023-030, fetched 2026-10-26 (unofficial)
[S2] A survey on rendering homogeneous participating media, https://doi.org/10.1007/s41095-021-0249-1, fetched 2026-10-26
[S3] VGOS: Voxel Grid Optimization for View Synthesis from Sparse Inputs, https://doi.org/10.24963/ijcai.2023/157, fetched 2026-10-26
