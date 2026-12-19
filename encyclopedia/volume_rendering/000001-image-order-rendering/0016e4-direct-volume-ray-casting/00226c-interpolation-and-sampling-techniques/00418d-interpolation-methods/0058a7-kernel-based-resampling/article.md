# Kernel-based Resampling

Also called: Kernel Interpolation, Convolution-based Interpolation, Filter-based Resampling

## Overview
Kernel-based resampling reconstructs a continuous scalar field $V(\mathbf{p})$ from discrete voxel samples $V_i$ by convolving the data with a translation-invariant kernel $h(\mathbf{x})$ [G]. This family solves the problem of discretization artifacts, such as staircasing and aliasing, inherent in nearest-neighbor sampling by providing continuous, higher-order reconstructions [G]. It is distinguished from spatial domain approximations like [Linear Interpolation](14935-linear-interpolation.md) or [Shape-Based Interpolation](10499-shape-based-interpolation.md) by its explicit formulation as a weighted sum of neighbor values using a defined kernel function, which may operate in either the spatial or frequency domain to balance quality and efficiency [G].

## Shared principles
See [Interpolation and Sampling Techniques](2787-interpolation-and-sampling-techniques.md) for the family's shared principles.

The family operates on the principle that a continuous function $V(\mathbf{p})$ is reconstructed from discrete samples $V_i$ at grid positions $\mathbf{p}_i$ using a translation-invariant kernel $h(\mathbf{x})$ [G]. The core mechanism involves three steps: query positioning to determine the continuous coordinate $\mathbf{p}$ along the viewing ray $r(t) = \mathbf{o} + t\mathbf{d}$; coordinate transformation to map world-space or camera-space coordinates to the volume's local coordinate system; and kernel and weight application to compute weights $w_i(\mathbf{p})$ based on the distance between $\mathbf{p}$ and sample centers $\mathbf{p}_i$ [G].

For a query point $\mathbf{p}$, the interpolated value is computed as a weighted sum:

$$
V(\mathbf{p}) = \sum_{i} \sum_{j} \sum_{k} V(x_i, y_j, z_k) \cdot h_x(x_i - x_p) \cdot h_y(y_j - y_p) \cdot h_z(z_k - z_p)
$$

where $(x_i, y_j, z_k)$ are the integer grid coordinates of the neighboring voxels within the kernel's support [G]. The kernel $h$ is typically separable in 3D, decomposing the 3D convolution into three 1D convolutions along the axes, which reduces computational complexity from $O(N^3)$ to $O(N)$ per query point where $N$ is the support radius [G].

Key properties of the kernel $h$ include:
1. **Symmetry:** $h(\mathbf{x}) = h(-\mathbf{x})$, ensuring no phase shift in the reconstructed signal [G].
2. **Normalization:** $\sum h = 1$ (or $\int h = 1$ in continuous domain), preserving the mean intensity of the volume [G].
3. **Compact Support:** The kernel is zero outside a finite radius $R$, limiting the number of neighbors required for interpolation and bounding computational cost [G].

The choice of kernel determines the frequency response [G]. Ideal reconstruction requires the sinc function, but its infinite support makes it impractical [G]. Practical kernels truncate or window the sinc function, or use polynomial approximations, introducing trade-offs between aliasing, ringing (Gibbs phenomenon), and blurring [G].

## Subtopics

### [Interpolation Schemes for Volume Rendering](817-interpolation-schemes-for-volume-rendering.md)
General schemes that reconstruct continuous fields from discrete samples using translation-invariant kernels, encompassing both spatial and frequency domain methods to achieve varying quality and efficiency levels.

### [Lanczos Resampling](11246-lanczos-resampling.md)
Uses a limited Sinc function (product of two sincs) truncated to a finite support. Chosen for higher quality than linear/cubic with sharper edges than Gaussian, at the cost of potential ringing artifacts [G].

### [Interpolation Functions for Resampling](15932-interpolation-functions-for-resampling.md)
Focuses on estimating geometric feature positions (e.g., step edges) by analyzing the resampled signal, prioritizing trade-offs between noise sensitivity and edge location error over pure frequency-domain optimization.

### [Windowed Sinc Interpolation](18705-windowed-sinc-interpolation.md)
Approximates the ideal sinc filter by multiplying it with a window function (e.g., cosine bell) to suppress ringing. Chosen for high-fidelity reconstruction and superior postaliasing characteristics compared to cubic splines, with higher computational cost.

## Background
The theoretical foundation of kernel-based resampling in volume rendering stems from the sampling theorem and the need to approximate the ideal sinc reconstruction filter, which has infinite support [G]. Early implementations in medical imaging and scientific visualization adopted truncated or windowed kernels to balance computational feasibility with image quality [G]. The specific formulations, such as Lanczos and Windowed Sinc, were developed to mitigate the Gibbs phenomenon (ringing) inherent in simple truncation while maintaining better frequency response than polynomial splines [G]. These methods are widely used in direct volume ray casting where high-fidelity scalar field reconstruction is critical for accurate shading and edge detection [G].

## Sources
