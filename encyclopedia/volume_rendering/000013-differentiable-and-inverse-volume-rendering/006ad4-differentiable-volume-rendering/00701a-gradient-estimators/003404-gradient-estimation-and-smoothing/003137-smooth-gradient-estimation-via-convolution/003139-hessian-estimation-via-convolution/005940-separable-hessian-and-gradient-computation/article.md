# Separable Hessian and Gradient Computation
Also called: 1D Convolution Decomposition for Hessian/Gradient, Separable Gaussian Derivative Convolution

## Overview
This method computes the gradient vector and Hessian matrix of a scalar volume by decomposing the 3D Gaussian derivative convolution into a sequence of three 1D convolutions, exploiting the separability of the Gaussian kernel [S1]. It sets itself apart from direct 3D convolution by reducing computational complexity from $O(k^3)$ to $O(3k)$ per voxel, and further optimizes performance by caching intermediate convolution results to minimize the total number of 1D passes required [S1].

## How it works
**Inputs and Outputs:**
- Input: A scalar volume $I$ defined on a 3D grid [S1].
- Output: The gradient vector $\nabla I$ and the Hessian matrix $H(I) = \nabla^2 I$ [S1].

**Data Structures:**
- Volume $I$: 3D array of floating-point values [S1].
- Intermediate buffers: 3D arrays to store results of 1D convolutions along each axis [S1].
- Kernel: 1D Gaussian derivative kernels of size $k$ [S1].

**Formulas:**
The $o$-th order partial derivative with respect to coordinates $x, y, z$ is defined as:
$$ \partial^o I = \partial_x^a \partial_y^b \partial_z^c I = G_{\sigma}^{(a)} * G_{\sigma}^{(b)} * G_{\sigma}^{(c)} * I $$
where $a + b + c = o \in \{1, 2\}$ determines the order of derivation [S1]. The Gaussian filter is:
$$ G_{\sigma}(x) = \frac{1}{\sqrt{2\pi}\sigma} \exp\left(-\frac{x^2}{2\sigma^2}\right) $$
and $G_{\sigma}^{(n)}$ denotes the $n$-th derivative of the Gaussian with standard deviation $\sigma$ [S1].

**Parameters:**
- $\sigma$: Standard deviation of the Gaussian filter. Not given in the sources.
- $k$: Kernel size for the 1D cyclic convolutions. Typical value: $k=7$ [S1].

**Steps:**
1. **Compute Base 1D Convolutions:** Convolve the input volume $I$ with the 1D Gaussian kernel $G_\sigma$ along each axis to produce intermediate buffers $V_x = G_\sigma(x) * I$, $V_y = G_\sigma(y) * I$, and $V_z = G_\sigma(z) * I$ [S1].
2. **Compute Gradient (8 convolutions total):** Reuse the base buffers to form 2D smoothed volumes: $V_{yz} = G_\sigma(y) * V_z$, $V_{xz} = G_\sigma(x) * V_z$, and $V_{xy} = G_\sigma(x) * V_y$ [S1]. Apply the 1D first-derivative kernel $G_\sigma'$ along the remaining axis to obtain $\partial_x I = G_\sigma'(x) * V_{yz}$, $\partial_y I = G_\sigma'(y) * V_{xz}$, and $\partial_z I = G_\sigma'(z) * V_{xy}$ [S1]. The source notes that appropriate reorganization and caching of $G_\sigma(x)*I$ and $G_\sigma'(x)*I$ reduces the naive count of 9 to 8 [S1].
3. **Compute Hessian (15 convolutions total):** Reuse $V_{yz}$, $V_{xz}$, and $V_{xy}$ to compute diagonal elements by applying the second-derivative kernel $G_\sigma''$: $\partial_{xx} I = G_\sigma''(x) * V_{yz}$, $\partial_{yy} I = G_\sigma''(y) * V_{xz}$, $\partial_{zz} I = G_\sigma''(z) * V_{xy}$ [S1]. Compute off-diagonal elements by convolving the base buffers with $G_\sigma'$ along two axes: e.g., $\partial_{xy} I = G_\sigma'(x) * (G_\sigma'(y) * V_z)$, $\partial_{xz} I = G_\sigma'(x) * (G_\sigma'(z) * V_y)$, and $\partial_{yz} I = G_\sigma'(z) * (G_\sigma'(y) * V_x)$ [S1]. Caching $G_\sigma(x)*I$ three times and $G_\sigma'(x)*I$ twice reduces the naive count of 18 to 15 [S1].
4. **Assemble Results:** Combine the computed partial derivatives into the gradient vector and symmetric Hessian matrix [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_gradient_and_hessian(volume, sigma, k=7):
    # 1D Gaussian and derivative kernels
    G = gaussian_1d(sigma, k)
    Gp = gaussian_derivative_1d(sigma, k, order=1)
    Gpp = gaussian_derivative_1d(sigma, k, order=2)

    # Step 1: Base 1D convolutions (3)
    Vx = convolve_1d(volume, G, axis=0)
    Vy = convolve_1d(volume, G, axis=1)
    Vz = convolve_1d(volume, G, axis=2)

    # Step 2: Gradient computation (5 more convolutions for 8 total)
    Vyz = convolve_1d(Vz, G, axis=1)
    Vxz = convolve_1d(Vz, G, axis=0)
    Vxy = convolve_1d(Vy, G, axis=0)
    grad_x = convolve_1d(Vyz, Gp, axis=0)
    grad_y = convolve_1d(Vxz, Gp, axis=1)
    grad_z = convolve_1d(Vxy, Gp, axis=2)

    # Step 3: Hessian computation (12 more convolutions for 15 total)
    h_xx = convolve_1d(Vyz, Gpp, axis=0)
    h_yy = convolve_1d(Vxz, Gpp, axis=1)
    h_zz = convolve_1d(Vxy, Gpp, axis=2)

    h_xy = convolve_1d(convolve_1d(Vz, Gp, axis=1), Gp, axis=0)
    h_xz = convolve_1d(convolve_1d(Vy, Gp, axis=2), Gp, axis=0)
    h_yz = convolve_1d(convolve_1d(Vx, Gp, axis=1), Gp, axis=2)

    return grad_x, grad_y, grad_z, h_xx, h_yy, h_zz, h_xy, h_xz, h_yz

def convolve_1d(volume, kernel, axis):
    # Performs 1D cyclic convolution along the specified axis
    result = [[[[0.0 for _ in range(volume.shape[2])] for _ in range(volume.shape[1])] for _ in range(volume.shape[0])]
    kernel_len = len(kernel)
    half_k = kernel_len // 2
    for i in range(volume.shape[0]):
        for j in range(volume.shape[1]):
            for k_idx in range(volume.shape[2]):
                if axis == 0:
                    slice_data = [volume[(i - half_k + d) % volume.shape[0]][j][k_idx] for d in range(kernel_len)]
                elif axis == 1:
                    slice_data = [volume[i][(j - half_k + d) % volume.shape[1]][k_idx] for d in range(kernel_len)]
                else:
                    slice_data = [volume[i][j][(k_idx - half_k + d) % volume.shape[2]] for d in range(kernel_len)]
                result[i][j][k_idx] = sum(s * k for s, k in zip(slice_data, kernel))
    return result

def gaussian_1d(sigma, size):
    # Standard 1D Gaussian kernel generation [G]
    center = size // 2
    norm = 1.0 / (sigma * math.sqrt(2 * math.pi))
    return [norm * math.exp(-((i - center)**2) / (2 * sigma**2)) for i in range(size)]

def gaussian_derivative_1d(sigma, size, order):
    # Standard 1D Gaussian derivative kernel generation [G]
    center = size // 2
    norm = 1.0 / (sigma * math.sqrt(2 * math.pi))
    if order == 1:
        return [-(i - center) / (sigma**2) * norm * math.exp(-((i - center)**2) / (2 * sigma**2)) for i in range(size)]
    elif order == 2:
        return [((i - center)**2 - sigma**2) / (sigma**4) * norm * math.exp(-((i - center)**2) / (2 * sigma**2)) for i in range(size)]
    else:
        raise ValueError("Only order 1 and 2 supported")
```

**Edge Cases and Pitfalls:**
- **Boundary Conditions:** The method uses cyclic convolutions as per the benchmarks [S1]. Non-cyclic boundaries require padding or different handling, which may affect derivative accuracy at edges [S1].
- **Precision:** Eigenvalue computation of the Hessian is numerically more complex than gradient magnitude, requiring solving cubic polynomials or using iterative methods like Jacobi’s method [S1].
- **Kernel Size:** The kernel size $k$ must be odd and sufficiently large to capture the Gaussian spread [S1]. $k=7$ was used in benchmarks [S1].

## Subtopics

### [Separable Convolution for Volume Reconstruction and Differentiation](23540-separable-convolution-for-volume-reconstruction-and-differen.md)
This method computes 3D volume reconstruction and its spatial derivatives by decomposing the 3D convolution into a product of three 1D kernels, treating each dimension in isolation. It sets itself apart from direct 3D convolution by reducing computational complexity through separability, allowing efficient calculation of gradients and higher-order derivatives required for differentiable volume rendering.

## Operating characteristics
- **Time Complexity:** Reduces complexity from $O(k^3)$ for direct 3D convolution to $O(3k)$ per voxel for the separable approach [S1].
- **Memory Complexity:** Requires storage for intermediate 3D volumes for each axis convolution [S1].
- **Measured Performance:** On a Pentium III, 800 MHz, computing eigenvalues of the Hessian is on average 2.7 times more expensive than computing the gradient magnitude [S1]. The ratio varies by dataset from 2.46 to 2.83 [S1].
- **Strengths:** Significant reduction in computational cost for derivative estimation; enables efficient computation of Hessian eigenvalues for feature detection [S1].
- **Limitations:** Requires careful handling of boundary conditions (cyclic used in source); accuracy depends on $\sigma$ and kernel size $k$ [S1].

## Background
This method was introduced in the context of salient representation of volume data, where efficient computation of gradient and Hessian eigenvalues is crucial for selecting representative subsets of voxels [S1]. It leverages the mathematical property of Gaussian kernel separability, a well-known technique in image processing, applied to 3D volume data [S1].

## Sources
[S1] Salient Representation of Volume Data, https://doi.org/10.2312/vissym/vissym01/203-212, fetched 2026-10-30
