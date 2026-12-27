# Separable Component-Wise Convolution

Also called: Decomposed Low-Rank Tensor Convolution, Separable component-wise convolution on decomposed low-rank tensor

## Overview
Separable Component-Wise Convolution applies 3D Gaussian smoothing to decomposed low-rank tensor volumes without full reconstruction, preserving memory efficiency [S1][S2, unofficial]. It differs from traditional separated kernel convolution by exploiting input signal separability, convolving individual vector and matrix components separately rather than processing the full 3D volume [S1][S2, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:** A decomposed low-rank tensor volume $T$ of rank $R$ [S1][S2, unofficial]. The tensor is composed of vector components $v_r^X \in \mathbb{R}^I$, $v_r^Y \in \mathbb{R}^J$, $v_r^Z \in \mathbb{R}^K$ and matrix components $M_r^{Y,Z} \in \mathbb{R}^{J \times K}$, $M_r^{X,Z} \in \mathbb{R}^{I \times K}$, $M_r^{X,Y} \in \mathbb{R}^{I \times J}$ for each rank $r \in \{1, \dots, R\}$ [S1][S2, unofficial]. Standard deviation $\sigma$ and kernel size parameter $L_N$ are provided [S1].
- **Outputs:** Convolved tensor components $\tilde{T}_\sigma$ (implicitly represented by convolved components $\tilde{v}_{\sigma,r}$ and $\tilde{M}_{\sigma,r}$) [S2, unofficial]. The density field $\tilde{F}_\sigma(x) = \tilde{T}_\sigma(x)$ sampled from the convolved components [S1]. The spectral restricted color field $\vec{F}_c(x, \vec{d}) = S(\tilde{T}_c(x), \vec{d})$ if color components are processed similarly [S2, unofficial].

**Data Structures:**
- The tensor is represented by its decomposed components: three 1D arrays of sizes $I$, $J$, and $K$ for vectors, and three 2D arrays of sizes $J \times K$, $I \times K$, and $I \times J$ for matrices, indexed by rank $r \in \{1, \dots, R\}$ [S1][S2, unofficial].
- Vectors are 1D arrays corresponding to single axes [S1].
- Matrices are 2D arrays corresponding to pairs of axes [S1].

**Numbered Steps:**
1. Generate the 1D Gaussian kernel $N_{1d}(\sigma)$ of size $L_N$ by sampling the continuous Gaussian distribution, clamping values to max 1.0, and concatenating into a vector. If $\sigma < 0.001$, set $N_{1d}(\sigma)$ to the discrete impulse $\delta$ [S1].
2. Generate the 2D Gaussian kernel $N_{2d}(\sigma)$ as the outer product $N_{1d}(\sigma) \otimes N_{1d}(\sigma)$ [S1].
3. For each rank $r$ from 1 to $R$:
   a. Convolve each vector component $v_r^X, v_r^Y, v_r^Z$ with $N_{1d}$ to obtain $\tilde{v}_{\sigma,r}^X, \tilde{v}_{\sigma,r}^Y, \tilde{v}_{\sigma,r}^Z$ [S1].
   b. Convolve each matrix component $M_r^{Y,Z}, M_r^{X,Z}, M_r^{X,Y}$ with $N_{2d}$ to obtain $\tilde{M}_{\sigma,r}^{Y,Z}, \tilde{M}_{\sigma,r}^{X,Z}, \tilde{M}_{\sigma,r}^{X,Y}$ [S1].
4. Reconstruct the convoluted tensor $\tilde{T}_\sigma$ by summing the outer products of the convoluted components as per the identity in Theorem 4 [S1][S2, unofficial].
5. (Optional) For color fields, combine convoluted components with basis vectors $b_r$ to form $\tilde{T}_c$, then apply spectral function $S$ to obtain $\vec{F}_c$ [S2, unofficial].
6. (Optional) Apply a coarse-to-fine training schedule to continuously change $\sigma$ and $L_N$ during training [S1].
7. (Optional) Apply random kernel scaling by sampling a factor from $[0, 1]$ and multiplying kernel dimensions [S1].

**Formulas:**
1. **1D Gaussian Kernel:**
   $$
   N_{1d}(\sigma)_x = \begin{cases} 
   \min\left(1, \sqrt{2\pi}\sigma \cdot e^{-x^2 / 2\sigma^2}\right) & \text{if } \sigma > 0.0001 \\
   \delta[x] & \text{if } \sigma < 0.001 
   \end{cases}
   $$
   where $x \in \{-L_N/2, \dots, L_N/2\}$, $\delta$ is the discrete impulse function, and values are clamped to max 1.0 [S1].

2. **2D Gaussian Kernel:**
   $$
   N_{2d}(\sigma) = N_{1d}(\sigma) \otimes N_{1d}(\sigma)
   $$
   where $\otimes$ denotes the outer product [S1].

3. **Convolution Identity (Theorem 4):**
   The 3D convoluted tensor $\tilde{T}_\sigma = (N_{3d} *_{3d} T_\sigma)$ can be expressed as:
   $$
   \tilde{T}_\sigma = \sum_{r=1}^{R} \left( \tilde{v}_{\sigma,r}^X \otimes \tilde{M}_{\sigma,r}^{Y,Z} + \tilde{v}_{\sigma,r}^Y \otimes \tilde{M}_{\sigma,r}^{X,Z} + \tilde{v}_{\sigma,r}^Z \otimes \tilde{M}_{\sigma,r}^{X,Y} \right)
   $$
   where:
   - $\tilde{v}_{\sigma,r}^X = (N_{1d} *_{1d} v_r^X)$, $\tilde{v}_{\sigma,r}^Y = (N_{1d} *_{1d} v_r^Y)$, $\tilde{v}_{\sigma,r}^Z = (N_{1d} *_{1d} v_r^Z)$ are 1D Gaussian convoluted vector components.
   - $\tilde{M}_{\sigma,r}^{Y,Z} = (N_{2d} *_{2d} M_r^{Y,Z})$, $\tilde{M}_{\sigma,r}^{X,Z} = (N_{2d} *_{2d} M_r^{X,Z})$, $\tilde{M}_{\sigma,r}^{X,Y} = (N_{2d} *_{2d} M_r^{X,Y})$ are 2D Gaussian convoluted matrix components [S1][S2, unofficial].

4. **Color Field Reconstruction (if applicable):**
   $$
   \tilde{T}_c = \sum_{r=1}^{R} \left( \tilde{v}_{c,r}^X \otimes \tilde{M}_{c,r}^{Y,Z} \otimes b_r + \tilde{v}_{c,r}^Y \otimes \tilde{M}_{c,r}^{X,Z} \otimes b_r + \tilde{v}_{c,r}^Z \otimes \tilde{M}_{c,r}^{X,Y} \otimes b_r \right)
   $$
   where $b_r$ are basis vectors [S2, unofficial].

**Parameters:**
- $L_N$: Size of the discrete Gaussian kernel in each dimension [S1].
- $\sigma$: Standard deviation. If $\sigma < 0.001$, use discrete impulse $\delta$ to avoid numerical instability [S1].
- Kernel Scale Factor: Randomly sampled from uniform distribution $[0, 1]$ to mitigate weak/noisy gradients [S1].
- Edge Guided Learning Rate Multiplier: 1.5x increase in learning rate for edge pixels [S1].
- Sobel Filter Threshold: 1.25x of the average value of the filtered edge-strength map [S1].

**Edge Cases and Pitfalls:**
- If $\sigma < 0.001$, the kernel becomes a discrete impulse to avoid numerical instability [S1].
- Naive 3D convolution destroys the space compression advantage of the decomposed low-rank tensor, requiring full reconstruction and $O(I \cdot J \cdot K)$ space [S1][S2, unofficial].
- Traditional separated kernel convolution only separates the kernel, not the input signal, leading to $O(I \cdot J \cdot K \cdot L_N)$ time complexity and $O(I \cdot J \cdot K)$ space complexity [S1][S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def generate_1d_gaussian_kernel(sigma, L_N):
    if sigma < 0.001:
        kernel = np.zeros(L_N)
        kernel[L_N // 2] = 1.0
        return kernel
    x = np.arange(-L_N // 2, L_N // 2 + 1)
    kernel = np.sqrt(2 * np.pi) * sigma * np.exp(-x**2 / (2 * sigma**2))
    kernel = np.minimum(kernel, 1.0)
    return kernel

def generate_2d_gaussian_kernel(sigma, L_N):
    n1d = generate_1d_gaussian_kernel(sigma, L_N)
    return np.outer(n1d, n1d)

def convolve_1d(signal, kernel):
    # Boundary handling: zero-padding assumed [G]
    pad_size = len(kernel) // 2
    padded_signal = np.pad(signal, pad_size, mode='constant', constant_values=0)
    result = np.zeros_like(signal)
    for i in range(len(signal)):
        result[i] = np.sum(padded_signal[i:i+len(kernel)] * kernel)
    return result

def convolve_2d(matrix, kernel):
    # Boundary handling: zero-padding assumed [G]
    k_h, k_w = kernel.shape
    pad_h, pad_w = k_h // 2, k_w // 2
    padded_matrix = np.pad(matrix, ((pad_h, pad_h), (pad_w, pad_w)), mode='constant', constant_values=0)
    h, w = matrix.shape
    result = np.zeros((h, w))
    for i in range(h):
        for j in range(w):
            result[i, j] = np.sum(padded_matrix[i:i+k_h, j:j+k_w] * kernel)
    return result

def separable_component_wise_convolution(tensor_components, sigma, L_N):
    n1d = generate_1d_gaussian_kernel(sigma, L_N)
    n2d = generate_2d_gaussian_kernel(sigma, L_N)
    convolved_components = []
    for v_X, v_Y, v_Z, M_YZ, M_XZ, M_XY in tensor_components:
        v_X_conv = convolve_1d(v_X, n1d)
        v_Y_conv = convolve_1d(v_Y, n1d)
        v_Z_conv = convolve_1d(v_Z, n1d)
        M_YZ_conv = convolve_2d(M_YZ, n2d)
        M_XZ_conv = convolve_2d(M_XZ, n2d)
        M_XY_conv = convolve_2d(M_XY, n2d)
        convolved_components.append((v_X_conv, v_Y_conv, v_Z_conv, M_YZ_conv, M_XZ_conv, M_XY_conv))
    return convolved_components
```

## Subtopics

### [Dr. TVAM Convolution](8425-dr-tvam-convolution.md)
A separable 3D convolution method using Gaussian diffusion kernels, implemented via Dr.Jit's `dr.convolve` function for tomographic volumetric additive manufacturing simulations. It builds on [Separable Component-Wise Convolution](7446-separable-component-wise-convolution.md) by applying specific Gaussian diffusion kernels rather than generic low-rank tensor decompositions.

### [1D Temporal Convolution in Decomposed Space](14062-1d-temporal-convolution-in-decomposed-space.md)
This method applies convolutional filtering operations directly within a decomposed tensor space, avoiding the computational cost of reconstructing the full-size dataset. It specifically enables filtering along the time dimension without reconstructing multiple time steps, allowing for efficient detection of temporal changes. It differs from its parent [Separable Component-Wise Convolution](7446-separable-component-wise-convolution.md) by focusing exclusively on the temporal axis within the decomposed representation [G], and from its sibling [Dr. TVAM Convolution](8425-dr-tvam-convolution.md) by utilizing a Difference of Gaussian kernel rather than other specific temporal smoothing strategies [G].

### Channel-wise Convolution for Semantic Preservation
A channel-by-channel single-layer convolution applied to a voxel volume to preserve semantic information of high-frequency details during the mapping of observation space points to canonical space [S3]. The convolution kernel weights are initialized to one, with a kernel size of 5, padding of 2, and stride of 1 [S3]. This method is used in conjunction with a voxel size of 0.02 for optimal performance [S3].

## Operating characteristics
**Time Complexity:**
- Computing convoluted components: $O(I \cdot J \cdot L_N + J \cdot K \cdot L_N + K \cdot I \cdot L_N)$, assuming 2D Gaussian convolution on matrix components is separated into 1D Gaussian convolutions [S1][S2, unofficial].
- Each query sample: $O(R)$, same as the original decomposed tensor [S1][S2, unofficial].
- Compared to naive 3D convolution: $O(I \cdot J \cdot K \cdot L_N^3)$ time and $O(I \cdot J \cdot K)$ space [S1][S2, unofficial].
- Compared to traditional separated kernel convolution: $O(I \cdot J \cdot K \cdot L_N)$ time and $O(I \cdot J \cdot K)$ space [S1][S2, unofficial].

**Memory Complexity:**
- Stores only the decomposed components, avoiding the $O(I \cdot J \cdot K)$ space required for full tensor reconstruction during convolution [S1][S2, unofficial].

**Strengths and Limitations:**
- **Strengths:** Drastically reduces computation required for filtering 3D radiance fields while maintaining the space compression advantage of decomposed low-rank tensors [S1][S2, unofficial]. Enables coarse-to-fine training schedules for robust pose optimization [S1].
- **Limitations:** Requires the tensor to be in a decomposed low-rank format. The method is specific to Gaussian kernels and their separability [S1][S2, unofficial].

**When to Use:**
- When working with decomposed low-rank tensor radiance fields (e.g., TensoRF) and needing to apply Gaussian smoothing for spectrum limiting or pose robustness [S1][S2, unofficial].

**When Not to Use:**
- When the tensor is not in a decomposed low-rank format.
- When non-separable kernels are required.

## Background
The method was proposed in the context of improving robustness for joint optimization of camera pose and decomposed low-rank tensorial radiance fields [S1][S2, unofficial]. It addresses the issue that naive convolution of 3D Gaussian kernels with 3D volumes destroys the space compression advantage of decomposed low-rank tensors [S1][S2, unofficial]. The method leverages an identity (Theorem 4) that allows the 3D Gaussian convolution to be distributed across individual components of the decomposed tensor [S1][S2, unofficial]. It was introduced in the paper "Improving Robustness for Joint Optimization of Camera Pose and Decomposed Low-Rank Tensorial Radiance Fields" published at AAAI-24 [S1].

## Sources
[S1] Improving Robustness for Joint Optimization of Camera Pose and Decomposed Low-Rank Tensorial Radiance Fields, https://doi.org/10.1609/aaai.v38i2.27859, fetched 2026-10-26
[S2] Improving Robustness for Joint Optimization of Camera Poses and Decomposed Low-Rank Tensorial Radiance Fields, https://doi.org/10.48550/arxiv.2402.13252, fetched 2026-10-26 (unofficial)
[S3] HumanNeRF-SE: A Simple yet Effective Approach to Animate HumanNeRF with Diverse Poses, https://doi.org/10.1109/cvpr52733.2024.00145, fetched 2026-10-30
