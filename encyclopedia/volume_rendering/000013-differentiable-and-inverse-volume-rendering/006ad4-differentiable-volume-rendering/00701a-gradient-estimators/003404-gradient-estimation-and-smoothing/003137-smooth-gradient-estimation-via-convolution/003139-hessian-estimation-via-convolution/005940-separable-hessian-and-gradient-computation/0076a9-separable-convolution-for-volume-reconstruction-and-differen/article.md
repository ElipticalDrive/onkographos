# Separable Convolution for Volume Reconstruction and Differentiation

Also called: Separable Reconstruction and Differentiation via 1D Kernel Product

## Overview
This method computes 3D volume reconstruction and its spatial derivatives by decomposing the 3D convolution into a product of three 1D kernels, treating each dimension in isolation [S1, unofficial]. It sets itself apart from direct 3D convolution by generating the 3D kernel as the tensor product of three 1D kernels, allowing efficient calculation of gradients and higher-order derivatives required for differentiable volume rendering [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: Discrete sampled volume data $v[i, j, k]$ defined on a 3D grid [S1, unofficial].
- Input: A 1D reconstruction kernel $h(x)$ [S1, unofficial].
- Output: Reconstructed continuous field value $(v * h)(x, y, z)$ [S1, unofficial].
- Output: Partial derivatives $\frac{\partial(v * h)}{\partial x}$, $\frac{\partial(v * h)}{\partial y}$, $\frac{\partial(v * h)}{\partial z}$ [S1, unofficial].

**Data Structures:**
- The 3D kernel is defined as the tensor product of three identical 1D kernels: $h(x, y, z) = h(x)h(y)h(z)$ [S1, unofficial].
- The derivative kernel $h'(x)$ is the analytic derivative of $h(x)$ [S1, unofficial].

**Parameters:**
- Kernel choice: Cubic kernels, specifically the Mitchell and Netravali "BC" family, are recommended as a compromise between frequency response and computational cost [S1, unofficial].
- Parameters $B$ and $C$ define the specific cubic spline: Catmull-Rom at $B=0, C=0.5$ and Uniform cubic B-spline at $B=1, C=0$ [S1, unofficial].
- The B-spline is preferred for derivative computation because it is a non-interpolating smoothing kernel that attenuates high-frequency noise [S1, unofficial].
- When evaluated at integral sample locations, the first and second derivatives of the B-spline are exactly equivalent to the standard central difference masks $[-0.5 \ 0 \ 0.5]$ and $[1 \ -2 \ 1]$, respectively [S1, unofficial].

**Steps:**
1. Define the 1D reconstruction kernel $h(x)$ and its derivative $h'(x)$ [S1, unofficial].
2. For any point $(x, y, z)$, compute the reconstructed value by convolving the data with the separable 3D kernel:
   $$ (v * h)(x, y, z) = \sum_{i,j,k} v[i, j, k]h(x-i)h(y-j)h(z-k) $$
   [S1, unofficial]
3. To compute the partial derivative with respect to $x$, convolve the data using $h'(x)$ in the x-dimension and $h(y), h(z)$ in the other dimensions:
   $$ \frac{\partial(v * h)(x, y, z)}{\partial x} = \sum_{i,j,k} v[i, j, k]h'(x - i)h(y - j)h(z - k) $$
   [S1, unofficial]
4. To compute the partial derivative with respect to $y$, use $h(x)$, $h'(y)$, and $h(z)$:
   $$ \frac{\partial(v * h)(x, y, z)}{\partial y} = \sum_{i,j,k} v[i, j, k]h(x - i)h'(y - j)h(z - k) $$
   [S1, unofficial]
5. To compute the partial derivative with respect to $z$, use $h(x)$, $h(y)$, and $h'(z)$:
   $$ \frac{\partial(v * h)(x, y, z)}{\partial z} = \sum_{i,j,k} v[i, j, k]h(x - i)h(y - j)h'(z - k) $$
   [S1, unofficial]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def convolve_1d_axis(data, kernel, axis, pad_size):
    """Applies 1D convolution along a specific axis with zero-padding [G]."""
    dim_x, dim_y, dim_z = len(data), len(data[0]), len(data[0][0])
    padded = [[[0.0] * (dim_z + 2 * pad_size) for _ in range(dim_y + 2 * pad_size)] for _ in range(dim_x + 2 * pad_size)]
    for i in range(dim_x):
        for j in range(dim_y):
            for k in range(dim_z):
                padded[i + pad_size][j + pad_size][k + pad_size] = data[i][j][k]
    result = [[[0.0] * dim_z for _ in range(dim_y)] for _ in range(dim_x)]
    k_len = len(kernel)
    half_k = k_len // 2
    for i in range(dim_x):
        for j in range(dim_y):
            for k in range(dim_z):
                acc = 0.0
                for m in range(k_len):
                    idx_i = i + pad_size + (m - half_k if axis == 0 else 0)
                    idx_j = j + pad_size + (m - half_k if axis == 1 else 0)
                    idx_k = k + pad_size + (m - half_k if axis == 2 else 0)
                    acc += padded[idx_i][idx_j][idx_k] * kernel[m]
                result[i][j][k] = acc
    return result

def separable_convolution_3d(volume, kernel_1d, derivative_kernel_1d, target_axis='none'):
    """Computes 3D reconstruction and optionally the partial derivative along target_axis."""
    pad = len(kernel_1d) // 2
    k_x = derivative_kernel_1d if target_axis == 'x' else kernel_1d
    temp1 = convolve_1d_axis(volume, k_x, 0, pad)
    k_y = derivative_kernel_1d if target_axis == 'y' else kernel_1d
    temp2 = convolve_1d_axis(temp1, k_y, 1, pad)
    k_z = derivative_kernel_1d if target_axis == 'z' else kernel_1d
    result = convolve_1d_axis(temp2, k_z, 2, pad)
    return result
```

**Edge Cases and Pitfalls:**
- Noise sensitivity: Analytic differentiation has a linear frequency response, so noise at higher frequencies influences differentiation proportionally more than value reconstruction [S1, unofficial]. Using the derivative of a smoothing (noninterpolating) kernel like the cubic B-spline is preferable [S1, unofficial].
- Kernel Support: Cubic kernels have a larger support than simpler kernels, increasing computational cost [S1, unofficial].
- Boundary conditions: Convolution requires handling grid edges; zero-padding or replication must be explicitly defined [G].

## Operating characteristics
- Time Complexity: Not given in the sources [S1, unofficial].
- Memory Complexity: Not given in the sources [S1, unofficial].
- Strengths: Efficient computation of gradients and reconstruction; flexible kernel choice allows balancing between smoothing and detail preservation [S1, unofficial].
- Limitations: Noise amplification in derivatives if non-smoothing kernels are used; larger kernel support increases computation time compared to nearest-neighbor or linear interpolation [S1, unofficial].
- When to use: Recommended for computing spatial derivatives in volume rendering, particularly when noise attenuation is desired by employing the derivative of a smoothing kernel like the cubic B-spline [S1, unofficial].
- When not to use: Not given in the sources [S1, unofficial].

## Background
This method is based on the approach adopted in visualization for using separable convolution to treat each dimension of the image in isolation [S1, unofficial]. It relies on the mathematical property that a 3D kernel can be generated as the product of three 1D kernels, simplifying the evaluation of partial derivatives [S1, unofficial]. The technique is used throughout research in volume rendering, particularly in the context of rendering continuous field structures and their attributes [S1, unofficial]. The specific kernel recommendations (Mitchell-Netravali BC family) are drawn from standard image processing literature [S1, unofficial].

## Sources
[S1] Visualization and Analysis of Diffusion Tensor Fields Abstract, http://people.cs.uchicago.edu/~glk/pubs/pdf/Kindlmann-VisualizationAndAnalysisOfDiffusionTensorFields-PhD-2004.pdf, fetched 2026-10-30 (unofficial)
