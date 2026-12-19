# Dual-Tree Complex Wavelet Transform

Also called: DTCWT

## Overview
The Dual-Tree Complex Wavelet Transform (DTCWT) is a wavelet transform that employs two real discrete wavelet transforms (DWTs) to compute the real and imaginary parts of the transform [S1]. In the context of volume rendering and compression, it serves as a direction-aware representation method that decomposes data into oriented subbands, allowing for efficient storage and reconstruction of spatial details [S1].

## How it works
The DTCWT constructs a complex wavelet basis by combining two parallel real-valued filter banks, referred to as the "upper" and "lower" trees [S1]. This structure produces complex coefficients where the magnitude represents signal strength and the phase provides approximate shift-invariant properties [G].

### Inputs and Outputs
- **Input**: A 1D or 2D signal (e.g., volume slice or 2D plane) [S1].
- **Output**: Complex wavelet coefficients at multiple scales and orientations [S1].

### Data Structures
The method relies on two sets of analysis filter banks [S1]:
1. **Upper Tree**: Low-pass filter $h_0(n)$ and high-pass filter $h_1(n)$ [S1].
2. **Lower Tree**: Low-pass filter $g_0(n)$ and high-pass filter $g_1(n)$ [S1].

The filters are designed such that the resulting wavelets $\psi_h(t)$ and $\psi_g(t)$ satisfy the condition that $\psi_g(t)$ is approximately the Hilbert transform of $\psi_h(t)$ [S1].

### Numbered Steps
1. **Construct Real DWTs**: Implement two separate real Discrete Wavelet Transforms using the distinct analysis filter banks defined above [S1].
2. **Assign Real/Imaginary Parts**: Assign the first DWT (upper tree) to compute the real part of the complex transform and the second DWT (lower tree) to compute the imaginary part [S1].
3. **Define 1D Wavelets**: Define the 1D real wavelets $\psi_h(t)$ from the upper filter pair $\{h_0(n), h_1(n)\}$ and $\psi_g(t)$ from the lower filter pair $\{g_0(n), g_1(n)\}$ [S1].
4. **Form Complex 1D Wavelet**: Construct the complex 1D wavelet as:
   $$ \psi(t) = \psi_h(t) + j\psi_g(t) $$
   where $\psi_g(t)$ is approximately the Hilbert transform of $\psi_h(t)$ [S1].
5. **Compute 2D Complex Wavelet**: Use a row-column separable implementation [S1]. The 2D complex wavelet $\psi(x,y)$ is formed by the product of the 1D complex wavelets along each axis:
   $$ \psi(x,y) = \psi(x)\psi(y) $$
   where $\psi(x) = \psi_h(x) + j\psi_g(x)$ [S1].
6. **Expand 2D Wavelet**: Expand the product to separate real and imaginary components [S1]. The source provides two expansions for this product:
   $$ \psi(x, y) = [\psi_h(x) + j\psi_g(x)][\psi_h(y) + j\psi_g(y)] = \psi_h(x)\psi_h(y) + \psi_g(x)\psi_g(y) + j[\psi_g(x)\psi_h(y) - \psi_h(x)\psi_g(y)] $$
   $$ \psi(x, y) = [\psi_h(x) + j\psi_g(x)][\psi_h(y) + j\psi_g(y)] = \psi_h(x)\psi_h(y) - \psi_g(x)\psi_g(y) + j[\psi_g(x)\psi_h(y) + \psi_h(x)\psi_g(y)] $$
   The source notes a discrepancy in the sign of the $\psi_g(x)\psi_g(y)$ term between the formula section and the detailed text derivation [S1].
7. **Define Separable 2D Bases**: Define two separable 2D wavelet bases $\psi_{1,i}(x,y)$ and $\psi_{2,i}(x,y)$ for $i=1,2,3$ using combinations of scaling functions $\phi_h, \phi_g$ and wavelets $\psi_h, \psi_g$ [S1]:
   - For $i=1$: $\psi_{1,1}(x,y) = \phi_h(x)\psi_h(y)$, $\psi_{2,1}(x,y) = \phi_g(x)\psi_g(y)$ [S1]
   - For $i=2$: $\psi_{1,2}(x,y) = \psi_h(x)\phi_h(y)$, $\psi_{2,2}(x,y) = \psi_g(x)\phi_g(y)$ [S1]
   - For $i=3$: $\psi_{1,3}(x,y) = \psi_h(x)\psi_h(y)$, $\psi_{2,3}(x,y) = \psi_g(x)\psi_g(y)$ [S1]
   - Additional bases for imaginary part:
     - $\psi_{3,1}(x,y) = \phi_g(x)\psi_h(y)$, $\psi_{4,1}(x,y) = \phi_h(x)\psi_g(y)$ [S1]
     - $\psi_{3,2}(x,y) = \psi_g(x)\phi_h(y)$, $\psi_{4,2}(x,y) = \psi_h(x)\phi_g(y)$ [S1]
     - $\psi_{3,3}(x,y) = \psi_g(x)\psi_h(y)$, $\psi_{4,3}(x,y) = \psi_h(x)\psi_g(y)$ [S1]
8. **Construct Oriented Wavelets**: Compute six oriented real 2D wavelets from the real and imaginary parts using sum/difference operations with a normalization factor of $\sqrt{1/2}$ [S1]:
   - From Real Part:
     $$ \psi_i(x, y) = \sqrt{\frac{1}{2}} (\psi_{1,i}(x, y) - \psi_{2,i}(x, y)) $$
     $$ \psi_{i+3}(x, y) = \sqrt{\frac{1}{2}} (\psi_{1,i}(x, y) + \psi_{2,i}(x, y)) $$
     for $i = 1, 2, 3$ [S1].
   - From Imaginary Part:
     $$ \psi_i(x, y) = \sqrt{\frac{1}{2}} (\psi_{3,i}(x, y) + \psi_{4,i}(x, y)) $$
     $$ \psi_{i+3}(x, y) = \sqrt{\frac{1}{2}} (\psi_{3,i}(x, y) - \psi_{4,i}(x, y)) $$
     for $i = 1, 2, 3$ [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def convolve_1d(signal, kernel):
    """Linear convolution of 1D signal and kernel."""
    out = [0.0] * (len(signal) + len(kernel) - 1)
    for i in range(len(signal)):
        for j in range(len(kernel)):
            out[i + j] += signal[i] * kernel[j]
    return out

def downsample(signal):
    """Downsample by 2, keeping even indices."""
    return signal[::2]

def dtcwt_1d(signal, h0, h1, g0, g1):
    """1D DTCWT returning real and imaginary coefficients."""
    lp_upper = downsample(convolve_1d(signal, h0))
    hp_upper = downsample(convolve_1d(signal, h1))
    lp_lower = downsample(convolve_1d(signal, g0))
    hp_lower = downsample(convolve_1d(signal, g1))
    return lp_upper, hp_upper, lp_lower, hp_lower

def outer_product(a, b):
    """2D outer product of two 1D arrays."""
    return [[a[i] * b[j] for j in range(len(b))] for i in range(len(a))]

def transpose(matrix):
    """Transpose a 2D list."""
    return [[matrix[i][j] for i in range(len(matrix))] for j in range(len(matrix[0]))]

def dtcwt_2d(signal_2d, h0, h1, g0, g1):
    """2D DTCWT via row-column separable implementation."""
    # Row transforms
    row_lp_upper, row_hp_upper, row_lp_lower, row_hp_lower = [], [], [], []
    for row in signal_2d:
        r_lp, r_hp, r_lp_l, r_hp_l = dtcwt_1d(row, h0, h1, g0, g1)
        row_lp_upper.append(r_lp)
        row_hp_upper.append(r_hp)
        row_lp_lower.append(r_lp_l)
        row_hp_lower.append(r_hp_l)

    # Column transforms on the row coefficients
    col_lp_upper, col_hp_upper, col_lp_lower, col_hp_lower = [], [], [], []
    for col in transpose(row_lp_upper):
        c_lp, c_hp, c_lp_l, c_hp_l = dtcwt_1d(col, h0, h1, g0, g1)
        col_lp_upper.append(c_lp)
        col_hp_upper.append(c_hp)
        col_lp_lower.append(c_lp_l)
        col_hp_lower.append(c_hp_l)

    # Transpose back to get 2D coefficient arrays
    phi_h = transpose(col_lp_upper)
    psi_h = transpose(col_hp_upper)
    phi_g = transpose(col_lp_lower)
    psi_g = transpose(col_hp_lower)

    # Compute 6 oriented real 2D wavelets using the defined bases
    sqrt_half = math.sqrt(0.5)
    oriented = []

    # i=1
    b1_1 = outer_product(phi_h, psi_h)
    b2_1 = outer_product(phi_g, psi_g)
    oriented.append(sqrt_half * [[b1_1[i][j] - b2_1[i][j] for j in range(len(b1_1[0]))] for i in range(len(b1_1))])
    oriented.append(sqrt_half * [[b1_1[i][j] + b2_1[i][j] for j in range(len(b1_1[0]))] for i in range(len(b1_1))])

    # i=2
    b1_2 = outer_product(psi_h, phi_h)
    b2_2 = outer_product(psi_g, phi_g)
    oriented.append(sqrt_half * [[b1_2[i][j] - b2_2[i][j] for j in range(len(b1_2[0]))] for i in range(len(b1_2))])
    oriented.append(sqrt_half * [[b1_2[i][j] + b2_2[i][j] for j in range(len(b1_2[0]))] for i in range(len(b1_2))])

    # i=3
    b1_3 = outer_product(psi_h, psi_h)
    b2_3 = outer_product(psi_g, psi_g)
    oriented.append(sqrt_half * [[b1_3[i][j] - b2_3[i][j] for j in range(len(b1_3[0]))] for i in range(len(b1_3))])
    oriented.append(sqrt_half * [[b1_3[i][j] + b2_3[i][j] for j in range(len(b1_3[0]))] for i in range(len(b1_3))])

    # Imaginary part bases
    b3_1 = outer_product(phi_g, psi_h)
    b4_1 = outer_product(phi_h, psi_g)
    oriented.append(sqrt_half * [[b3_1[i][j] + b4_1[i][j] for j in range(len(b3_1[0]))] for i in range(len(b3_1))])
    oriented.append(sqrt_half * [[b3_1[i][j] - b4_1[i][j] for j in range(len(b3_1[0]))] for i in range(len(b3_1))])

    b3_2 = outer_product(psi_g, phi_h)
    b4_2 = outer_product(psi_h, phi_g)
    oriented.append(sqrt_half * [[b3_2[i][j] + b4_2[i][j] for j in range(len(b3_2[0]))] for i in range(len(b3_2))])
    oriented.append(sqrt_half * [[b3_2[i][j] - b4_2[i][j] for j in range(len(b3_2[0]))] for i in range(len(b3_2))])

    b3_3 = outer_product(psi_g, psi_h)
    b4_3 = outer_product(psi_h, psi_g)
    oriented.append(sqrt_half * [[b3_3[i][j] + b4_3[i][j] for j in range(len(b3_3[0]))] for i in range(len(b3_3))])
    oriented.append(sqrt_half * [[b3_3[i][j] - b4_3[i][j] for j in range(len(b3_3[0]))] for i in range(len(b3_3))])

    return oriented
```

### Parameters
- **Wavelet Level**: Set to 1 for experiments to balance performance, training time, and model size [S1]. Increasing the level beyond 1 does not significantly improve performance but substantially increases training time and model size [S1].
- **Basis Numbers**: For direction-aware representation, $R_1=48, R_2=48, R_3=48$ for appearance (in $XY-ZT, XZ-YT, YZ-XT$ planes) and $R_1=24, R_2=24, R_3=24$ for opacity [S1].
- **Coordinate Boundaries**: Scene modeled using normalized device coordinates (NDC) with min boundaries $[-2.5, -2.0, -1.0]$ and max boundaries $[2.5, 2.0, 1.0]$ [S1].
- **Mask Loss Weight ($\lambda_m$)**: Controls training data sparsity levels, tested at values $-10, -11, -10, 0$ [S1].

### Edge Cases and Pitfalls
- **Precision**: The method relies on the approximate Hilbert transform relationship between the two trees [S1]. Filter design must ensure this property holds to maintain shift invariance [G].
- **Boundary Effects**: Standard DWT boundary handling (extension, truncation) applies [G]. The separable 2D implementation may introduce artifacts at volume boundaries if not handled carefully [G].
- **Complexity**: The dual-tree structure doubles the computational cost compared to a single real DWT [G].

## Operating characteristics
- **Time Complexity**: Higher than standard DWT due to the dual-tree structure and the computation of 6 oriented subbands [G]. Training time increases substantially with wavelet level [S1].
- **Memory Complexity**: Model size increases with wavelet level and basis numbers [G]. For example, VM-192 (300) + Ours uses 8.91 MB at 8-bit precision for the NeRF Synthetic Dataset [S1].
- **Measured Performance**: DaReNeRF-S achieves PSNR of 30.294 (Flame Salmon), 32.630 (Cook Spinach), 33.087 (Cut Roasted Beef) on the Plenoptic Video Dataset [S1]. On the D-NeRF Dataset, it achieves 25.71 (Hell Warrior), 34.08 (Bouncing Balls), 29.04 (Hook) [S1].
- **Scaling**: Performance does not significantly improve beyond wavelet level 1, while computational cost and model size scale up substantially [S1].
- **Strengths**: Direction-aware representation, shift invariance, efficient compression of directional features [G].
- **Limitations**: Increased computational cost and model size with higher wavelet levels, with no significant performance gain beyond level 1 [S1].
- **When to use**: Suitable for directional volume data where shift-invariant frequency localization and compact directional subband representation are prioritized over raw computational speed [G].
- **When not to use**: Avoid when strict real-valued single-tree DWT speed is required or when scene complexity does not benefit from multi-orientation subband decomposition [G].

## Background
The Dual-Tree Complex Wavelet Transform (DTCWT) employs two real DWTs to compute the real and imaginary parts of the transform, providing a complex wavelet basis with approximate shift invariance and enhanced directional properties [S1]. It is used in various signal processing applications, including image and video compression, and more recently in neural radiance field (NeRF) representations for dynamic scenes [S1].

## Sources
[S1] DaReNeRF: Direction-aware Representation for Dynamic Scenes, https://doi.org/10.1109/cvpr52733.2024.00481, fetched 2026-10-27
