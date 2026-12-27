# SPH Kernel Implementation

Also called: SPH Kernels

## Overview
SPH Kernel Implementation provides a polymorphic interface for evaluating Smoothed Particle Hydrodynamics (SPH) kernels on CPU and GPU architectures, primarily for density calculation and voxelization of particle data [S1, unofficial]. It builds on [Polynomial and Spline Kernels](9995-polynomial-and-spline-kernels.md).

## How it works
**Inputs and Outputs:**
*   Input: particle position $\mathbf{x}$, smoothing length $h$, particle mass $m$, and a kernel type selector [S1, unofficial].
*   Output: kernel weight $W$, gradient $\nabla W$, and optionally the density contribution [S1, unofficial].

**Data Structures:**
The module provides a polymorphic interface for SPH kernels that supports both CPU and GPU execution [S1, unofficial].

**Supported Kernels:**
The implementation supports the cubic B-spline, quintic B-spline, Wendland C2, C4, C6, and C8 kernels, each with closed-form expressions for the kernel value and its derivative in 3D [S1, unofficial].

**Steps:**
1. Compute the normalized distance $q = \|\mathbf{x}\| / h$ [G].
2. Check the support radius $R$ for the selected kernel; if $q \ge R$, return $W=0$ and $\nabla W = \mathbf{0}$ [G].
3. Evaluate the radial basis function $\phi(q)$ and its derivative $\phi'(q)$ based on the kernel type [S1, unofficial].
4. Compute the weight $W = \frac{1}{h^3} \phi(q)$ and the radial derivative $\frac{dW}{dr} = \frac{1}{h^4} \phi'(q)$ [G].
5. Compute the 3D gradient $\nabla W = \frac{\mathbf{x}}{\|\mathbf{x}\|} \frac{dW}{dr}$; handle $\mathbf{x}=\mathbf{0}$ by returning $\nabla W = \mathbf{0}$ [G].
6. Apply density bias correction using particle mass $m$ and smoothing length $h$ if calculating density $\rho = \sum m W$ [S1, unofficial].

**Formulas:**
The general form for the kernel value and its gradient is $W(\mathbf{x}) = \frac{1}{h^3} \phi\left(\frac{\|\mathbf{x}\|}{h}\right)$ and $\nabla W(\mathbf{x}) = \frac{\mathbf{x}}{\|\mathbf{x}\| h^4} \phi'\left(\frac{\|\mathbf{x}\|}{h}\right)$ [G].

*   **Cubic B-spline** ($R=2$):
    $$
    \phi(q) = \begin{cases} 
    \frac{2}{3} - q^2 + \frac{1}{2}q^3 & 0 \le q < 1 \\
    \frac{1}{6}(2-q)^3 & 1 \le q < 2 \\
    0 & q \ge 2
    \end{cases}
    $$
*   **Wendland C2** ($R=1$):
    $$
    \phi(q) = \begin{cases} 
    (1-q)^4(1+4q) & 0 \le q < 1 \\
    0 & q \ge 1
    \end{cases}
    $$
    *(Note: Exact coefficients for C4, C6, C8 and Quintic B-spline are not given in the sources.)* [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def evaluate_sph_kernel(x, h, kernel_type):
    r = (x[0]**2 + x[1]**2 + x[2]**2)**0.5
    if r == 0.0:
        if kernel_type == 'cubic':
            return 2.0/3.0 / (h**3), [0.0, 0.0, 0.0]
        elif kernel_type == 'wendland_c2':
            return 1.0 / (h**3), [0.0, 0.0, 0.0]
        else:
            return 0.0, [0.0, 0.0, 0.0] # Exact origin values not given in the sources [G]

    q = r / h
    if kernel_type == 'cubic':
        R = 2.0
    elif kernel_type == 'wendland_c2':
        R = 1.0
    else:
        R = 1.0 # Typical support radius [G]

    if q >= R:
        return 0.0, [0.0, 0.0, 0.0]

    if kernel_type == 'cubic':
        if q < 1.0:
            phi = 2.0/3.0 - q**2 + 0.5*q**3
            phi_prime = -2.0*q + 1.5*q**2
        else:
            phi = (2.0 - q)**3 / 6.0
            phi_prime = -0.5 * (2.0 - q)**2
    elif kernel_type == 'wendland_c2':
        phi = (1.0 - q)**4 * (1.0 + 4.0*q)
        phi_prime = -20.0 * q * (1.0 - q)**3
    else:
        phi, phi_prime = 0.0, 0.0 # Exact polynomials not given in the sources [G]

    scale_val = 1.0 / (h**3)
    scale_grad = 1.0 / (h**4)
    w_val = scale_val * phi
    grad_scale = scale_grad * phi_prime / r
    return w_val, [x[0]*grad_scale, x[1]*grad_scale, x[2]*grad_scale]
```

## Subtopics

### [Anisotropic SPH Kernel](18763-anisotropic-sph-kernel.md)
Replaces spherical support with an ellipsoidal domain defined by an anisotropy matrix to align with fluid surfaces. Choose when rendering free-surface flows where isotropic kernels cause artifacts.

## Operating characteristics
*   Time Complexity: Not given in the sources. [S1, unofficial]
*   Memory Complexity: Not given in the sources. [S1, unofficial]
*   Performance: Not given in the sources. [S1, unofficial]
*   Strengths: Compact support enables exact culling; closed-form derivatives support density bias correction [S1, unofficial].
*   Limitations: Not given in the sources. [S1, unofficial]

## Background
The implementation is based on the C++ module defined in [Bös25], which provides a polymorphic interface for SPH kernels [S1, unofficial]. It is used in the "SpaceConverter" tool for visualizing astrophysical simulations (e.g., OpenGADGET, ChaNGa, HACC formats) by voxelizing particle data into NanoVDB/OpenVDB formats [S1, unofficial]. The voxelization algorithm extends the method described in [Pri07] to 3D voxels [S1, unofficial].

## Sources
[S1] Visualizing the Cosmos: Bridging Astrophysical Simulations with Volume Rendering, https://doi.org/10.2312/visgap.20261003, fetched 2026-10-26 (unofficial)
