# SPH Kernel Implementation
Also called: SPH Kernels

## Overview
The SPH Kernel Implementation provides a polymorphic interface for evaluating Smoothed Particle Hydrodynamics (SPH) kernels to calculate particle density and support voxelization for volume rendering [S1, unofficial]. It is designed for astrophysical simulations, supporting data formats such as OpenGADGET, ChaNGa, and HACC [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Particle position $\mathbf{x}_i$, particle mass $m_i$, smoothing length $h_i$, and kernel type identifier [S1, unofficial].
*   **Output:** Kernel value $W(\mathbf{x}_i)$, kernel derivative $\nabla W(\mathbf{x}_i)$, and density contribution $\rho_i$ [S1, unofficial][G].

**Data Structures:**
The module uses a polymorphic interface supporting both CPU and GPU execution [S1, unofficial]. Concrete kernel classes store the smoothing length $h$ and particle data [G]. The voxelization process extends the algorithm from [Pri07] to 3D voxels [S1, unofficial].

**Supported Kernels:**
The module supports the cubic B-spline, quintic B-spline, Wendland C2, C4, C6, and C8 kernels [S1, unofficial]. Each kernel provides closed-form expressions for the value and its 3D derivative [S1, unofficial].

**Method Steps:**
1.  Compute Euclidean distance $r = \|\mathbf{x} - \mathbf{x}_i\|$ between the query point and particle center [G].
2.  Calculate normalized distance $q = r/h$ [G].
3.  Evaluate $W(q)$ and radial derivative $dW/dq$ using the selected kernel's closed-form expression [S1, unofficial].
4.  Compute 3D gradient $\nabla W(\mathbf{x}) = \frac{\mathbf{x} - \mathbf{x}_i}{r} \frac{1}{h} \frac{dW}{dq}$ [G].
5.  Apply SPH weight and density bias correction using particle mass $m_i$ and smoothing length $h_i$ [S1, unofficial].
6.  Accumulate contributions into 3D voxels using the extended [Pri07] algorithm [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def evaluate_sph_kernel(particle_pos, query_pos, smoothing_length, kernel_type):
    """
    Evaluates SPH kernel value and 3D gradient.
    """
    diff = query_pos - particle_pos
    r = length(diff)
    
    # Guard against division by zero at particle center
    if r == 0:
        return 0.0, [0.0, 0.0, 0.0]
        
    # Normalized distance
    q = r / smoothing_length
    
    # Compact support check
    if q > 1.0:
        return 0.0, [0.0, 0.0, 0.0]
        
    # Evaluate closed-form value W(q) and radial derivative dW/dq for the selected kernel [G]
    # The module provides closed-form expressions for cubic/quintic B-splines and Wendland C2-C8 [S1, unofficial]
    w_val, w_deriv = evaluate_kernel_radial(q, kernel_type) # Implementation-specific [G]
    
    # 3D gradient: dW/dx = (diff / r) * (dW/dq / h)
    scale = w_deriv / (smoothing_length * r)
    grad = [diff[0] * scale, diff[1] * scale, diff[2] * scale]
        
    return w_val, grad
```

## Subtopics

### [Anisotropic SPH Kernel](18763-anisotropic-sph-kernel.md)
Anisotropic SPH is a particle-based volume rendering technique that reconstructs fluid surfaces by weighting particle contributions using an ellipsoidal support domain defined by an anisotropy matrix. It differs from its parent, Isotropic SPH, by replacing the spherical support radius with a directional matrix, allowing the kernel footprint to align with fluid surface geometry and thereby reducing artifacts on free surfaces.

## Operating characteristics
**Time and Memory Complexity:**
Neighbor search uses a kd-tree [Ben75] [S1, unofficial]. Exact complexity metrics are not given in the sources [G].

**Measured Performance:**
Specific performance metrics are not given in the sources [G]. The implementation supports both CPU and GPU execution [S1, unofficial].

**Strengths and Limitations:**
*   **Strengths:** Closed-form expressions for derivatives enable accurate gradient-based operations [S1, unofficial]. Support for multiple high-order kernels (Wendland C2-C8) allows tuning of smoothness [S1, unofficial].
*   **Limitations:** Requires careful handling of smoothing length $h$ and particle mass for density bias correction [S1, unofficial]. The voxelization algorithm is an extension of [Pri07] to 3D, with boundary conditions not detailed in the sources [S1, unofficial].

**When to Use:**
Use when visualizing astrophysical particle simulations (e.g., GADGET, ChaNGa, HACC formats) where accurate density estimation and smooth interpolation are required [S1, unofficial].

## Background
The implementation is based on the C++ module defined in [Bös25], which provides a polymorphic interface for SPH kernels [S1, unofficial]. It is used in the context of "Visualizing the Cosmos," bridging astrophysical simulations with volume rendering [S1, unofficial]. The voxelization extends the algorithm from [Pri07] to 3D voxels [S1, unofficial].

## Sources
[S1] Visualizing the Cosmos: Bridging Astrophysical Simulations with Volume Rendering, https://doi.org/10.2312/visgap.20261003, fetched 2026-10-26 (unofficial)
