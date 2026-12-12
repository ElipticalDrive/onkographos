# Gerchberg-Saxton Algorithm

Also called: Iterative Phase Optimization, iterative phase retrieval

## Overview
The Gerchberg-Saxton algorithm is an iterative phase retrieval method used to calculate in-line phase holograms for phase-only spatial light modulators (SLMs) [S1, S2]. It solves the problem of encoding a desired intensity distribution into a phase-only hologram by treating object point phases as free variables to find interference patterns that result in constant required amplitude values across the hologram plane [S2]. Unlike amplitude-only or RGB-D methods, it specifically addresses the constraint that the eye does not detect image phase, allowing the algorithm to optimize phase values $\phi_o$ such that the hologram's amplitude becomes uniform [S2].

## How it works
**Inputs and Outputs:**
*   **Input:** Target intensity distribution $I_{target}$ on the object plane; hologram plane dimensions $N \times M$ [S2].
*   **Output:** Phase-only hologram $H(x,y) = \exp(i\phi_h(x,y))$ [S2].

**Data Structures:**
*   Complex field arrays for the object plane and hologram plane, typically stored as complex floating-point numbers (e.g., `complex64` or `complex128`) with shape $(N, M)$ [G].
*   Amplitude and phase masks for constraint enforcement, stored as real-valued arrays of shape $(N, M)$ [G].

**Steps:**
1.  **Initialization:** Initialize amplitude $a_h(x,y)$ as uniform values on the hologram plane, and set phase $\phi_h(x,y)$ to zero or random values [G].
2.  **Forward Propagation:** Propagate the field from the hologram plane to the object plane using a suitable propagation operator (e.g., Fourier Transform for far-field, or angular spectrum method for near-field) [G].
3.  **Object Plane Constraint:** Replace the amplitude of the propagated field with the square root of the target intensity $\sqrt{I_{target}(x,y)}$, while preserving the calculated phase [G].
4.  **Backward Propagation:** Propagate the constrained field back to the hologram plane using the inverse of the forward propagation operator [G].
5.  **Hologram Plane Constraint:** Enforce the phase-only constraint on the hologram plane by setting the amplitude to a constant value (typically 1) and preserving the calculated phase [S2].
6.  **Iteration:** Repeat steps 2-5 for a specified number of iterations [S2].

**Formulas:**
*   Forward propagation: $U_o^{(k)} = \mathcal{P}[U_h^{(k)}]$, where $\mathcal{P}$ is the propagation operator [G].
*   Object plane constraint: $U_o'^{(k)}(x,y) = \sqrt{I_{target}(x,y)} \cdot \exp(i \cdot \arg(U_o^{(k)}(x,y)))$ [G].
*   Backward propagation: $U_h^{(k+1)} = \mathcal{P}^{-1}[U_o'^{(k)}]$ [G].
*   Hologram plane constraint: $U_h'^{(k+1)}(x,y) = 1 \cdot \exp(i \cdot \arg(U_h^{(k+1)}(x,y)))$ [S2].

**Parameters:**
*   **Number of iterations:** Typically 10-100 [S2].

**Edge Cases and Pitfalls:**
*   **Speckle:** Iteratively optimized holograms tend to include undesirable high-frequency noise or speckle [S2].
*   **Convergence:** The algorithm may converge to local minima or exhibit stagnation if the target intensity contains zero values, leading to undefined phase calculations [G].
*   **Computational Expense:** The method is computationally expensive due to the need for many iterations [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def gerchberg_saxton(target_intensity, num_iterations, hologram_shape):
    """
    Computes a phase-only hologram using the Gerchberg-Saxton algorithm.
    
    Args:
        target_intensity: 2D array of target intensity values.
        num_iterations: Number of iterations to run.
        hologram_shape: Tuple (height, width) of the hologram plane.
        
    Returns:
        phase_hologram: 2D array of phase values in radians.
    """
    import numpy as np
    
    # [G] Initialize hologram plane field with unit amplitude and random phase
    hologram_field = np.exp(1j * 2 * np.pi * np.random.rand(*hologram_shape))
    
    for k in range(num_iterations):
        # [G] Forward propagation (far-field approximation via FFT)
        object_field = np.fft.fft2(hologram_field)
        
        # [G] Object plane constraint: replace amplitude with sqrt(target), keep phase
        current_phase = np.angle(object_field)
        safe_target_amplitude = np.where(target_intensity > 0, np.sqrt(target_intensity), 1.0)
        object_field_constrained = safe_target_amplitude * np.exp(1j * current_phase)
        
        # [G] Backward propagation (inverse FFT)
        hologram_field = np.fft.ifft2(object_field_constrained)
        
        # [S2] Hologram plane constraint: enforce phase-only (unit amplitude)
        hologram_field = np.exp(1j * np.angle(hologram_field))
        
    # Extract final phase
    phase_hologram = np.angle(hologram_field)
    return phase_hologram
```

## Subtopics

### Weighted Fourier Iterative Algorithm
The Weighted Fourier Iterative Algorithm is an iterative method to design Computer-Generated Holograms (CGHs) by finding a phase distribution on the hologram plane that approximates a target focal pattern, used to generate multiple simultaneous focal points for voxel positioning [S3]. It sets itself apart from the base Gerchberg-Saxton algorithm by introducing a weighting function $w(k)$ that is iteratively updated to control convergence and improve uniformity among reconstructed focal points [S3]. It is chosen for its high uniformity and simplicity of implementation based on iterative fast Fourier transform operations [S3].

**Steps:**
1.  **Initialization:** Initialize amplitude $a_h(x,y)$ as uniform values on the hologram plane. Form initial phase $\phi_h$ by inverse Fourier transform of complex amplitude constructed with the target pattern [S3].
2.  **Iteration Step $k$:**
    *   Compute reconstructed plane amplitude $u_r^{(k)}(\nu_x, \nu_y)$ using Fourier transform: $u_r^{(k)}(\nu_x, \nu_y) = \mathcal{F}[u_h^{(k)}(x,y)]$, where $u_h^{(k)}(x,y) = a_h(x,y)\exp(i\phi_h(x,y))$ [S3].
    *   Constrain reconstructed plane amplitude to desired distribution $a_t(\nu_x, \nu_y)$ using weighting function $w(k+1)$: $u_r^{(k+1)}(\nu_x, \nu_y) = w^{(k+1)}(\nu_x, \nu_y) a_t(\nu_x, \nu_y) \exp(i\phi_r(\nu_x, \nu_y))$, where $\phi_r = \arg(u_r^{(k)})$ [S3].
    *   Update weighting function iteratively: $w^{(k+1)}(\nu_x, \nu_y) = w^{(k)}(\nu_x, \nu_y) \left\{ a_t(\nu_x, \nu_y) |u_r^{(k)}(\nu_x, \nu_y)| \right\}^\alpha$ [S3].
3.  **Final Output:** Generate optimal $\phi_h$ as CGH by calculating $\arg(u_h)$ after iterations [S3].

**Parameters:**
*   $\alpha$: Adjustable parameter controlling convergence. Typical value: 0.1 [S3].

**Formulas:**
*   $u_r(\nu_x, \nu_y) = \mathcal{F}[u_h(x,y)]$, where $u_h(x,y) = a_h(x,y)\exp(i\phi_h(x,y))$ [S3].
*   $u_r^{(k+1)}(\nu_x, \nu_y) = w^{(k+1)}(\nu_x, \nu_y) a_t(\nu_x, \nu_y) \exp(i\phi_r(\nu_x, \nu_y))$ [S3].
*   $w^{(k+1)}(\nu_x, \nu_y) = w^{(k)}(\nu_x, \nu_y) \left\{ a_t(\nu_x, \nu_y) |u_r^{(k)}(\nu_x, \nu_y)| \right\}^\alpha$ [S3].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [G] Standard FFT-based implementations scale as $O(N^2 \log N)$ per iteration.
*   **Memory Complexity:** Not given in the sources. [G] Requires $O(N^2)$ for storing complex fields on both planes.
*   **Measured Performance:** The algorithm is numerically accurate but computationally expensive compared to non-iterative methods [S2].
*   **Strengths:** It is the most common method to compute phase-only holograms and can handle complex target intensity distributions [S2]. Modern variations add error compensation and "do not care" regions to increase performance [S2].
*   **Limitations:** Iteratively optimized holograms tend to include undesirable high-frequency noise or speckle [S2].
*   **When to Use:** When phase-only SLMs are used and high-quality holograms are required, and computational resources allow for iterative optimization [S2].
*   **When Not to Use:** Not given in the sources.

## Background
The Gerchberg-Saxton algorithm was introduced by Gerchberg and Saxton in 1972 [S2]. It is widely used to generate in-line phase holograms for single and multiple SLM setups, including color reconstructions using three SLMs for red, green, and blue channels [S1]. It has been used at Bilkent University, Turkey, since the early 1990s [S1]. Modern variations have been developed to address its limitations, such as adding error compensation and defining "do not care" regions [S2].

## Sources
[S1] Digital Holographic Three-Dimensional Video Displays, https://doi.org/10.1109/jproc.2010.2098430, fetched 2026-10-26
[S2] Holographic near-eye displays for virtual and augmented reality, https://doi.org/10.1145/3072959.3073624, fetched 2026-10-30
[S3] Dual-Path Holographic Laser-Excited Volumetric Display, https://doi.org/10.1145/3816042, fetched 2026-10-27
