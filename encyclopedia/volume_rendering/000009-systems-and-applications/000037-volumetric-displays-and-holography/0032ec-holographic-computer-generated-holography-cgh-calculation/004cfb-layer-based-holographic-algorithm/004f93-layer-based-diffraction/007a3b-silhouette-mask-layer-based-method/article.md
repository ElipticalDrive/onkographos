# Silhouette-mask Layer-based Method

Also called: SM-LBM

## Overview
The Silhouette-mask Layer-based Method (SM-LBM) computes a 3D hologram from a Layered Depth Image (LDI) or voxel grid by utilizing ultra-dense depth partitioning to eliminate artifacts arising from mixing geometric and wave optics models [S1]. It replaces traditional geometric occlusion with wave-optics-based occlusion using binary silhouette masks, distinguishing itself from standard layer-based diffraction methods by explicitly handling inter-layer visibility through mask multiplication before amplitude accumulation [S1].

## How it works
**Inputs and Outputs**
*   **Input:** A Layered Depth Image (LDI) consisting of $N$ layers [S1]. Each layer $n$ ($1 \le n \le N$) provides an amplitude map $A_n \in \mathbb{R}^{R_x \times R_y}$ and an initial complex amplitude distribution $L_n \in \mathbb{C}^{R_x \times R_y}$ [S1]. $R_x$ and $R_y$ are the spatial resolutions along the x and y axes [S1].
*   **Output:** A final complex hologram field at the hologram plane [S1].
*   **Parameters:**
    *   $N$: Total number of depth layers [S1].
    *   $d_l$: Layer thickness, must be positive [S1].
    *   $\lambda$: Wavelength of light [S1].
    *   $\mu, \nu$: Spatial frequencies along x and y directions, arrays of shape $R_x \times R_y$ [S1].
    *   $z_n$: Signed distance from the $n$-th layer to the hologram plane (negative if behind) [S1].
    *   $d_{1\to H}$: Distance from layer 1 to the hologram plane [S1].

**Data Structures**
*   $L_n$: Complex amplitude of layer $n$ [S1].
*   $A_n$: Amplitude of layer $n$ [S1].
*   $M_n$: Binary silhouette mask for layer $n$, shape $R_x \times R_y$ [S1].
*   $C_n$: Propagated complex field from layer $n$ to layer $n-1$ [S1].

**Algorithm Steps**
1.  **Initialize Layer Complex Amplitudes:** For each layer $n$, compute the initial complex amplitude $L_n$ [S1]. If only amplitude $A_n$ is provided, initialize the phase using a smooth, roughly zero-mean profile [S1]:
    $$ L_n = A_n \exp\left(i \frac{2\pi z_n}{\lambda}\right) $$
    where $z_n$ is the signed distance from the $n$-th layer to the hologram plane [S1].

2.  **Iterate Backwards from $N$ to $2$:**
    For each layer $n$ from $N$ down to $2$:
    a. **Propagate:** Compute the complex field $C_{n-1}$ at the position of layer $n-1$ by propagating $L_n$ over distance $d_l$ using the Angular Spectrum Method (ASM) [S1]:
    $$ C_{n-1} = \text{ASM}(L_n, d_l) = \mathcal{F}^{-1}\left( \mathcal{F}(L_n) \odot \exp\left(i \frac{2\pi d_l}{\lambda} \frac{\mu^2 + \nu^2}{\lambda^2}\right) \right) $$
    where $\mathcal{F}$ and $\mathcal{F}^{-1}$ are the 2D Fourier and inverse Fourier transforms, and $\odot$ denotes element-wise (Hadamard) product [S1].
    
    b. **Compute Silhouette Mask:** Generate the binary mask $M_{n-1}$ for layer $n-1$ based on its amplitude $A_{n-1}$ [S1]:
    $$ M_{n-1}(x, y) = \begin{cases} 0 & \text{if } A_{n-1}(x, y) > 0 \\ 1 & \text{if } A_{n-1}(x, y) = 0 \end{cases} $$
    This mask represents the silhouette of the opaque parts of layer $n-1$ [S1].
    
    c. **Update Layer Amplitude:** Combine the propagated field from the deeper layer (masked by the current layer's silhouette) with the current layer's own complex amplitude [S1]:
    $$ L_{n-1} = C_{n-1} \odot M_{n-1} + L_{n-1} $$
    This step ensures that light from deeper layers is blocked by opaque pixels in the current layer [S1].

3.  **Final Propagation:** After iterating down to layer 1, propagate the updated complex amplitude $L_1$ to the hologram plane using ASM over distance $d_{1\to H}$ to obtain the final hologram [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def silhouette_mask_layer_based_method(layers, lambda_wavelength, layer_thickness, dist_L1_to_holo):
    """
    Compute hologram using Silhouette-mask Layer-based Method.
    
    Args:
        layers: List of N tuples (A_n, L_n). 
                A_n is amplitude map (R_x, R_y), L_n is initial complex amplitude (R_x, R_y).
                Ordered from layer 1 (front) at index 0 to layer N (back) at index N-1.
        lambda_wavelength: float, wavelength of light.
        layer_thickness: float, distance between adjacent layers (d_l).
        dist_L1_to_holo: float, distance from layer 1 to the hologram plane.
        
    Returns:
        complex_hologram: Complex array (R_x, R_y) at the hologram plane.
    """
    import numpy as np
    
    N = len(layers)
    R_x, R_y = layers[0][0].shape
    
    # Precompute spatial frequencies (angular)
    kx = np.fft.fftfreq(R_x, d=1.0) * 2 * np.pi
    ky = np.fft.fftfreq(R_y, d=1.0) * 2 * np.pi
    mu, nu = np.meshgrid(kx, ky)
    
    # Initialize L_n for all layers if not provided
    L = []
    for i in range(N):
        A_n, L_n = layers[i]
        if L_n is None:
            # z_n: signed distance from layer i+1 to hologram plane
            # Layer 1 is at dist_L1_to_holo, Layer N is further back
            z_n = dist_L1_to_holo + i * layer_thickness
            phase = np.exp(1j * 2 * np.pi * z_n / lambda_wavelength)
            L_n = A_n * phase
        L.append(L_n)

    # Iterate from layer N (index N-1) down to layer 2 (index 1)
    for i in range(N - 1, 0, -1):
        # Propagate L[i] (layer i+1) to position of L[i-1] (layer i)
        F_Ln = np.fft.fft2(L[i])
        asm_kernel = np.exp(1j * 2 * np.pi * layer_thickness / lambda_wavelength * (mu**2 + nu**2) / lambda_wavelength**2)
        C_prev = np.fft.ifft2(F_Ln * asm_kernel)
        
        # Compute mask for layer i (index i-1)
        A_prev = layers[i-1][0]
        M_prev = (A_prev == 0).astype(np.float64)
        
        # Update L[i-1]
        L[i-1] = C_prev * M_prev + L[i-1]

    # Final propagation from layer 1 (index 0) to hologram plane
    L_1 = L[0]
    F_L1 = np.fft.fft2(L_1)
    asm_kernel_final = np.exp(1j * 2 * np.pi * dist_L1_to_holo / lambda_wavelength * (mu**2 + nu**2) / lambda_wavelength**2)
    complex_hologram = np.fft.ifft2(F_L1 * asm_kernel_final)
    
    return complex_hologram
```

## Subtopics

### SM-LBM with Aberration Correction
A variant of SM-LBM that corrects depth-dependent global aberrations by processing occlusion without adding content, propagating back to the source layer, applying a correction kernel, and re-propagating [S1]. It is chosen when high-fidelity phase correction is required despite increased computational cost [S1].
*   **Definition:** Corrects global aberrations by isolating the occlusion effect of frontal layers on a specific layer $L_N$, correcting the resulting wavefront, and integrating results [S1].
*   **Steps:**
    1.  For layer $L_N$, process only the occlusion of frontal layers without adding their content (remove the $+ L_{n-1}$ term in the update equation) [S1].
    2.  After processing occlusion of all frontal layers, propagate the resulting wavefront back to the starting location of $L_N$ to obtain $L'_N$ [S1].
    3.  Perform aberration correction on $L'_N$ in the frequency domain: $L'_N C = \mathcal{F}^{-1}(\mathcal{F}(L'_N) \odot \Phi_{z_N})$ [S1].
    4.  Propagate $L'_N C$ to the target hologram plane [S1].
    5.  Repeat independently for every discretized depth (layer 1 to $N$) and integrate results at the target plane [S1].
*   **Parameters:** $\Phi_{z_N}$: Depth-dependent global aberration correction kernel in the Fourier domain [S1].
*   **Complexity:** Total propagation operations increase to $N^2/2$ compared to $N$ in standard SM-LBM [S1].

## Operating characteristics
*   **Time Complexity:** Standard SM-LBM requires $N$ propagation steps (one per layer transition) plus one final propagation, totaling $N+1$ ASM operations [S1]. The Aberration Correction variant requires $N^2/2$ propagation operations [S1].
*   **Memory Complexity:** Requires storing complex amplitude maps for each layer ($O(N \cdot R_x \cdot R_y)$) and intermediate propagated fields [S1].
*   **Performance:** SM-LBM is slow due to sequential occlusion processing [S1]. It is suitable for dataset synthesis where runtime is unimportant, but not for real-time display without acceleration (e.g., CNNs) [S1].
*   **Strengths:** Avoids artifacts from mixed geometric/wave optics models by using ultra-dense depth partitioning (e.g., 10,000 layers) [S1]. Handles complex occlusion accurately [S1].
*   **Limitations:** Computationally expensive for high $N$ [S1]. Aberration correction further increases cost [S1].
*   **When to use:** High-quality hologram dataset generation, offline synthesis [S1].
*   **When not to use:** Real-time holographic display without learned acceleration [S1].

## Background
The Silhouette-mask Layer-based Method (SM-LBM) was originally proposed to receive voxel grid input generated by slab-based rendering [S1]. It was adapted for Layered Depth Images (LDI) to avoid the scaling issues of voxel grids with increasing depth resolution [S1]. The method is cited in the context of generating the MIT-CGH-4K-V2 dataset for training deep learning models for holographic display [S1]. It addresses the issue where geometric occlusion for diffraction calculation causes minor artifacts [S1].

## Sources
[S1] End-to-end learning of 3D phase-only holograms for holographic display, https://www.nature.com/articles/s41377-022-00894-6, fetched 2026-10-29
