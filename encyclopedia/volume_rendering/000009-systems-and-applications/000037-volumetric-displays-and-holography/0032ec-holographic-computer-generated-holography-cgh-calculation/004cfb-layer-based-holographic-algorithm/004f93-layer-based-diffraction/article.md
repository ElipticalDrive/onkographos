# Layer-based diffraction

Also called: FFT-based holographic computation, Layer-based CGH Calculation, Layer-based hologram generation, Layer-based holographic rendering method, Layer-based method

## Overview
Layer-based diffraction is a method for calculating Computer Generated Holograms (CGHs) by numerically propagating light waves from compensated depth layers towards a hologram plane and summing the results [S1]. It solves the problem of generating high-quality, full-color holographic patterns for Spatial Light Modulators (SLMs) from 3D scene data, specifically addressing the computational bottleneck of large-scale FFT processors in hardware accelerators [S2]. It sets itself apart from sibling methods by utilizing a layer-based approach with 2D Inverse Fast Fourier Transforms (IFFTs) to compute optical field distributions, enabling real-time binocular color holography on single-chip FPGAs [S2].

## How it works
**Inputs and Outputs:**
The method takes 3D image data in RGB-D (Red, Green, Blue, and Depth) format as input, representing the 3D image projected onto the viewer's retina plane [S2]. It outputs amplitude-only hologram patterns $H(x, y; c)$ for each color channel $c$ (Red, Green, Blue) to be applied to the SLM [S1, S2].

**Data Structures:**
*   **Input Data:** RGB-D 3D image where the depth component defines the layer positions [S2].
*   **Intermediate Data:** Optical field distributions on the eye lens plane [S2]. Complex numbers are stored in memory using exactly 32 bits [S2].
*   **Output Data:** Amplitude-only hologram $H$ [S1]. The real part of the complex object wave $O$ is quantized onto $L=256$ discrete levels [S1].
*   **Representation:** Fixed-point number representation is used for all data processing and IFFT multiplications to minimize bit width [S2].

**Parameters:**
*   $\lambda_c$: Wavelength of color channel $c$ [S1].
*   $z_{\hat{i}}$: Compensated layer depth for layer $i$ [S1].
*   $L$: Number of discrete quantization levels for the hologram (typically 256) [S1].
*   $\Delta$: Scaling factor for quantization [S1].
*   Output Resolution: 3840 × 2160 pixels [S2].
*   Refresh Rate: 30 frames per second (fps) [S2].

**Steps:**
1.  **Input Acquisition:** Receive the RGB-D 3D image data from a rendering engine (e.g., Unity) or 3D camera [S2].
2.  **Layer Propagation (Left/Right Eyes):** For each eye (left and right), compute the complex-valued object wave $O(x, y; c)$ by propagating light waves from the compensated depth layers $U_i$ towards the hologram plane and summing them [S1].
    The propagation for layer $i$ of color channel $c$ is calculated using the Fresnel diffraction integral approximated via Fourier transform:
    $$ P_{z_{\hat{i}}} \{U_i\} = \frac{\exp(j \lambda_c z_{\hat{i}})}{j \lambda_c z_{\hat{i}}} \mathcal{F} \left\{ U_i(\xi, \eta; c) \exp\left( j \frac{\pi (\xi^2 + \eta^2)}{\lambda_c z_{\hat{i}}} \right) \exp\left( -j \frac{\pi (x^2 + y^2)}{\lambda_c z_{\hat{i}}} \right) \right\} $$
    Where:
    *   $U_i(\xi, \eta; c)$ is the field at layer $i$ in spatial coordinates $(\xi, \eta)$ [S1].
    *   $\mathcal{F}$ is the forward Fourier transform [S1].
    *   $z_{\hat{i}}$ is the intermediate compensated layer depth [S1].
    *   The total object wave is the sum over all $N_z$ layers:
        $$ O(x, y; c) = \sum_{i=0}^{N_z-1} P_{z_{\hat{i}}} \{U_i\} (x, y; c) $$
        [S1]
3.  **Hologram Generation:** Obtain the amplitude-only hologram $H(x, y; c)$ by shifting, scaling, and quantizing the real part of the object wave $O$ onto $L$ discrete levels:
    $$ H(x, y; c) = Q(\Re\{O(x, y; c)\}, L, \Delta) $$
    Where $\Re\{O\}$ is the real part of $O$, and $Q$ is the quantization function [S1].
4.  **Binocular Combination:** Compute holograms for both left and right eyes simultaneously and combine them into a single hologram pattern for the SLM [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def layer_based_diffraction(rgb_d_data, wavelengths, layer_depths, num_levels=256):
    """
    Computes layer-based diffraction holograms for left and right eyes.
    
    Args:
        rgb_d_data: Dictionary containing 'R', 'G', 'B' (2D arrays) and 'D' (2D array of depths).
        wavelengths: Dictionary mapping 'R', 'G', 'B' to lambda_c values.
        layer_depths: List of compensated layer depths z_hat_i.
        num_levels: Number of quantization levels L.
        
    Returns:
        combined_hologram: 2D array representing the combined binocular hologram.
    """
    # Initialize object waves for left and right eyes for each color channel
    object_wave_left = {c: zero_matrix_like(rgb_d_data[c]) for c in ['R', 'G', 'B']}
    object_wave_right = {c: zero_matrix_like(rgb_d_data[c]) for c in ['R', 'G', 'B']}
    
    # Process each color channel
    for c in ['R', 'G', 'B']:
        lambda_c = wavelengths[c]
        field = rgb_d_data[c]
        depth_map = rgb_d_data['D']
        
        # Sum contributions from all layers
        for z_hat_i in layer_depths:
            # Extract field contribution at this depth
            # Note: Sources do not specify exact layer extraction logic; standard depth thresholding applies.
            U_i = extract_layer(field, depth_map, z_hat_i)
            
            # Create coordinate grids for input plane (xi, eta) and output plane (x, y)
            xi, eta = create_coordinate_grid(U_i.shape)
            x, y = create_coordinate_grid(U_i.shape)
            
            # Compute phase terms per [S1] Eq 9
            phase_input = exp(1j * pi * (xi**2 + eta**2) / (lambda_c * z_hat_i))
            phase_output = exp(-1j * pi * (x**2 + y**2) / (lambda_c * z_hat_i))
            
            # Apply phases and compute forward Fourier transform
            transformed = fft2(U_i * phase_input * phase_output)
            
            # Apply scaling factor
            scale = exp(1j * lambda_c * z_hat_i) / (1j * lambda_c * z_hat_i)
            propagated_field = scale * transformed
            
            # Accumulate to object waves
            object_wave_left[c] += propagated_field
            object_wave_right[c] += propagated_field
            
    # Combine left and right eyes and quantize
    combined_real = zero_matrix_like(object_wave_left['R'])
    for c in ['R', 'G', 'B']:
        combined_real += real(object_wave_left[c]) + real(object_wave_right[c])
        
    # Quantize to L discrete levels per [S1]
    min_val = min(combined_real)
    max_val = max(combined_real)
    range_val = max_val - min_val if max_val != min_val else 1
    normalized = (combined_real - min_val) / range_val
    quantized = round(normalized * (num_levels - 1))
    
    return quantized

def extract_layer(field, depth_map, z_hat_i):
    # Threshold depth map to isolate layer at z_hat_i
    return field * (depth_map == z_hat_i)

def create_coordinate_grid(shape):
    # Generate standard spatial coordinate arrays for the given shape
    return meshgrid(range(shape[0]), range(shape[1]))

def fft2(matrix):
    # Standard 2D discrete Fourier transform
    return standard_fft2(matrix)
```

## Subtopics

### [Silhouette-mask Layer-based Method](24399-silhouette-mask-layer-based-method.md)
The Silhouette-mask Layer-based Method (SM-LBM) computes a 3D hologram from a Layered Depth Image (LDI) or voxel grid by utilizing ultra-dense depth partitioning to eliminate artifacts arising from mixing geometric and wave optics models. It replaces traditional geometric occlusion with wave-optics-based occlusion using binary silhouette masks, distinguishing itself from standard layer-based diffraction methods by explicitly handling inter-layer visibility through mask multiplication before amplitude accumulation. Choose this method when high-fidelity occlusion is required to prevent artifacts from overlapping layers in dense scenes.

### Fresnel Holography / Wavefront Propagation
CGH algorithms that process the light field using Fresnel or other wavefront propagation methods [S3]. Unlike Holographic Stereograms (HS), these can be applied globally or within hogels [S3]. They require different propagation kernels for different depths, resulting in a different calculation per pixel, which may make parallelization more difficult [S3]. True depth-varying Fresnel methods take roughly $O(m^4)$ operations, while a single-plane approximation takes $O(m^2 \log m)$ operations [S3]. Choose this method when higher accuracy in the near field is needed compared to FFT-based methods, accepting higher computational cost [S3].

## Operating characteristics
*   **Time Complexity:** The true depth-varying Fresnel method takes roughly $O(m^4)$ operations, but the layer-based FFT method used in the primary implementation leverages the efficiency of FFTs [S2, S3]. The single-plane approximation used in some variants takes $O(m^2 \log m)$ operations [S3]. The layer-based method using FFTs is considered computationally intensive for hardware accelerators due to the difficulty of building large-scale FFT processors, but this is overcome by highly parallel architectures [S2].
*   **Memory Complexity:** Complex numbers are stored using 32 bits [S2]. Fixed-point representation is used to minimize bit width [S2].
*   **Measured Performance:** A single-chip FPGA implementation achieves 3840 × 2160 resolution at 30 fps for binocular color holographic images [S2]. It can process scenes with 8 million voxels [S2].
*   **Strengths:** Generates high-quality holograms for real scenes; enables real-time binocular color holography; suitable for embedded systems (FPGA) [S2].
*   **Limitations:** FFT-based layer methods are traditionally unsuitable for CGH hardware accelerators due to the complexity of large-scale FFT processors [S2]. Requires different propagation kernels for different depths in true Fresnel variants, complicating parallelization [S3].
*   **When to use:** When real-time, high-resolution, full-color holographic video is required from 3D scenes, particularly in embedded or hardware-accelerated environments [S2].
*   **When not to use:** When computational resources are extremely limited and high frame rates are not critical, or when near-field accuracy is paramount and the $O(m^4)$ cost of true Fresnel propagation is acceptable [S3].

## Background
The method originates from research into holographic near-eye displays and slim-panel holographic video displays [S1, S2]. Key developments include the implementation of a single-chip FPGA holographic video processor capable of real-time binocular color holography [S2]. The approach builds on layer-based holographic algorithms that slice 3D models into parallel layers [13372-layer-based-holographic-algorithm.md]. It addresses the historical limitation that FFT-based layer methods were considered unsuitable for CGH hardware accelerators due to the difficulty of building large-scale FFT processors [S2].

## Sources
[S1] Holographic Near-eye Display with Real-time Embedded Rendering, https://doi.org/10.1145/3610548.3618179, fetched 2026-10-28
[S2] Slim-panel holographic video display, https://doi.org/10.1038/s41467-020-19298-4, fetched 2026-10-26
[S3] Holographic near-eye displays based on overlap-add stereograms, https://doi.org/10.1145/3355089.3356517, fetched 2026-11-01
