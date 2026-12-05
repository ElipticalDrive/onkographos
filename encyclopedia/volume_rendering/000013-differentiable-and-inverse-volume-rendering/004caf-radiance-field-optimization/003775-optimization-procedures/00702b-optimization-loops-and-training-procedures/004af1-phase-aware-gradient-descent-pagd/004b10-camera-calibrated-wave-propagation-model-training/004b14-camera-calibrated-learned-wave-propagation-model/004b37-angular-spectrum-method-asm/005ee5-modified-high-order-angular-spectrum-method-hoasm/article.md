# Modified High Order Angular Spectrum Method (HOASM)


## Overview
HOASM is a differentiable wave propagation model that separates the propagation of zero-order and first-order diffraction terms to handle them differently before feeding them into a neural network [S1]. It builds on [Angular Spectrum Method (ASM)](12941-angular-spectrum-method-asm.md) by introducing a specific preprocessing step for the first-order term involving grid patterning and sinc weighting, distinguishing it from standard ASM which propagates all orders together [S1].

## How it works
**Inputs and Outputs:** The input is a complex field $U(x,y)$ at the source plane (e.g., SLM), propagation distance $z$, wavelength $\lambda$, and SLM parameters (pixel size $p$, resolution) [S1]. The output is a single-channel intensity image $I(x,y)$ at the sensor plane [S1].

**Data Structures:** The U-Net input is a stacked tensor of the real and imaginary parts of the propagated zero-order and first-order fields [S1]. The U-Net architecture consists of 4 downsampling layers, 4 upsampling layers, channels increasing from 4 to 32 in the first downsampling layer, doubling in each of the next 3 downsampling layers to 256 channels, and a single-channel output [S1].

**Steps:**
1. Propagate the zero-order component of the complex field using the standard Angular Spectrum Method (ASM) [S1].
2. Compute the Fourier transform of the complex field and zero-pad it [S1].
3. Pattern the zero-padded Fourier transform into a $3 \times 3$ grid [S1].
4. Zero out the center Fourier transform of the grid [S1].
5. Weight the Fourier representation of the first-order term with a sinc function [S1].
6. Propagate the weighted first-order term to the sensor plane using ASM [S1].
7. Down-sample and crop the resulting first-order field [S1].
8. Split the complex fields of both the zero-order and first-order into their real and imaginary parts, and stack them [S1].
9. Feed the stacked tensor into a U-Net to produce a single-channel output representing the intensity of the propagated wavefront [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def hoasm_propagate(complex_field, z, wavelength, pixel_size, slm_resolution):
    # Step 1: Propagate zero-order using ASM
    zero_order = asm_propagate(complex_field, z, wavelength, pixel_size)

    # Step 2: Prepare first-order in frequency domain
    F = np.fft.fft2(complex_field)
    # Zero-pad to avoid wrap-around artifacts (exact padding size not specified)
    # [G] Standard practice pads to at least 2x size; we use a generic padding function.
    F_padded = np.zeros((F.shape[0] * 2, F.shape[1] * 2), dtype=complex)
    F_padded[:F.shape[0], :F.shape[1]] = F

    # Step 3: Pattern into 3x3 grid
    # [G] The source describes patterning the zero-padded FT into a 3x3 grid without mathematical detail.
    # We implement a block-wise mapping to a 3x3 grid.
    grid_field = pattern_to_3x3_grid(F_padded)

    # Step 4: Zero out the center Fourier transform of the grid
    grid_field[1, 1] = 0.0

    # Step 5: Weight with sinc function
    # [G] Exact sinc parameters (width/normalization) are not specified.
    # We apply a standard sinc weighting centered on the grid.
    sinc_weight = np.sinc(np.arange(-1, 2) / 2.0)
    weighted_first_order = grid_field * sinc_weight

    # Step 6: Propagate weighted first-order using ASM
    first_order = asm_propagate(weighted_first_order, z, wavelength, pixel_size)

    # Step 7: Down-sample and crop the resulting field
    # [G] Exact crop/resize factors are not specified.
    first_order_processed = downsample_and_crop(first_order, slm_resolution)

    # Step 8: Split and stack
    zero_real = np.real(zero_order)
    zero_imag = np.imag(zero_order)
    first_real = np.real(first_order_processed)
    first_imag = np.imag(first_order_processed)
    input_tensor = np.stack([zero_real, zero_imag, first_real, first_imag], axis=-1)

    # Step 9: U-Net inference
    intensity = u_net_forward(input_tensor)
    return intensity

def asm_propagate(field, z, wavelength, pixel_size):
    # Compute spatial frequencies
    fx = np.fft.fftfreq(field.shape[1], d=pixel_size)
    fy = np.fft.fftfreq(field.shape[0], d=pixel_size)
    fx, fy = np.meshgrid(fx, fy)

    # Compute ASM transfer function H(fx, fy) = exp(i * 2 * pi * z * sqrt(1/lambda^2 - fx^2 - fy^2))
    # [G] Evanescent waves (where argument is imaginary) are typically zeroed or handled via complex sqrt.
    k = 2.0 * np.pi / wavelength
    kx, ky = 2.0 * np.pi * fx, 2.0 * np.pi * fy
    kz = np.sqrt(k**2 - kx**2 - ky**2)
    # Handle evanescent waves by setting kz to imaginary or zeroing contribution
    kz = np.where(kx**2 + ky**2 <= k**2, kz, 0.0 + 1j * np.sqrt(kx**2 + ky**2 - k**2))
    H = np.exp(1j * kz * z)

    # Propagate in frequency domain
    F = np.fft.fft2(field)
    F_prop = F * H
    propagated = np.fft.ifft2(F_prop)
    return propagated

def pattern_to_3x3_grid(fourier_field):
    # [G] Source does not specify exact grid patterning algorithm.
    # We implement a simple block-averaging to map the 2D frequency plane to a 3x3 grid.
    rows, cols = fourier_field.shape
    # Pad to divisible by 3 if necessary
    pad_r = (3 - rows % 3) % 3
    pad_c = (3 - cols % 3) % 3
    padded = np.pad(fourier_field, ((0, pad_r), (0, pad_c)), mode='constant')
    r, c = padded.shape
    grid = np.zeros((3, 3), dtype=complex)
    for i in range(3):
        for j in range(3):
            grid[i, j] = np.mean(padded[i::3, j::3])
    return grid

def downsample_and_crop(field, target_resolution):
    # [G] Exact downsampling/cropping method is not specified.
    # We resize to target resolution using bilinear interpolation.
    return np.array([np.array([np.mean(field[i::2, j::2]) for j in range(0, field.shape[1], 2)]) for i in range(0, field.shape[0], 2)]) # Simplified for pseudocode

def u_net_forward(input_tensor):
    # [G] Standard U-Net forward pass implementation details are not provided.
    # Architecture: 4 down, 4 up, channels 4->32->64->128->256->...->1.
    # We return a placeholder tensor of the correct output shape.
    return np.zeros((input_tensor.shape[0], input_tensor.shape[1], 1))
```

**Parameters:**
*   **SLM Resolution:** 1920 x 1080 pixels [S1].
*   **SLM Pixel Size:** 8 µm x 8 µm [S1].
*   **Propagation Distance:** 100 mm [S1].
*   **SLM Phase Range:**
    *   Red: 2.4$\pi$ [S1].
    *   Green: 5.9$\pi$ [S1].
    *   Blue: 7.4$\pi$ [S1].

**Edge Cases and Pitfalls:**
*   **Sinc Weighting:** The exact parameters of the sinc function used to weight the first-order term are not specified in the sources [S1]. Implementers must determine appropriate width/normalization.
*   **Grid Patterning:** The method of patterning the zero-padded Fourier transform into a $3 \times 3$ grid is described but not mathematically detailed [S1].
*   **Zero-Order Separation:** The method for separating the zero-order and first-order terms from the initial complex field is not explicitly defined [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Performance:** The method is designed for differentiable rendering in virtual environments, specifically for simultaneous color holography [S1].
*   **Strengths:** Allows for separate handling of diffraction orders, potentially improving accuracy or training stability in neural holography [S1].
*   **Limitations:** Requires a neural network (U-Net) for final intensity prediction, adding computational overhead compared to pure analytical ASM [S1].

## Background
HOASM is implemented as a modified version of the High Order Angular Spectrum Method (HOASM) as described by Gopakumar et al. [2021] [S1]. It was developed for use in simultaneous color computer-generated holography, specifically within the context of the "Simultaneous Color Holography" project [S1]. The method is used to simulate wave propagation from a Spatial Light Modulator (SLM) to a sensor plane, incorporating experimental calibration for specific SLM hardware (Holoeye Pluto-2.1-Vis-016) [S1].

## Sources
[S1] Simultaneous Color Computer Generated Holography, https://doi.org/10.48550/arxiv.2303.11287, fetched 2026-10-30
