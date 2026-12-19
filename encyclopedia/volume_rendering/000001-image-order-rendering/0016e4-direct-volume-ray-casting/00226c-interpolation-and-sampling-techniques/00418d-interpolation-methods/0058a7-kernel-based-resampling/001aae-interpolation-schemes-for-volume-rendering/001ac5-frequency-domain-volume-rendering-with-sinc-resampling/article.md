# Frequency Domain Volume Rendering with Sinc Resampling

Also called: FD method, Frequency Domain Volume Rendering with Shear-Warp Factorization, Frequency domain based method, High-Quality Resampling in Frequency Domain, Resampling in the Frequency Domain

## Overview
Frequency Domain Volume Rendering (FD method) is a volume rendering algorithm that performs resampling (zooming, shearing, and shifting) using the ideal interpolation filter (sinc) to achieve the best theoretical reconstruction quality [S1]. It solves the problem of blurring and aliasing artifacts associated with spatial domain interpolation, particularly for large zoom factors, by exploiting signal processing theorems such as the shifting, packing, and derivative theorems [S1]. Unlike spatial domain methods like [Trilinear Interpolation](1531-trilinear-interpolation.md) or [Fast tri-cubic interpolation](848-fast-tri-cubic-interpolation.md), which approximate the sinc function with finite kernels, the FD method implements the sinc filter exactly in the frequency domain, allowing perfect reconstruction of the original signal if the sampling adhered to the Nyquist criteria [S1].

## How it works
The method integrates frequency domain resampling into the Shear-Warp factorization pipeline [S1]. It transforms volume slices into the frequency domain to perform zooming and sub-voxel shifting, then composites them in the spatial domain [S1].

### Inputs and Outputs
*   **Input:** A 3D volume dataset $V(x,y,z)$ with dimensions $I \times J \times K$ [S1].
*   **Output:** A 2D rendered image [S1].
*   **Parameters:**
    *   $s$: Sampling distance in the k-direction (view direction). Typical value: 0.05 [S1].
    *   $N$: Neighborhood extend for Lanczos windowing if used in hybrid variants (not given for pure FD method) [S2, unofficial].
    *   $M$: Maximal volume extension (max of $I, J, K$) [S1].
    *   $z$: Scene scale factor [S1].

### Data Structures
*   **Volume Data:** 3D array of real values [S1].
*   **Frequency Domain Data:** 3D array of complex values [S1]. Due to the Hermitian symmetry of real-valued signals, memory can be optimized by storing only half the spectrum [S1].
*   **Gradient Volumes:** Three 3D arrays for partial derivatives $\frac{\partial V}{\partial x}, \frac{\partial V}{\partial y}, \frac{\partial V}{\partial z}$, computed via the derivative theorem [S1].
*   **Intermediate Image:** 2D array of color/alpha values, size $N \times N$ where $N = \sqrt{3} \cdot z \cdot M$ [S1].

### Algorithm Steps

1.  **Gradient Estimation:**
    *   Create three copies of the original volume $V$ [S1].
    *   Compute the 3D Discrete Fourier Transform (DFT) for each copy [S1].
    *   Apply the derivative theorem: multiply the frequency domain representation by $i \cdot 2\pi \cdot f_x$, $i \cdot 2\pi \cdot f_y$, and $i \cdot 2\pi \cdot f_z$ respectively to obtain the frequency domain gradients [S1].
    *   Process these frequency-domain gradient volumes through the same rendering pipeline as the density volume [S1].

2.  **Shear-Warp Transformation Setup:**
    *   Calculate shear coefficients $(s_i, s_j)$ and translation values $(t_i, t_j)$ based on the view matrix (Lacroute's method) [S1].
    *   Determine the displacement $a_{xk}$ for each slice $k$ in directions $x \in \{i, j\}$ [S1].
    *   Split $a_{xk}$ into a spatial domain component $a_{xkSD}$ (integer multiple of voxel lengths) and a frequency domain component $a_{xkFD}$ (fraction of a voxel length) [S1].

3.  **Resampling in Frequency Domain (Zoom and Shift):**
    *   **Zoom (i and j directions):**
        *   To achieve a desired slice resolution $(I_0, J_0)$, zero-pad the frequency domain representation of each slice [S1].
        *   Calculate the required padding size $K'$ (for k-direction) or $I', J'$ (for i/j directions) using the relationship:
            $$ \frac{s'}{s} = \frac{K}{K'} \implies K' = \frac{sK}{s'} $$
            where $s$ is the original sampling distance and $s'$ is the target distance [S1].
        *   Round padding to the nearest integer [S1]. If padding $> 50$, the deviation from the desired zoom factor is $< \pm 1.0\%$ [S1].
        *   Apply zero-padding in the frequency domain [S1].
    *   **Shift (Sub-voxel):**
        *   Apply the shifting theorem: multiply the frequency domain slice by a phase shift factor $e^{-i 2\pi f \cdot a_{xkFD}}$ to achieve the fractional shift $a_{xkFD}$ [S1].
        *   [G] To prevent wrapping artifacts due to the periodic assumption of the DFT, a symmetric spatial domain zero-pad of one voxel should be added before the IDFT if the shift is large [S1].

4.  **Transformation to Sheared Object Space:**
    *   Perform an Inverse Fourier Transform (IDFT) in the k-direction, keeping i and j in the frequency domain (if processing slice-by-slice or using partial transforms) [S1].
    *   Perform IDFT in the i and j directions to return the slice to the spatial domain [S1].
    *   Apply the integer spatial shift $a_{xkSD}$ by moving the slice data in memory [S1].
    *   The volume is now in sheared object space, with slices aligned perpendicular to the view vector [S1].

5.  **Compositing:**
    *   For each resampled slice, apply transfer functions (opacity/color) to density data [S1].
    *   Combine gradient vectors (if computed) to compute lighting/shading [S1].
    *   Composite slices into the 2D intermediate image along the k-axis using the "over" operator [PD84]:
        $$ C_{out} = C_{in} + C_{slice} \cdot \alpha_{slice} \cdot (1 - \alpha_{in}) $$
        $$ \alpha_{out} = \alpha_{in} + \alpha_{slice} \cdot (1 - \alpha_{in}) $$
    *   [S1]

6.  **Warping:**
    *   Apply a 2D warping transformation to the intermediate image to produce the final image [S1].
    *   Transform pixel coordinates from image space to sheared-object space using the inverse warping matrix [S1].
    *   Interpolate pixel values from the intermediate image using a higher-order spatial domain filter (e.g., Catmull-Rom spline) to maintain high quality during the final perspective correction [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def frequency_domain_volume_rendering(volume, view_matrix, transfer_function):
    """
    Renders a volume using frequency domain resampling.
    volume: 3D array (I, J, K) of real values
    view_matrix: 4x4 matrix defining the camera
    transfer_function: function mapping (density, gradient) -> (color, alpha)
    """
    I, J, K = volume.shape

    # 1. Gradient Estimation
    # Create three copies and compute 3D DFT [S1]
    vol_freq = np.fft.fftn(volume)
    fx = np.fft.fftfreq(I) * I
    fy = np.fft.fftfreq(J) * J
    fz = np.fft.fftfreq(K) * K
    Fx, Fy, Fz = np.meshgrid(fx, fy, fz, indexing='ij')
    
    # Multiply by frequency coordinates to apply derivative theorem [S1]
    grad_x_freq = vol_freq * (1j * 2 * np.pi * Fx)
    grad_y_freq = vol_freq * (1j * 2 * np.pi * Fy)
    grad_z_freq = vol_freq * (1j * 2 * np.pi * Fz)
    
    # Process gradient volumes through the same rendering pipeline as density volume [S1]
    grad_x = np.real(np.fft.ifftn(grad_x_freq))
    grad_y = np.real(np.fft.ifftn(grad_y_freq))
    grad_z = np.real(np.fft.ifftn(grad_z_freq))

    # 2. Shear-Warp Setup
    # Calculate shear coefficients and translations based on Lacroute's method [S1]
    # Not given in the sources.
    shear_coeffs = np.array([0.0, 0.0])
    translations = np.array([0.0, 0.0])

    # Image buffer size calculation [S1]
    M = max(I, J, K)
    z_scale = 1.0 # Scene scale factor
    N = int(np.sqrt(3) * z_scale * M)
    intermediate_image = np.zeros((N, N, 4)) # RGBA

    # 3. Process slices along k-axis
    for k in range(K):
        slice_data = volume[:, :, k]
        slice_grads = (grad_x[:, :, k], grad_y[:, :, k], grad_z[:, :, k])

        # Split displacement into spatial (SD) and frequency (FD) components [S1]
        shift_i = translations[0] * k
        shift_j = translations[1] * k
        shift_i_SD = int(np.round(shift_i))
        shift_i_FD = shift_i - shift_i_SD
        shift_j_SD = int(np.round(shift_j))
        shift_j_FD = shift_j - shift_j_SD

        # 4. Frequency Domain Resampling
        slice_freq = np.fft.fft2(slice_data)
        fi, fj = np.meshgrid(np.fft.fftfreq(I) * I, np.fft.fftfreq(J) * J, indexing='ij')

        # Apply fractional shift via phase multiplication (Shifting Theorem) [S1]
        phase = np.exp(-1j * 2 * np.pi * (fi * shift_i_FD + fj * shift_j_FD))
        slice_freq = slice_freq * phase

        # Apply zoom via zero-padding in frequency domain [S1]
        # Target resolution (I0, J0) based on desired sampling distance s'
        # K' = s * K / s' (adapted for 2D slice) [S1]
        I0, J0 = I, J # Target resolution calculation based on s' = s * K / K' [S1]. Not given in the sources.
        slice_freq_padded = np.zeros((I0, J0), dtype=complex)
        ci, cj = I // 2, J // 2
        pi, pj = I0 // 2, J0 // 2
        slice_freq_padded[pi - ci:pi + ci, pj - cj:pj + cj] = slice_freq
        slice_freq = slice_freq_padded

        # Inverse FFT to spatial domain [S1]
        resampled_slice = np.real(np.fft.ifft2(slice_freq))

        # 5. Integer Spatial Shift [S1]
        resampled_slice = np.roll(resampled_slice, shift_i_SD, axis=0)
        resampled_slice = np.roll(resampled_slice, shift_j_SD, axis=1)

        # 6. Compositing
        # Apply transfer function and lighting
        density = resampled_slice
        color, alpha = transfer_function(density, slice_grads)

        # Composite into intermediate image using 'over' operator [S1]
        for y in range(resampled_slice.shape[0]):
            for x in range(resampled_slice.shape[1]):
                # Calculate intermediate image coordinates
                iy = int(y * shear_coeffs[0] + shift_i_SD + N // 2)
                ix = int(x * shear_coeffs[1] + shift_j_SD + N // 2)
                if 0 <= iy < N and 0 <= ix < N:
                    # 'over' operator
                    alpha_in = intermediate_image[iy, ix, 3]
                    denom = alpha + alpha_in * (1 - alpha)
                    if denom > 1e-8:
                        intermediate_image[iy, ix, 0:3] = (color * alpha + intermediate_image[iy, ix, 0:3] * alpha_in * (1 - alpha)) / denom
                        intermediate_image[iy, ix, 3] = denom

    # 7. Warping
    # Inverse warping matrix transformation with Catmull-Rom interpolation
    # Not given in the sources.
    final_image = intermediate_image
    return final_image
```

### Edge Cases and Pitfalls
*   **Aliasing:** Data not sampled alias-free (violating Nyquist criteria) will show strong ringing artifacts (Gibbs phenomenon) [S1].
*   **Periodicity:** The DFT assumes periodic signals. Discontinuities at the boundaries of the volume or slices cause wrapping artifacts [S1]. This requires special care, such as mirrored extension or symmetric zero-padding [S1].
*   **Performance:** The method is computationally expensive and does not run at interactive rates in standard implementations [S1]. Calculating gradients for the whole volume, even if only a subset is visible, adds significant overhead [S1].
*   **Zooming Overhead:** Zooming requires resampling every volume slice, which is more costly than warping the final image [S1].

## Subtopics

### [Frequency Domain Depth Cueing via Impulse Shifting](862-frequency-domain-depth-cueing-via-impulse-shifting.md)
Implements distance-based weighting in the frequency domain by modifying the filter via complex shifts, avoiding explicit spatial convolution.

### [Ideal Low-Pass Filter (Rect Filter)](2085-ideal-low-pass-filter-rect-filter.md)
The theoretical optimum for band-limited reconstruction, serving as the reference standard for the sinc filter used in FD rendering.

### [POCS Resampling Filter Design](6373-pocs-resampling-filter-design.md)
Constructs an optimal resampling filter for FVR that approximates the sinc filter while respecting spatial and frequency constraints.

## Operating characteristics
*   **Time Complexity:** Proportional to the number of volume slices and the cost of 3D FFTs [S1].
*   **Memory Complexity:** High, due to storing complex frequency domain data and gradient volumes [S1]. Can be reduced by half by exploiting Hermitian symmetry of real-valued data [S1].
*   **Quality:** Superior to spatial domain filters (linear, B-spline, Catmull-Rom) for zoom factors > 2.0, with the lowest RMS error for zooming and sub-pixel shifting [S1].
*   **Limitations:** Not suitable for interactive rendering in current implementations. Sensitive to aliasing in source data. Requires custom GPU implementation as hardware lacks direct support for high-order interpolation [S2, unofficial]. On GPU hardware, this can be implemented using an Input-Side scheme with multi-texturing and blending [S2, unofficial].

## Background
The method was developed to address the limitations of spatial domain interpolation in volume rendering, particularly the blurring caused by windowed sinc or polynomial filters [S1]. It exploits fundamental signal processing theorems: the shifting theorem (for sub-voxel translation), the packing theorem (for zooming via zero-padding), and the derivative theorem (for gradient estimation) [S1]. It is used for high-quality rendering of synthetic datasets (e.g., $\rho_{ml}$) and real-world datasets (Stanford Bunny, Leopard Gecko) [S1].

## Sources
[S1] High-Quality Volume Rendering with Resampling in the Frequency Domain, https://doi.org/10.2312/vissym/eurovis05/085-092, fetched 2026-10-26
[S2] (PDF) Fourier volume rendering on the GPU using a split- ..., https://www.researchgate.net/publication/220838994_Fourier_volume_rendering_on_the_GPU_using_a_split-stream-FFT, fetched 2026-10-31 (unofficial)
