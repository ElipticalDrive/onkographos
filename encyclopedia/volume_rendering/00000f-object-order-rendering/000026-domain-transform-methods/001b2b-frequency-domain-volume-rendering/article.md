# Frequency Domain Volume Rendering

Also called: Frequency Domain Volume Rendering (FVR) on GPU, GPU FVR, GPU-based Frequency Domain Volume Rendering, Hardware-Accelerated FVR

## Overview
Frequency Domain Volume Rendering (FVR) transforms scalar data from the spatial domain into the frequency domain, extracts a 2D projection slice, and inverse-transforms it back to the spatial domain to produce the final image [S2, S3, S4, unofficial]. It solves the problem of high computational complexity in spatial domain projection by reducing the rendering stage complexity from $O(N^3)$ to $O(M^2 \log M)$, where $N$ is the volume resolution and $M$ is the output image resolution [S2, S4, unofficial]. Unlike standard spatial projection methods, FVR decouples the rendering performance from the dataset resolution, relying instead on the resolution of the projection slice [S3, unofficial]. It builds on [Domain-transform methods](28-domain-transform-methods.md) by utilizing the Projection-Slice Theorem to perform slicing in the spectral domain [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D scalar volume $f(x, y, z)$ of size $N_x \times N_y \times N_z$.
*   **Output:** A 2D rendered image of size $M_x \times M_y$.

**Data Structures:**
1.  **Frequency Volume:** A 3D texture representing the complex-valued 3D Discrete Fourier Transform (DFT) of the input volume [S2, unofficial].
    *   **Layout:** Two-channel 32-bit floating-point 3D texture (real and imaginary parts) [S2, unofficial].
    *   **Constraint:** Hardware implementations typically require dimensions to be powers of two. If the input volume is not a power of two, zero-padding is applied in the frequency domain [S2, unofficial].
2.  **Interpolation Kernel:** A 1D floating-point RGBA texture storing the discretized kernel of width four. Each channel stores one kernel tile. A single texture fetch at position $X$ returns 4 weight values [S5, unofficial].
3.  **Scramble Lookup:** A texture containing pre-computed bit-reversal indices for the FFT butterfly passes [S2, unofficial].

**Pre-processing (Off-line):**
1.  **Origin Rearrangement:** Rearrange spatial data to move the origin from the corner $[0,0,0]$ to the center of the data cube (wrap-around operation) [S2, unofficial].
2.  **Vignetting Correction (Optional):** Premultiply the original volume spatially with the reciprocal of the interpolation filter's frequency response to suppress vignetting artifacts in the final image [S3, unofficial].
3.  **3D FFT:** Perform a 3D Fast Fourier Transform on the rearranged data [S2, unofficial].
4.  **Frequency Rearrangement:** Rearrange the transformed data to center low frequencies [S2, unofficial].
5.  **Upload:** Upload the resulting complex 3D texture to GPU memory [S2, unofficial].

**Rendering Stage (On-GPU):**
The rendering stage consists of two sub-stages: Slicing and Inverse Transformation [S2, unofficial].

1.  **Slicing (Resampling):**
    *   Map the 3D frequency texture onto a proxy geometry (a single quad) stretched over the rendering target [S2, unofficial].
    *   Rotate the texture around the frequency volume origin to define the viewing direction [S2, unofficial].
    *   Resample the projection slice from the 3D texture onto the 2D proxy geometry using one of four interpolation schemes: Nearest Neighbor (NN) [S3, unofficial], Tri-linear (TL) [S3, unofficial], Tri-cubic (TC) using a cubic B-spline filter [S3, unofficial], or Windowed Sinc using a Blackman window of width four [S3, unofficial].
    *   For higher-order interpolation (TC, Sinc), the filter kernel is stored in a 1D texture [S5, unofficial]. The blending factors are estimated by multiplying texture coordinates with the original texture resolution; the fractional parts of these new coordinates determine the weights [S5, unofficial].
    *   The resampled 2D slice is stored in an intermediate rendering target (e.g., a Pbuffer or render-to-texture buffer) [S2, unofficial].

2.  **Inverse Transformation:**
    *   Perform a 2D Inverse Fast Fourier Transform (IFFT) on the resampled slice to convert it back to the spatial domain [S2, unofficial].
    *   The 2D IFFT is split into two passes: rows and columns [S2, unofficial].
    *   **Scrambling:** Swap samples at position $x$ and $y$, where $y$ is the bit-reversal of $x$. This is done using a pre-computed scramble lookup texture [S2, unofficial].
    *   **Butterfly Passes:** Perform $\log_2(N)$ butterfly passes [S2, unofficial]. In each pass:
        *   Fetch addresses of two contributing samples ($a, b$) and the principal $N$-th root of unity ($w$) from a lookup texture [S2, unofficial].
        *   Perform complex multiplication and two additions: $a' = a + w \cdot b$, $b' = a - w \cdot b$ [S2, unofficial].
        *   Use ping-pong buffer swapping between source and target textures [S2, unofficial].
    *   Scale the final output by $N^{-1}$ (where $N$ is the transform size) [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def frequency_domain_volume_rendering(volume_3d, viewing_direction, output_resolution):
    # Pre-processing (Off-line, CPU)
    # 1. Shift origin from corner [0,0,0] to center (wrap-around)
    volume_centered = shift_origin_to_center(volume_3d)
    
    # 2. Optional Vignetting Correction
    # volume_centered = volume_centered * reciprocal_filter_response
    
    # 3. 3D FFT
    freq_volume_3d = fft3d(volume_centered)
    
    # 4. Rearrange low frequencies to center
    freq_volume_centered = center_low_frequencies(freq_volume_3d)
    
    # Upload to GPU as 2-channel 32-bit float 3D texture
    gpu_freq_texture = freq_volume_centered
    
    # Rendering Stage (On-GPU)
    
    # 1. Slicing
    # Define proxy quad covering the 3D texture
    proxy_quad = create_screen_quad(output_resolution)
    
    # Rotate texture coordinates based on viewing direction
    # The slice is perpendicular to viewing_direction and passes through origin
    rotated_coords = rotate_coords(proxy_quad, viewing_direction)
    
    # Resample using interpolation scheme (e.g., Tri-linear)
    # Fetch from gpu_freq_texture using rotated_coords
    # Interpolation logic for Tri-linear:
    #   x_frac = fractional_part(rotated_coords.x * volume_width)
    #   y_frac = fractional_part(rotated_coords.y * volume_height)
    #   z_frac = fractional_part(rotated_coords.z * volume_depth)
    #   value = interpolate_trilinear(gpu_freq_texture, x_frac, y_frac, z_frac)
    resampled_slice_2d = resample_3d_texture(gpu_freq_texture, rotated_coords, interpolation='tri-linear')
    
    # Store in intermediate buffer (Pbuffer/Render Target)
    intermediate_buffer = render_to_texture(resampled_slice_2d)
    
    # 2. Inverse 2D FFT
    # Pass 1: Rows
    scramble_lookup = precomputed_bit_reversal_texture()
    fft_kernel = lookup_fft_weights()
    
    # Scramble phase
    scrambled_rows = swap_bit_reversed(intermediate_buffer, scramble_lookup)
    
    # Butterfly passes for rows
    for i in range(log2(output_resolution.x)):
        w = complex_root_of_unity(i, output_resolution.x)
        scrambled_rows = butterfly_pass(scrambled_rows, w, fft_kernel)
        
    # Pass 2: Columns
    # Scramble phase
    scrambled_cols = swap_bit_reversed(scrambled_rows, scramble_lookup)
    
    # Butterfly passes for columns
    for i in range(log2(output_resolution.y)):
        w = complex_root_of_unity(i, output_resolution.y)
        scrambled_cols = butterfly_pass(scrambled_cols, w, fft_kernel)
        
    # Scale by N^-1
    final_image = scrambled_cols / (output_resolution.x * output_resolution.y)
    
    return final_image

# Helper definitions (standard operations)
def shift_origin_to_center(vol): return wrap_around_origin(vol)
def fft3d(vol): return discrete_fourier_transform(vol)
def center_low_frequencies(freq): return shift_spectrum_origin(freq)
def create_screen_quad(res): return generate_quad_mesh(res)
def rotate_coords(quad, dir): return apply_rotation_to_texture_coords(quad, dir)
def resample_3d_texture(tex, coords, interp): return texture_resample(tex, coords, interp)
def render_to_texture(data): return bind_render_target(data)
def precomputed_bit_reversal_texture(): return lookup_bit_reversal_table()
def lookup_fft_weights(): return lookup_twiddle_factors()
def swap_bit_reversed(buf, lookup): return apply_bit_reversal_permutation(buf, lookup)
def complex_root_of_unity(k, N): return exp(-2j * pi * k / N)
def butterfly_pass(buf, w, kernel): return apply_butterfly_operations(buf, w, kernel)
```

**Parameters:**
*   **Interpolation Scheme:** Nearest Neighbor, Tri-linear, Tri-cubic (Cubic B-spline), or Windowed Sinc (Blackman window, width 4) [S3, unofficial].
*   **Kernel Resolution:** 64 samples per filter tile for higher-order schemes [S3, unofficial].
*   **Samples per Tile:** 1, 4, or 16 samples per filter tile influence image quality for cubic B-spline [S3, unofficial].
*   **Projection Slice Resolution:** Typically 256x256 or 512x512 [S3, unofficial]. Must meet Nyquist criterion to avoid aliasing [S2, unofficial]. For a $256^3$ dataset, a slice of at least 512x512 is recommended to avoid overlapping artifacts [S3, unofficial].

**Edge Cases and Pitfalls:**
*   **Boundary Artifacts (Ghosting):** Caused by absence of zero-padding in the spatial domain [S3, unofficial]. Mitigation: Zero-pad the volume by a factor of $k_2$ (typically $4/3$) [G].
*   **Vignetting Artifact:** Central values of the final image are overemphasized due to the frequency response of the interpolation filter [S3, unofficial]. Mitigation: Spatial premultiplication of the original volume with the reciprocal of the interpolation filter frequency response during pre-processing [S3, unofficial].
*   **Aliasing/Overlapping:** Low projection slice resolution relative to dataset resolution causes image distortion by overlapping copies [S5, unofficial]. Ensure slice resolution $\ge$ dataset resolution (or higher) [S3, unofficial].
*   **Hardware Limitations:** NVIDIA GPUs do not natively support floating-point 3D textures, requiring storage in four-channel fixed-point textures with additional conversion overhead [S2, unofficial].

## Subtopics

### [Frequency Domain Shear-Warp Volume Rendering](955-frequency-domain-shear-warp-volume-rendering.md)
Frequency Domain Shear-Warp Volume Rendering is a domain-transform rendering technique that performs the shear transformation of the shear-warp factorization in the frequency domain using the shifting theorem. It allows for arbitrary, view-independent sampling distances along viewing rays via zero-padding interpolation, solving the view-dependent sampling artifacts inherent in standard shear-warp methods. Unlike standard shear-warp, which uses spatial domain shearing and fixed sampling distances, this method achieves high-quality reconstruction by exploiting the packing theorem in the frequency domain, avoiding the large spatial zero-padding required by spatial shear methods. See [Frequency Domain Shear-Warp Volume Rendering](955-frequency-domain-shear-warp-volume-rendering.md).

### Hardware FVR Engine Architecture
A hardware realization of the FVR algorithm consisting of a memory block, a resampling block, and an Inverse FHT/FFT block [S6, unofficial]. Designed for a dataset size of $256^3$ (16 bits wide, 32 Mb) and a frame rate of 25 frames/sec, the timing constraints require one interpolation step for a 512x512 plane to be completed within approximately 150 ns [S6, unofficial]. This allows for a single interpolation unit and memory addressing logic without parallelization [S6, unofficial]. A 5x5x5 filter (like tri-cubic spline or POCS) is preferred over tri-linear, requiring 64 surrounding voxels per sample point, which can be handled via a lookup table (EPROM) for precomputed filter values [S6, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
*   **Pre-processing:** $O(N^3 \log N)$ for the 3D FFT, where $N$ is the volume dimension [G].
*   **Rendering:** $O(M^2 \log M)$ for the 2D IFFT, where $M$ is the output resolution [S2, unofficial]. The performance does not explicitly depend on the dataset resolution $N$, but rather on the number of resampling points $M$ [S3, unofficial].
*   **Memory:** Requires storage for the 3D frequency volume ($2 \times N^3 \times 4$ bytes for 32-bit float) and intermediate buffers [S2, unofficial].

**Measured Performance:**
*   **Hardware:** ATI Radeon 9800 XT [S3, unofficial].
*   **Dataset:** $256^3$ (X-mas Tree) [S3, unofficial].
*   **Results (FPS):**
    *   256x256 Slice: NN=400, TL=1050, TC=180, IFFT=153 [S3, unofficial].
    *   512x512 Slice: NN=500, TL=350, TC=45, IFFT=35 [S3, unofficial].
*   **Speed-up:** Approximately 17x faster than CPU-based FVR (17 fps on AMD Athlon XP 2200+) [S3, unofficial].

**Strengths and Limitations:**
*   **Strengths:** High interactive framerates; decoupling of rendering performance from volume resolution; efficient use of GPU shaders for resampling and FFT [S2, S3, unofficial].
*   **Limitations:** Fixed parameters (opacity, lighting) cannot be changed interactively after pre-processing [S1]; sensitive to interpolation quality; ghosting artifacts if zero-padding is not used [S3, unofficial]; hardware dependency on floating-point 3D texture support [S2, unofficial].

**When to Use:**
Not given in the sources.

**When Not to Use:**
Not given in the sources.

## Background
Frequency Domain Volume Rendering was introduced by Ivan Viola, Armin Kanitsar, and Eduard Gröller in 2004 [S5, unofficial]. The method was presented at SCCG 2004 and won the second-best paper award [S5, unofficial]. It builds on earlier work in Fourier volume rendering and hardware-accelerated volume rendering [S2, S3, unofficial]. The approach leverages the Projection-Slice Theorem and the efficiency of FFT algorithms to accelerate volume rendering on graphics hardware [S2, unofficial].

## Sources
[S1] Acoustic Volume Rendering for Neural Impulse Response Fields, https://doi.org/10.52202/079017-1417, fetched 2026-10-26
[S2] GPU-based Frequency Domain Volume Rendering - TU Wien, https://www.cg.tuwien.ac.at/research/publications/2004/Viola-2004-GPU/Viola-2004-GPU-Paper.pdf, fetched 2026-10-27 (unofficial)
[S3] Hardware-Accelerated Frequency Domain Volume Rendering, https://www.cg.tuwien.ac.at/research/publications/2004/viola-2004-har2/viola-2004-har2-Paper.pdf, fetched 2026-10-27 (unofficial)
[S4] Llama version of Ct Volume Rendering, https://www.flyriver.com/l/ct-volume-rendering, fetched 2026-10-29 (unofficial)
[S5] GPU-based Frequency Domain Volume Rendering | TU Wien – Research Unit of Computer Graphics, https://www.cg.tuwien.ac.at/research/vis/adapt/2004_hwfvr/index.html, fetched 2026-10-29 (unofficial)
[S6] Fourier volume rendering, https://shiftleft.com/mirrors/www.hpl.hp.com/techreports/95/HPL-95-73.pdf, fetched 2026-10-31 (unofficial)
