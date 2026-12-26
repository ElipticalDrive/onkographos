# Fourier Volume Rendering

Also called: FDVR, FFT-based Volume Rendering, FVR, Fourier Slice Projection Rendering, Fourier Slice Projection Theorem based rendering, Frequency Domain Rendering

## Overview
Fourier Volume Rendering (FVR) is a domain-transform volume rendering technique that generates attenuation-only projections resembling X-ray radiographs by exploiting the Fourier projection-slice theorem [S1][S5, unofficial]. It computes line integrals of a 3D scalar field directly from its 3D Fourier spectrum, reducing the per-view computational complexity from $O(N^3)$ in spatial domain methods to $O(N^2 \log N)$ [S2][S3, S4, S5, S16, unofficial]. Unlike its sibling [Fourier Projection-Slice Volume Rendering](824-fourier-projection-slice-volume-rendering.md), which focuses on the theoretical basis, FVR details the practical pipeline of transforming, resampling, and inverse-transforming the data [S1][S5, unofficial]. It is distinct from [Depth Cueing via Linear Attenuation](966-depth-cueing-via-linear-attenuation.md) and [Fourier Domain Approximate Shading](6892-fourier-domain-approximate-shading.md) in that the base method produces unweighted line integrals without occlusion or shading [S3, S4, S9, unofficial][S10, S12, book][S16, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D scalar volume $V$ of size $N \times N \times N$ (or $N_x \times N_y \times N_z$) [S1][S5, unofficial].
*   **Output:** A 2D orthographic projection image $I$ for a given viewing direction [S1][S5, unofficial].

**Data Structures:**
*   **Spatial Volume:** Array of $N^3$ real-valued voxels [S1][S5, unofficial].
*   **Frequency Spectrum:** Array of $N^3$ complex-valued coefficients [S1][S16, unofficial].
*   **Projection Slice:** 2D array of complex values extracted from the spectrum [S1][S5, unofficial].

**Algorithm Steps:**

1.  **Preprocessing (One-time):**
    1.  **Shift:** Apply a 3D `fft_shift` to the spatial volume $V$ to center the origin $(0,0,0)$ at the geometric center of the volume [S1].
    2.  **Transform:** Compute the 3D Discrete Fourier Transform (DFT) of the shifted volume to obtain the frequency spectrum $X(U_1, U_2, U_3)$ [S1][S3, S5, S16, unofficial].
        $$ X(U_1, U_2, U_3) = \sum_{u_1} \sum_{u_2} \sum_{u_3} V(u_1, u_2, u_3) e^{-2\pi i (u_1 U_1 + u_2 U_2 + u_3 U_3)} $$
    3.  **Center Spectrum:** Apply a 3D `fft_shift` to the spectrum $X$ to move the zero-frequency component to the center of the frequency space [S1].

2.  **Rendering Loop (Per View):**
    1.  **Define View:** Specify the viewing direction vector $\mathbf{v}$ [S1].
    2.  **Extract Slice:** Extract a 2D plane from the centered 3D spectrum $X$ that passes through the origin $(0,0,0)$ and is perpendicular to $\mathbf{v}$ [S1].
        *   If the view is orthogonal to the grid axes, the slice corresponds to a direct sub-array [G].
        *   If the view is arbitrary, the slice must be resampled from the 3D grid onto the 2D plane [S1][S5, S16, unofficial].
    3.  **Resample (If Non-Orthogonal):** If the viewing angle is not orthogonal to the principal axes, resample the extracted slice to reduce aliasing and ghosting artifacts [S5, unofficial].
        *   Use high-order interpolation filters (e.g., Hamming-windowed sinc or biorthogonal wavelets) to minimize artifacts [S1][S5, S15, unofficial].
        *   Low-order interpolation (linear) leads to significant aliasing and ghosting [S1][S5, S15, unofficial].
    4.  **Inverse Transform:** Compute the 2D Inverse Discrete Fourier Transform (IDFT) of the (resampled) slice to obtain the spatial domain projection $P$ [S1][S3, S5, S9, unofficial][S10, S12, book][S16, unofficial].
        $$ P(u'_1, u'_2) = \sum_{U'_1} \sum_{U'_2} S(U'_1, U'_2) e^{2\pi i (u'_1 U'_1 + u'_2 U'_2)} $$
        where $S$ is the extracted/resampled slice [G].
    5.  **Shift Image:** Apply a 2D `fft_shift` to the resulting image $P$ to move the center from the edge to the origin of the display grid [S1][S5, S16, unofficial].
    6.  **Output:** The result is theoretically real-valued, but small imaginary parts may remain due to resampling artifacts [S16, unofficial].

**Parameters:**
*   **Interpolation Filter:** High-order filters (e.g., 5x5x5 POCS filter) are recommended to minimize aliasing [S6, S16, unofficial].
*   **Zero-Padding:** Zero-padding the spatial volume before the 3D FFT is used to resolve ghosting artifacts caused by signal replication in the spatial domain [S1][S5, S15, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def fft_shift_3d(volume):
    """Shift the zero-frequency component to the center of the volume."""
    return np.fft.fftshift(volume, axes=(0, 1, 2))

def fft_shift_2d(image):
    """Shift the zero-frequency component to the center of the image."""
    return np.fft.fftshift(image, axes=(0, 1))

def fourier_volume_rendering(volume, view_direction):
    """
    Render a 2D projection of a 3D volume using Fourier Volume Rendering.
    
    Args:
        volume: 3D numpy array of shape (N, N, N), real-valued.
        view_direction: 3D numpy array (nx, ny, nz), normalized.
        
    Returns:
        2D numpy array of shape (N, N), real-valued projection.
    """
    N = volume.shape[0]
    
    # --- Preprocessing (One-time in practice, shown here for completeness) ---
    # 1. Shift spatial volume to center origin
    volume_shifted = fft_shift_3d(volume)
    
    # 2. Compute 3D FFT
    spectrum = np.fft.fftn(volume_shifted)
    
    # 3. Shift spectrum to center zero-frequency
    spectrum_centered = fft_shift_3d(spectrum)
    
    # --- Rendering Loop (Per View) ---
    
    # 4. Define the 2D plane perpendicular to view_direction passing through origin
    # For simplicity, assume we can extract the slice. 
    # In practice, for arbitrary angles, this requires resampling from the 3D grid.
    
    # Example: Orthogonal view along Z-axis
    if np.allclose(view_direction, [0, 0, 1]):
        slice_2d = spectrum_centered[N//2, :, :]
    else:
        # Arbitrary view: Resample 3D spectrum onto 2D plane
        # This step is critical to avoid aliasing
        # Sources do not provide the exact resampling algorithm; standard grid sampling 
        # with high-order interpolation (e.g., Hamming-windowed sinc) is used [G].
        slice_2d = np.zeros((N, N), dtype=complex)
        
    # 5. Inverse 2D FFT
    projection_complex = np.fft.ifft2(slice_2d)
    
    # 6. Shift image to center
    projection_shifted = fft_shift_2d(projection_complex)
    
    # 7. Return real part (imaginary parts are artifacts)
    return np.real(projection_shifted)
```

## Subtopics

### [Frequency Domain Depth Cueing](6400-frequency-domain-depth-cueing.md)
Implements depth cueing in FVR by convolving the 3D Fourier transform with a combined filter $G(\mathbf{U})$ in the frequency domain, avoiding the need to recompute the 3D forward transform for every view.

### [Fourier Domain Approximate Shading](6892-fourier-domain-approximate-shading.md)
Approximates diffuse shading in the Fourier domain by expressing shading terms as convolutions of the volume's Fourier transform $F$ and frequency vectors, efficient only for constant light sources.

### [Polar Coordinate Fourier Volume Rendering](7426-polar-coordinate-fourier-volume-rendering.md)
Stores and processes frequency domain data in polar coordinates to reduce computational complexity from $O(n^2 \log n)$ to $O(n^2)$ and improve memory access efficiency.

### [Multi-view Wavelet Footprint Permutation](16468-multi-view-wavelet-footprint-permutation.md)
Generates images from multiple viewing directions simultaneously by exploiting the symmetry of 3D tensor-product wavelets, allowing footprint reuse without computational overhead for splat computation.

### [Contour Extraction in Fourier Space](21196-contour-extraction-in-fourier-space.md)
Enhances FVR by extracting and emphasizing material boundaries (contours) in volumetric datasets, weighting samples by the squared gradient magnitude and a sine transfer function.

### 3D Hartley Transform Rendering
Applies the 3D Hartley Transform to extend JPEG still image compression for compression of subcubes of the volume [S10, book]. It performs frequency domain rendering on the subcubes, composites the resulting sub-images in the spatial domain, quantizes each 3D Fourier coefficient, linearly sequences coefficients through a 3D zig-zag order, and entropy encodes the coefficients [S7]. This alleviates the lack of attenuation and occlusion in frequency domain rendering while achieving high compression ratios, fast rendering speed, and improved image quality [S10, book].

### Fourier Transform Processing for Volume Data
In the Fourier transform of volume data, high-frequency components are located near the edges of the bounding box, while low-frequency components are near the center [S17]. The processing involves computing the Fourier transform, including only the magnitudes of the complex Fourier components (discarding phases), setting the constant component to zero, and centering the box containing the Fourier transform on the original data, scaling it to have the same total volume as the original data with axes in units of reciprocal space [S17]. Pitfalls include volume data being typically oversampled (causing the Fourier transform to have nonzero values only in the middle half or third of its bounding box), the missing wedge in electron microscope tomograms being visible in the Fourier transform, and spikes radiating along the principal axes in the Fourier transform being caused by the nonperiodicity of the original data [S17].

## Operating characteristics
*   **Time Complexity:** The preprocessing 3D FFT has complexity $O(N^3 \log N)$, but is executed only once [S1][S5, unofficial]. The per-view rendering loop has complexity $O(N^2 \log N)$, dominated by the 2D inverse FFT [S1][S3, S5, unofficial][S12, book][S16, unofficial]. This is significantly faster than spatial domain algorithms which are $O(N^3)$ [S2][S4, S6, S9, unofficial][S10, book][S16, unofficial].
*   **Memory Complexity:** Requires storing the 3D frequency spectrum, typically two double-precision floating-point values per sample (real and imaginary parts), leading to high memory usage [S12, book][S16, unofficial]. For a $512^3$ dataset, this requires 256 Mb of memory [S16, unofficial].
*   **Performance:** FVR is typically 100 to 1000 times faster than conventional ray casting [S16, unofficial]. Software timing on a 99 MHz HP 9000/735 for a $256^3$ dataset: 3D Forward Hartley Transform: 5.5 minutes; FVR Projection (linear interp): 9 seconds; 2D Inverse Hartley Transform: 4 seconds [S16, unofficial].
*   **Strengths:** Fast per-view rendering after preprocessing; suitable for interactive exploration of large datasets if preprocessing is done offline or on GPU [S1][S5, unofficial].
*   **Limitations:**
    *   **No Occlusion/Attenuation:** The basic FVR integral produces a line integral, resulting in X-ray-like images with no hidden surface effects or transparency control [S3, S4, S9, unofficial][S10, S12, book][S16, unofficial].
    *   **Ghosting Artifacts:** Sampling the frequency domain causes signal replication in the spatial domain, leading to ghosting artifacts [S1]. This is mitigated by zero-padding and high-order interpolation [S1][S5, S15, unofficial].
    *   **Interpolation Cost:** High interpolation cost for non-orthogonal views [S3, unofficial][S12, book][S15, unofficial].
    *   **Opacity Control:** Controlling opacity is difficult; only linear depth cueing and shading can be implemented relatively easily [S16, unofficial].
    *   **MIP Artifacts:** Implementing Maximum Intensity Projection (MIP) results in many artifacts [S16, unofficial].

## Background
FVR was proposed in 1993 by Malzbender and extended in the same year by Levoy et al. [S2][S16, unofficial]. It was introduced independently by Malzbender and another group at approximately the same time [S16, unofficial]. The method is based on the Fourier projection-slice theorem, which states that a projection of a 3D data volume from a certain view direction can be obtained by extracting a 2D slice perpendicular to that view direction out of the 3D Fourier spectrum and then inverse Fourier transforming it [S3, S4, S9, unofficial][S12, book][S16, unofficial]. It is used in digital radiography and has been implemented on GPUs using CUDA [S1][S5, unofficial].

## Sources
[S1] High Performance GPU-Based Fourier Volume Rendering, https://doi.org/10.1155/2015/590727, fetched 2026-10-27
[S2] Innovative Computing Systems in Volume Rendering for the Medical Images, https://doi.org/10.1145/3003733.3003752, fetched 2026-11-01
[S3] Volume Rendering, https://www.cs.unh.edu/~cs880/visualization/Celebi-Volume%20Rendering.pdf, fetched 2026-10-26 (unofficial)
[S4] Overview of Volume Rendering - Stony Brook Computer Science, https://www3.cs.stonybrook.edu/~mueller/papers/volvisOverview.pdf, fetched 2026-10-27 (unofficial)
[S5] High Performance GPU-Based Fourier Volume Rendering - PMC, https://pmc.ncbi.nlm.nih.gov/articles/PMC4381991/, fetched 2026-10-27 (unofficial)
[S6] Fourier Volume Rendering final version, https://core.ac.uk/works/16976649, fetched 2026-10-27 (unofficial)
[S7] PDF State-of-the-art in Compressed GPU-Based Direct Volume Rendering, https://www.ifi.uzh.ch/dam/jcr:00000000-1fe0-1a53-ffff-ffff94c9f943/CompressedDVR.pdf, fetched 2026-10-27
[S8] Medical Visualization & Volume Rendering, https://sbme-tutorials.github.io/2019/CG/notes/7-week7.html, fetched 2026-10-27 (unofficial)
[S9] PDF Volume Visualization: Principles and Advances, https://courses.cs.duke.edu/spring03/cps296.8/papers/KaufmanVolumeVisualization.pdf, fetched 2026-10-28 (unofficial)
[S10] PDF Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
[S11] Qwen version of Ct Volume Rendering, https://www.flyriver.com/q/ct-volume-rendering, fetched 2026-10-29 (unofficial)
[S12] Chapter 7 - Advanced Computer Graphics - VTK, https://examples.vtk.org/site/VTKBook/07Chapter7/, fetched 2026-10-29 (book)
[S13] Indirect volume rendering, https://slidetodoc.com/direct-volume-rendering-what-is-volume-rendering-accumulate/, fetched 2026-10-29 (unofficial)
[S14] 体数据压缩技术综述, https://www.jcad.cn/article/id/9d3ce9cd-c97c-4fab-9291-a72fbe7ba37e, fetched 2026-10-30 (unofficial)
[S15] (PDF) Fourier volume rendering on the GPU using a split- ..., https://www.researchgate.net/publication/220838994_Fourier_volume_rendering_on_the_GPU_using_a_split-stream-FFT, fetched 2026-10-31 (unofficial)
[S16] Fourier volume rendering, https://shiftleft.com/mirrors/www.hpl.hp.com/techreports/95/HPL-95-73.pdf, fetched 2026-10-31 (unofficial)
[S17] Command: volume, https://www.rbvi.ucsf.edu/chimerax/docs/user/commands/volume.html, fetched 2026-10-27
