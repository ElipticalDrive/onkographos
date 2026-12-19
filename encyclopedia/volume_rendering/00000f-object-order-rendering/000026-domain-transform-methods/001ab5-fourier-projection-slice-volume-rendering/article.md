# Fourier Projection-Slice Volume Rendering

Also called: Projection-slice rendering, Fourier projection rendering, Fourier Domain Volume Rendering

## Overview
Fourier Projection-Slice Volume Rendering is an indirect volume rendering technique that generates attenuation-only projections (X-ray-like images) of a 3D scalar volume by exploiting the Fourier projection-slice theorem [S4, S5, S6, unofficial]. It solves the problem of high computational complexity in spatial domain ray-casting by transforming the volume into the frequency domain once, then extracting 2D slices from the 3D spectrum to compute projections in $O(N^2 \log N)$ time per view [S4, S5, S6, unofficial]. Unlike its sibling [Frequency Domain Volume Rendering](952-frequency-domain-volume-rendering.md), which details the practical pipeline, this method focuses on the theoretical basis and the specific application of the projection-slice theorem for fast projection [S4, S5, unofficial]. It sets itself apart from [GPU-based 2D FFT](841-gpu-based-2d-fft.md) by operating directly on the 3D frequency representation rather than relying solely on hardware-accelerated 2D transforms for spatial compositing [S4, S11, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D scalar volume $f(x, y, z)$ sampled on a regular grid of size $N \times N \times N$ [S4, S6, unofficial].
*   **Output:** A 2D projection image $I(u, v)$ representing the line integral of the volume density along rays perpendicular to the image plane [S4, S6, unofficial].

**Data Structures:**
1.  **Input Volume:** Scalar array, typically 8-bit per voxel [S4, S6, unofficial].
2.  **3D Spectrum:** Array of $N^3$ complex coefficients (or real coefficients if using Hartley Transform). Requires 32-bit floating point precision for accuracy, increasing memory by a factor of 4 compared to the input volume [S6, unofficial].
3.  **2D Slice:** Array of $N^2$ complex coefficients extracted from the 3D spectrum [S4, S6, unofficial].

**Method Steps:**

1.  **Preprocessing (Global Transformation):**
    Compute the 3D Discrete Fourier Transform (DFT) of the input volume $f(x, y, z)$ to obtain the 3D frequency spectrum $F(\omega_1, \omega_2, \omega_3)$ [S4, S6, unofficial].
    $$F(\omega_1, \omega_2, \omega_3) = \int_{-\infty}^{\infty} \int_{-\infty}^{\infty} \int_{-\infty}^{\infty} f(x, y, z) e^{-i2\pi(x\omega_1 + y\omega_2 + z\omega_3)} dx dy dz$$
    For real-valued volumes, a Discrete Hartley Transform (DHT) may be substituted to reduce memory and computation [S4, S6, unofficial].
    *   *Vignetting Correction:* To counteract attenuation at the periphery caused by interpolation filters, premultiply the volume data $f(x)$ by the reciprocal of the filter response $p_m(x) = 1/h(x)$ before the forward transform [S5, S12, S13, unofficial].
    *   *Boundary Handling:* Surround the volume with a margin of zeros (typically 16%, factor $k_z = 4/3$) to prevent ghosting artifacts from periodic boundary conditions [S4, S6, unofficial].

2.  **Slice Extraction (Domain Evaluation):**
    For a given viewing direction $V$ (normalized vector pointing away from the eye), extract a 2D slice from the 3D spectrum $F$ [S4, S6, unofficial].
    *   The slice plane must pass through the origin of the frequency domain and be perpendicular to $V$ [S4, S6, unofficial].
    *   Since the slicing plane rarely aligns with the discrete integer lattice of the spectrum, interpolation is required [S4, S6, unofficial].
    *   Interpolate the spectrum $F(s)$ along the extraction plane using a filter $H(s)$ (e.g., tricubic spline) [S5, S12, unofficial].
    *   Resample the interpolated values onto a 2D grid to form the 2D spectrum $I(u, v)$ [S5, S12, unofficial].

3.  **Inverse Transformation:**
    Compute the 2D Inverse Fourier Transform (IFFT) of the extracted 2D slice $I(u, v)$ to obtain the final projection image [S4, S6, unofficial].
    $$I_{image}(u, v) = F_2^{-1} \{ I(u, v) \}$$
    The resulting image pixels represent the density integrals along the corresponding viewing rays [S3, S6, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def fourier_projection_slice_rendering(volume, view_direction_V, filter_width_W):
    """
    volume: 3D array of shape (N, N, N), scalar values.
    view_direction_V: 3D array, normalized vector pointing away from eye.
    filter_width_W: integer, nonzero width of interpolation filter (e.g., 4).
    Returns: 2D array of shape (N, N), the projection image.
    """
    N = len(volume)
    
    # Step 1: Preprocessing
    # Apply vignetting correction if filter response h(x) is known
    # volume_corrected = volume * (1.0 / filter_response(volume)) 
    # [G] Assuming ideal filter or pre-corrected volume for simplicity
    
    # Zero-padding to prevent ghosting (margin k_z = 4/3 implies 16% margin)
    margin = int(N * (4/3 - 1) / 2)
    padded_volume = pad_array(volume, margin)
    
    # Compute 3D FFT
    spectrum_3d = compute_3d_fft(padded_volume)
    
    # Step 2: Slice Extraction
    # Define the 2D plane in frequency space perpendicular to V passing through origin
    # [G] Construct basis vectors u, v orthogonal to V
    # [G] Create grid of points (u, v) in the plane
    # Interpolate spectrum_3d at these points using filter H(s)
    # [G] This is the bottleneck: O(W^3 * N^2)
    slice_2d = interpolate_slice(spectrum_3d, view_direction_V, N, filter_width_W)
    
    # Step 3: Inverse Transformation
    # Compute 2D IFFT
    projection_image = compute_2d_ifft(slice_2d)
    
    # Return real part (imaginary part should be near zero for real input)
    return extract_real(projection_image)

def pad_array(data, margin):
    """Surrounds data with zeros on all sides."""
    padded = [[[0 for _ in range(len(data[0][0]) + 2*margin)] for _ in range(len(data[0]))] for _ in range(len(data))]
    for i in range(len(data)):
        for j in range(len(data[0])):
            for k in range(len(data[0][0])):
                padded[i+margin][j+margin][k+margin] = data[i][j][k]
    return padded

def compute_3d_fft(data):
    """Computes the 3D Discrete Fourier Transform."""
    # [G] Standard FFT algorithm; result is complex
    return data

def interpolate_slice(spectrum_3d, V, N, W):
    """
    Extracts a 2D slice from 3D spectrum perpendicular to V.
    """
    # [G] Construct 2D coordinate system in frequency domain
    # Origin is at center of spectrum_3d
    # Generate N x N grid of coordinates (u, v) in the plane
    # Map (u, v) to 3D frequency indices
    # Interpolate using tricubic spline or similar filter of width W
    # Return 2D array of complex values
    return spectrum_3d

def compute_2d_ifft(slice_2d):
    """Computes the 2D Inverse Discrete Fourier Transform."""
    return slice_2d

def extract_real(complex_array):
    """Returns the real part of each element in the array."""
    return [[element.real for element in row] for row in complex_array]
```

**Parameters:**
*   $N$: Side length of the cubical volume (number of voxels). Typically an integer power of two for FFT efficiency [S4, S6, unofficial].
*   $V$: Normalized viewing direction vector. Points away from the eye [S4, S6, unofficial].
*   $W$: Nonzero width of the interpolating filter. Typical value: $W=4$ [S4, S6, unofficial].
*   $k_z$: Zero-padding margin factor. Typical value: $k_z = 4/3$ (16% margin) [S4, S6, unofficial].

**Edge Cases and Pitfalls:**
*   **Ghosting:** Caused by incomplete suppression of periodic replicas due to finite support interpolation filters. Mitigated by zero-padding or wider filters [S4, S6, unofficial].
*   **Vignetting:** Attenuation of the periphery of the projected image. Mitigated by premultiplying the volume by the reciprocal of the filter response before the forward FFT [S5, S12, S13, unofficial].
*   **Aliasing:** Occurs if the projection slice resolution is too low. Must meet the Nyquist criterion [S11, S14, unofficial].
*   **Lack of Occlusion:** The method computes line integrals where voxels on a viewing ray contribute equally regardless of distance [S16, unofficial]. It does not support hidden surface removal or depth-dependent opacity [S4, S5, S6, unofficial].

## Subtopics

### [Implementation Details for Fourier Volume Rendering](846-implementation-details-for-fourier-volume-rendering.md)
This article details the algorithmic steps, data structures, and parameters required to implement the Fourier Projection-Slice Volume Rendering method described in [Parent](824-fourier-projection-slice-volume-rendering.md). It addresses spectral leakage at volume boundaries and numerical divergence in triangle Fourier transforms. It sets itself apart from standard ray-casting by relying on precomputed 3D spectral volumes and slice extraction via interpolation, rather than per-pixel ray marching.

### [Depth Cueing via Linear Attenuation](966-depth-cueing-via-linear-attenuation.md)
Depth Cueing via Linear Attenuation is a shading model that approximates exponential attenuation with locally varying coefficients by linear attenuation with a constant coefficient, allowing the integrand to be expressed as a Fourier projection. It solves the problem of efficient per-voxel shading by replacing the physically accurate but computationally expensive exponential term with a linear term that depends on the viewing direction, enabling the use of the Fourier Projection-Slice Theorem for $O(N^2 \log N)$ rendering. Unlike standard exponential attenuation which requires per-ray integration, this model allows the viewing direction to be factored out of the integral, making it suitable for frequency-domain volume rendering.

### [Fourier Projection-Slice Integration over Irregular Domains](1142-fourier-projection-slice-integration-over-irregular-domains.md)
This method computes line integrals of volumetric functions over arbitrary spatial domains by decomposing the domain into disjoint intervals and summing their Fourier projection-slice integrals. It extends the Fourier projection-slice theorem to handle non-uniform, spatially clipped paths rather than full-volume projections, enabling applications like spatially clipped volume rendering and zonal radiosity attenuation.

### [Fourier Volume Rendering](6050-fourier-volume-rendering.md)
Fourier Volume Rendering (FVR) is a domain-transform volume rendering technique that generates attenuation-only projections resembling X-ray radiographs by exploiting the Fourier projection-slice theorem. It computes line integrals of a 3D scalar field directly from its 3D Fourier spectrum, reducing the per-view computational complexity from $O(N^3)$ in spatial domain methods to $O(N^2 \log N)$. Unlike its sibling [Fourier Projection-Slice Volume Rendering](824-fourier-projection-slice-volume-rendering.md), which focuses on the theoretical basis, FVR details the practical pipeline of transforming, resampling, and inverse-transforming the data. It is distinct from [Depth Cueing via Linear Attenuation](966-depth-cueing-via-linear-attenuation.md) and [Fourier Domain Approximate Shading](6892-fourier-domain-approximate-shading.md) in that the base method produces unweighted line integrals without occlusion or shading.

### Frequency Domain Depth Cueing (Cosine Filter)
An alternative implementation of linear depth cueing where the segmentation/shading operator is expressed as multiplication by a function of position in the spatial domain, implemented as convolution in the frequency domain [S6, unofficial]. Uses the first half period of a suitably oriented cosine function [S6, unofficial]. Requires determining the placement of two delta functions (Fourier transform of a cosine) for each view, preconvolving them with the interpolation filter, and using the composite filter during slice extraction [S6, unofficial]. Requires only one spectrum as input, making it potentially more efficient than the multi-spectrum technique [S6, unofficial].

### Multi-Spectrum Material Segmentation
A strategy for interactive data segmentation where the data is segmented into multiple volumes (e.g., fat, muscle, bone) during preprocessing, yielding multiple spectra [S6, unofficial]. Weights and colors are altered at image generation time [S6, unofficial]. Involves preprocessing data by segmenting into basis function volumes, computing separate spectra for each material volume, and applying different weights to the slices extracted from each spectrum to alter material appearance [S6, unofficial].

### Linear Depth Cueing via Fourier Projection
A shading model where the weighting assigned to each point in the volume falls off linearly with increasing distance from the viewer, implemented as a depth-cued X-ray [S6, unofficial]. Requires one spectrum as input (equation 3.1.4) [S6, unofficial]. Memory requirement: 48 MB [S6, unofficial].

### Combined Depth and Directional Shading
A shading model including both depth cueing and directional shading, enhancing the perception of shape and spatial relationships despite the lack of occlusion [S4, unofficial]. Uses equation 3.3.2 for weighting [S6, unofficial]. Memory requirement: 256 MB [S6, unofficial].

### Directional Shading via Fourier Projection
A shading model where each point in the volume is weighted as if it sat on a diffusely reflecting surface illuminated by a hemisphere [S6, unofficial]. In the example, the hemisphere is on the right side shining leftwards [S6, unofficial]. Uses equation 3.2.4 for weighting [S6, unofficial].

### Frequency Domain Segmentation via Convolution
A strategy to avoid recomputing spectra when changing segmentation operators [S6, unofficial]. If the operator is a convolution, it is implemented as multiplication in the frequency domain (e.g., edge sharpening as multiplication by a high-frequency emphasis function) [S6, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
*   **Preprocessing:** $O(N^3 \log N)$ operations to compute the 3D spectrum [S4, S6, S11, S14, S16, S17, unofficial].
*   **Per-View Rendering:** $O(N^2 \log N)$ operations for the 2D inverse FFT, plus $O(W^3 N^2)$ for slice extraction, where $W$ is the nonzero width of the interpolating filter [S4, S6, S11, S14, S16, S17, unofficial]. The slice extraction step is often the bottleneck due to large constant factors [S4, S5, S12, unofficial].
*   **Memory:** Requires 16 bytes per voxel (pair of 32-bit floats) for the complex frequency domain representation, compared to 1 byte per voxel in the spatial domain [S5, S12, S13, S17, unofficial].

**Measured Performance:**
*   On a 36 MHz Silicon Graphics 40/320 VGX, rendering times ranged from 6 seconds (linear depth cueing) to over 1 minute (combined shading) for a $256^3$ volume [S6, S17, unofficial].
*   For $N=256$, volume rendering using digital compositing requires 16M operations, while rendering using the projection-slice theorem requires only 512K operations (theoretical speedup >10x) [S4, unofficial].

**Strengths and Limitations:**
*   **Strengths:** Fast generation of attenuation-only projections (X-rays) for interactive framerates [S3, S4, S5, S11, S14, unofficial]. Supports shading models that can be expressed as Fourier projections (depth cueing, directional shading) [S4, S5, unofficial].
*   **Limitations:** Lacks occlusion and hidden surface removal; voxels on a viewing ray contribute equally regardless of distance [S4, S5, S6, S13, unofficial]. Does not support emission, scattering, or complex lighting models directly [S4, S6, S16, unofficial]. High interpolation cost and memory usage [S5, S12, S13, unofficial]. Limited to parallel projection [S16, unofficial].

**When to Use:**
*   Suitable for medical visualization (CT scans, MR angiography) where speed is prioritized over occlusion and X-ray-like projections are desired [S3, S4, S6, S13, S16, unofficial].
*   Not suitable for applications requiring realistic occlusion, transparency, or complex lighting [S4, S6, S16, unofficial].

## Background
**Origin:**
The method was first applied by Dunne [DNR90], Malzbender [MK91], and Malzbender [Mal93] [S8]. The first method rendering directly from the frequency domain was developed by Chiueh et al. [CYH* 97] [S8]. Levoy and Malzbender independently applied the projection-slice theorem to Direct Volume Rendering (DVR) [S10]. Levoy, Totsuka, and Malzbender developed the core algorithm [S16, unofficial]. The Fast Fourier Transform (FFT) was originally introduced by Cooley [S16, unofficial]. The Fast Hartley Transform (FHT) was proposed by Bracewell and Hao as an alternative [S16, unofficial].

**History and Development:**
The technique is based on the Fourier projection-slice theorem, which states that the 2D Fourier transform of a projection of a 3D function is equal to a central slice of the 3D Fourier transform of that function [S4, S5, S6, S16, unofficial]. It was initially proposed for computed tomography (CT) reconstruction [S4, S6, unofficial]. Levoy extended it to volume rendering, showing that shading models like linear depth cueing and directional shading could be implemented in the frequency domain [S4, S5, unofficial]. Jansen et al. performed FDVR directly on graphics hardware [S10]. Viola et al. proposed single-resolution slice-based rendering [S8].

**Usage:**
Used for generating X-rays, MR angiography, and attenuation-only renderings where speed is prioritized over occlusion [S4, S6, S11, S13, S14, S16, unofficial]. Implemented on GPU using CUDA and OpenGL shaders to achieve interactive framerates [S11, S14, S16, unofficial].

## Sources
[S1] Direct Volume Rendering Direct Volume Rendering. What is volume rendering?. Accumulate information along 1 dimension line through volume. Volume rendering vs. isosurfaces. No intermediate geometry No, https://www.slideserve.com/lenci/direct-volume-rendering, fetched 2026-10-25 (unofficial)
[S2] Direct rendering of multiresolution decomposed volume data., https://doi.org/10.82465/4870, fetched 2026-10-26 (unofficial)
[S3] Interactive Volume-Rendering Techniques for Medical Data Visualization, https://doi.org/10.2312/diss.20018138, fetched 2026-10-26 (unofficial)
[S4] PDF Volume Rendering using the Fourier Projection-Slice Theorem, https://graphics.stanford.edu/papers/fourier/fourier.pdf, fetched 2026-10-27 (unofficial)
[S5] PDF Frequency Domain Volume Rendering - Stanford University, https://graphics.stanford.edu/papers/fvr/totsuka-fvr-sig93.pdf, fetched 2026-10-27 (unofficial)
[S6] PDF Volume Rendering using the Fourier Projection-Slice Theorem, https://www.graphicsinterface.org/wp-content/uploads/gi1992-8.pdf, fetched 2026-10-27 (unofficial)
[S7] Fourier Volume Rendering, https://core.ac.uk/works/16671645, fetched 2026-10-27 (unofficial)
[S8] PDF State-of-the-art in Compressed GPU-Based Direct Volume Rendering, https://www.ifi.uzh.ch/dam/jcr:00000000-1fe0-1a53-ffff-ffff94c9f943/CompressedDVR.pdf, fetched 2026-10-27
[S9] PDF A Survey of Compressed GPU-Based Direct Volume Rendering, https://www.ifi.uzh.ch/dam/jcr:00000000-7f10-48e5-ffff-ffff94c9f943/CompressedDVR.pdf, fetched 2026-10-27
[S10] Volume Visualization: A Technical Overview with a Focus on ..., https://pmc.ncbi.nlm.nih.gov/articles/PMC3138940/, fetched 2026-10-27
[S11] PDF GPU-based Frequency Domain Volume Rendering - TU Wien, https://www.cg.tuwien.ac.at/research/publications/2004/Viola-2004-GPU/Viola-2004-GPU-Paper.pdf, fetched 2026-10-27 (unofficial)
[S12] PDF FREQUENCY DOMAIN VOLUME RENDERING Takashi Totsuka Marc Levoy ..., http://i.stanford.edu/pub/cstr/reports/csl/tr/93/570/CSL-TR-93-570.pdf, fetched 2026-10-27 (unofficial)
[S13] Frequency Domain Volume Rendering - studylib.net, https://studylib.net/doc/18162906/frequency-domain-volume-rendering, fetched 2026-10-27 (unofficial)
[S14] PDF Hardware-Accelerated Frequency Domain Volume Rendering, https://www.cg.tuwien.ac.at/research/publications/2004/viola-2004-har2/viola-2004-har2-Paper.pdf, fetched 2026-10-27 (unofficial)
[S15] Frequency Domain Volume Rendering, https://graphics.stanford.edu/papers/fvr/fvr.pdf, fetched 2026-10-27 (unofficial)
[S16] Medical Volume Rendering Techniques, https://arxiv.org/pdf/1802.07710v1, fetched 2026-10-27 (unofficial)
[S17] Fourier Projection-Slice Theorem in Volume Rendering, https://www.scribd.com/document/796298963/Marc-Levoy-Volume-rendering-using-the-Fourier-projection-slice-theorem, fetched 2026-10-27 (unofficial)
