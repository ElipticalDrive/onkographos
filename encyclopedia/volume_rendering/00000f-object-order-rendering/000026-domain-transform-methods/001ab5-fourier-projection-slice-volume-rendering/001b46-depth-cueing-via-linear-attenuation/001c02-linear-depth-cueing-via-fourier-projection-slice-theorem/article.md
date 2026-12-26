# Linear Depth Cueing via Fourier Projection-Slice Theorem

Also called: Fourier Projection-Slice Depth Cueing, Linear Attenuation Shading, Linear Attenuation via Fourier Projection-Slice

## Overview
Linear depth cueing via the Fourier projection-slice theorem is a frequency-domain volume rendering technique that enhances depth perception in X-ray-like projections by weighting volume points based on their distance from the viewer, without introducing occlusion [S1, unofficial]. It solves the problem of efficient per-voxel shading by replacing per-voxel shading followed by projection with projection followed by per-pixel shading, allowing the viewing direction to be factored out of the integral [S2, unofficial]. Unlike its sibling [Depth Cueing via Linear Attenuation](966-depth-cueing-via-linear-attenuation.md), which defines the shading model, this method provides the specific Fourier-domain algorithm to evaluate the linear attenuation integral efficiently using four 3D spectra [S1, unofficial].

## How it works
**Inputs and Outputs**
- **Input:** A 3D volume dataset defined by density $\rho(x,y,z)$ and emission coefficient $C(x,y,z)$ [S1, unofficial].
- **Input:** A normalized viewing direction vector $\mathbf{V} = (V_x, V_y, V_z)$, pointing away from the eye [S1, unofficial].
- **Input:** A constant linear attenuation coefficient $\tau$ [S3, unofficial].
- **Input:** Constants $m$ and $\mathbf{b}$ defining the linear depth function $\mathbf{D} = m\mathbf{P} + \mathbf{b}$ [S1, unofficial].
- **Output:** A 2D intensity image $I$ [S1, unofficial].

**Data Structures**
The method requires four 3D frequency domain representations (spectra) [S1, unofficial].
1. **Spectrum 1:** 3D FFT of $\rho(x,y,z) C(x,y,z) \cdot [\tau/2 + \tau/2 D_x(x,y,z)]$ [S1, unofficial].
2. **Spectrum 2:** 3D FFT of $\rho(x,y,z) C(x,y,z) \cdot [\tau/2 + \tau/2 D_y(x,y,z)]$ [S1, unofficial].
3. **Spectrum 3:** 3D FFT of $\rho(x,y,z) C(x,y,z) \cdot [\tau/2 + \tau/2 D_z(x,y,z)]$ [S1, unofficial].
4. **Spectrum 4:** 3D FFT of $\rho(x,y,z) C(x,y,z)$ [S1, unofficial].
Each spectrum has the same dimensions as the padded input volume, containing complex numbers resulting from the FFT [G].

**Steps**

1. **Precomputation (Offline):**
    1. Zero-pad the input volume $\rho(x,y,z) C(x,y,z)$ to prevent aliasing artifacts (ghosting) [S3, unofficial]. The padding width on each side is $N(k_2-1)/2$, where $k_2$ is the factor by which the volume width is increased [S3, unofficial].
    2. Construct the linear depth function components $D_x, D_y, D_z$ for every voxel position $\mathbf{P}=(x,y,z)$ using $\mathbf{D} = m\mathbf{P} + \mathbf{b}$ [S1, unofficial].
    3. Create four weighted volumes:
        - $V_1(x,y,z) = \rho(x,y,z) C(x,y,z) [\tau/2 + \tau/2 D_x(x,y,z)]$ [S1, unofficial].
        - $V_2(x,y,z) = \rho(x,y,z) C(x,y,z) [\tau/2 + \tau/2 D_y(x,y,z)]$ [S1, unofficial].
        - $V_3(x,y,z) = \rho(x,y,z) C(x,y,z) [\tau/2 + \tau/2 D_z(x,y,z)]$ [S1, unofficial].
        - $V_4(x,y,z) = \rho(x,y,z) C(x,y,z)$ [S1, unofficial].
    4. Compute the 3D Fast Fourier Transform (FFT) for each of the four volumes to obtain spectra $S_1, S_2, S_3, S_4$ [S1, unofficial].

2. **Rendering (Per-View):**
    1. Calculate the constant offset $c_1 = \tau/2 - \tau/2 (V_x + V_y + V_z)$ [S1, unofficial].
    2. For the current viewing direction $\mathbf{V}$, extract 2D slices from each of the four spectra $S_1, S_2, S_3, S_4$ along the projection direction defined by $\mathbf{V}$ [S1, unofficial].
    3. Compute the 2D Inverse Fast Fourier Transform (IFFT) for each slice to obtain spatial domain images [S1, unofficial].
    4. Combine the images using the viewing direction components:
        $$ I = V_x \cdot \text{IFFT}(Slice_1) + V_y \cdot \text{IFFT}(Slice_2) + V_z \cdot \text{IFFT}(Slice_3) + c_1 \cdot \text{IFFT}(Slice_4) $$
    5. The result $I$ is the depth-cued image [S1, unofficial].

**Pseudocode**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def precompute_spectra(volume_rho_c, m, b_vec, tau, padding_factor):
    """
    Precomputes the four 3D spectra required for linear depth cueing.
    """
    N = volume_rho_c.shape[0]
    pad_width = int(N * (padding_factor - 1) / 2)
    padded_volume = np.pad(volume_rho_c, pad_width, mode='constant', constant_values=0)
    P_size = padded_volume.shape[0]
    
    coords = np.arange(-P_size//2, P_size//2)
    x, y, z = np.meshgrid(coords, coords, coords, indexing='ij')
    
    # D = m*P + b. b_vec is a 3D vector (bx, by, bz)
    Dx = m * x + b_vec[0]
    Dy = m * y + b_vec[1]
    Dz = m * z + b_vec[2]
    
    V1 = (tau / 2.0 + tau / 2.0 * Dx) * padded_volume
    V2 = (tau / 2.0 + tau / 2.0 * Dy) * padded_volume
    V3 = (tau / 2.0 + tau / 2.0 * Dz) * padded_volume
    V4 = padded_volume
    
    S1 = np.fft.fftn(V1)
    S2 = np.fft.fftn(V2)
    S3 = np.fft.fftn(V3)
    S4 = np.fft.fftn(V4)
    
    return [S1, S2, S3, unofficial]

def render_linear_depth_cueing(spectra, viewing_direction, tau):
    """
    Renders a single view using the precomputed spectra.
    """
    S1, S2, S3, S4 = spectra
    Vx, Vy, Vz = viewing_direction
    c1 = tau / 2.0 - tau / 2.0 * (Vx + Vy + Vz)
    
    # Note: The sources do not specify the exact algorithm for extracting a 2D slice 
    # from a 3D spectrum along an arbitrary viewing direction. Standard practice involves 
    # rotating the spectrum to align the viewing direction with the Z-axis and 
    # interpolating the central slice.
    Slice1 = extract_slice(S1, viewing_direction)
    Slice2 = extract_slice(S2, viewing_direction)
    Slice3 = extract_slice(S3, viewing_direction)
    Slice4 = extract_slice(S4, viewing_direction)
    
    Img1 = np.fft.ifftn(Slice1).real
    Img2 = np.fft.ifftn(Slice2).real
    Img3 = np.fft.ifftn(Slice3).real
    Img4 = np.fft.ifftn(Slice4).real
    
    Image = Vx * Img1 + Vy * Img2 + Vz * Img3 + c1 * Img4
    return Image

def extract_slice(spectrum_3d, viewing_direction):
    # The sources do not provide the specific implementation for extracting a slice from a 3D spectrum.
    # This typically involves defining a rotation matrix to align the viewing direction with the Z-axis,
    # applying the rotation to the frequency coordinates, interpolating the spectrum values,
    # and returning the central 2D slice.
    raise NotImplementedError("Slice extraction implementation not provided in sources.")
```

**Parameters**
- $\tau$: Constant linear attenuation coefficient. Not given in the sources.
- $\mathbf{V}$: Normalized viewing direction vector $(V_x, V_y, V_z)$. Convention: Points away from the eye [S1, unofficial].
- $m, \mathbf{b}$: Constants for the linear depth function $\mathbf{D} = m\mathbf{P} + \mathbf{b}$. Not given in the sources.
- $k_2$: Padding factor. Must be $>1$ to avoid ghosting [S3, unofficial].

**Edge Cases and Pitfalls**
- **Ghosting:** To avoid ghosting artifacts caused by periodic replicas in the spatial domain, the input volume must be surrounded by a margin of zeros [S3, unofficial]. The margin width is $N(k_2-1)/2$ on each side [S3, unofficial].
- **Viewing Direction Convention:** $\mathbf{V}$ must point away from the eye, not towards it, to match the derivation [S1, unofficial].
- **Precision:** The method relies on linear interpolation of the FFT slices. Using a better (wider) interpolation filter can reduce artifacts but increases processing time [S3, unofficial].

## Subtopics

### [Composite Depth Cueing and Directional Shading](1143-composite-depth-cueing-and-directional-shading.md)
Extends this method by integrating hemispherical directional shading into the same Fourier framework, allowing both effects to be computed in a single pass.

### Directional Shading via Fourier Projection-Slice
Applies the same projection-slice technique to directional lighting models, specifically handling the $|N \cdot L|$ product.

## Operating characteristics
- **Memory Complexity:** Requires storing 4 complex 3D spectra. For a $128^3$ voxel cube, this requires 48 megabytes [S1, unofficial].
- **Measured Performance:** On a 36 MHz Silicon Graphics 4D/320 VGX, rendering time was approximately 6 seconds per view for a $128^2$ image, with about 1.5 seconds per extracted slice [S1, unofficial].
- **Strengths:** Produces X-ray-like projections with no occlusion but sufficient shape cues for spatial understanding, especially in motion [S1, unofficial].
- **Limitations:** No occlusion is produced, which may be undesirable for opaque objects. Performance is sensitive to padding requirements and interpolation quality [S3, unofficial].
- **When to use:** When real-time or near-real-time depth-cued X-ray visualizations are needed, and occlusion is not required.
- **When not to use:** When occlusion is critical or when the volume is too large for the memory requirements of 4 spectra.

## Background
This method was developed by Marc Levoy as part of his work on volume rendering using the Fourier projection-slice theorem [S1, unofficial]. It was presented in the 1992 Graphics Interface conference paper "Volume Rendering using the Fourier Projection-Slice Theorem" [S2, unofficial]. The technique builds on the observation that integration is a linear operator, allowing the viewing direction to be factored out of the integral [S1, unofficial]. It is used in medical imaging and scientific visualization to enhance depth perception in transparent volume renderings [S1, unofficial].

## Sources
[S1] Volume Rendering using the Fourier Projection-Slice Theorem, https://graphics.stanford.edu/papers/fourier/fourier.pdf, fetched 2026-10-27 (unofficial)
[S2] Volume Rendering using the Fourier Projection-Slice Theorem, https://www.graphicsinterface.org/wp-content/uploads/gi1992-8.pdf, fetched 2026-10-27 (unofficial)
[S3] Fourier Projection-Slice Theorem in Volume Rendering, https://www.scribd.com/document/796298963/Marc-Levoy-Volume-rendering-using-the-Fourier-projection-slice-theorem, fetched 2026-10-27 (unofficial)
