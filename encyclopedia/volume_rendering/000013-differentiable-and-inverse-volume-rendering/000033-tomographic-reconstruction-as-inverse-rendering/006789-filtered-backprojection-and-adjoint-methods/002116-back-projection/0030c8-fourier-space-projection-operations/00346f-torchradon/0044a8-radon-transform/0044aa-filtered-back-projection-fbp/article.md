# Filtered Back-Projection (FBP)

Also called: Backprojection Algorithm, Filter Back Projection, Radon Transform Inversion, Rétro-projection filtrée

## Overview
Filtered Back-Projection (FBP) is the most widely used direct, analytic method for reconstructing a 2D image or 3D volume from its Radon transform (sinogram) [S1, unofficial][S3]. It solves the tomographic inverse problem by compensating for the inherent low-pass blurring of simple back-projection through high-pass frequency-domain filtering of the projection data [S3][S4, unofficial][S13, unofficial]. Unlike iterative solvers that model noise statistics or system geometry, FBP provides a closed-form reconstruction based on the [Fourier Slice Theorem](14376-fourier-slice-theorem.md), trading noise robustness for deterministic speed [S1, unofficial][S2][S7, unofficial].

## How it works
**Inputs and Outputs:** The input is a sinogram $P$ containing $N_\theta$ projection profiles $p_\theta(t)$, where each profile corresponds to a parallel-beam projection angle $\theta \in [0, \pi)$ and spatial coordinate $t$ [S3][S13, unofficial]. The output is a reconstructed 2D image $f(x,y)$ on a Cartesian grid [S1, unofficial][S3].

**Data Structures:**
*   **Sinogram:** 2D array of shape $(N_\theta, N_\rho)$, where $N_\theta$ is the number of angles and $N_\rho$ is the number of detector samples per projection [S3][S13, unofficial].
*   **Image:** 2D array of shape $(N_x, N_y)$, typically square ($N \times N$) [S3][S13, unofficial].
*   **Filter Kernel:** 1D array of length $N_\rho$ representing the frequency-domain filter $H(\nu)$ [S13, unofficial].

**Numbered Steps:**
1.  **Filtering:** For each angle $\theta$, the 1D projection $p_\theta(t)$ is convolved with a high-pass kernel $k(t)$ to produce $\tilde{p}_\theta(t)$ [S5, unofficial][S13, unofficial]. This is implemented efficiently in the frequency domain using the 1D Fast Fourier Transform (FFT) [S3][S5, unofficial][S13, unofficial].
2.  **Back-Projection:** The filtered projections are integrated over all angles to reconstruct the image [S1, unofficial][S3]. For each pixel $(x,y)$, the value is the sum of $\tilde{p}_\theta(t)$ evaluated at $t = x \cos \theta + y \sin \theta$ across all $\theta \in [0, \pi)$ [S3][S13, unofficial]. Because $t$ rarely aligns with integer detector indices, linear interpolation or Area kernels are applied during accumulation [S3][S13, unofficial].

**Formulas:**
The continuous reconstruction formula derived from the Fourier Slice Theorem is [S1, unofficial][S5, unofficial]:
$$ f(x, y) = \int_{0}^{\pi} \int_{-\infty}^{+\infty} P_\theta(\nu) \exp(2i\pi\nu(x \cos \theta + y \sin \theta)) |\nu| \, d\nu \, d\theta $$
This separates into two sequential operations [S1, unofficial][S3]:
1.  **Filtering:** $\tilde{p}_\theta(t) = p_\theta(t) * k(t)$, where $k(t)$ is the inverse Fourier transform of $|\nu|$ [S1, unofficial][S3].
2.  **Back-projection:** $f(x, y) = \int_{0}^{\pi} \tilde{p}_\theta(x \cos \theta + y \sin \theta) \, d\theta$ [S1, unofficial][S3].

**Parameters:**
*   **Filter Type:** Frequency response $H(\nu)$. Standard choices are Ram-Lak (ramp), Hann, Hamming, Shepp-Logan, or Cosine [S1, S4, S13, unofficial][S14, unofficial].
*   **Window Parameter ($\alpha$):** Controls high-frequency roll-off. For Hamming, $\alpha = 0.54$; for Hann, $\alpha = 0.5$ [S1, S13, unofficial].
*   **Radial Sampling Step ($d_\rho$):** Determines the Nyquist frequency $\nu_{Nyquist} = 1/(2d_\rho)$ and controls noise/sharpness trade-offs [S13, unofficial].

**Edge Cases and Pitfalls:**
*   **Interpolation:** Rays rarely cross detector grid points evenly; interpolation errors introduce reconstruction artifacts [S3][S4, unofficial].
*   **Noise Amplification:** The ramp filter $|\nu|$ linearly amplifies high-frequency noise, requiring windowing for practical use [S5, unofficial][S7, unofficial].
*   **Negative Values:** The ramp filter zeroes the DC component, introducing negative values in filtered projections to cancel star-shaped back-projection artifacts [S5, unofficial].
*   **Aliasing:** Under-sampling in angle ($N_\theta < 40$ for $512^2$ images) or detector spacing ($d_\rho > 1$) causes streak artifacts and contrast loss [S4, unofficial][S13, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def filtered_back_projection(sinogram, angles, filter_name='ram-lak', alpha=0.54, d_rho=1.0):
    """
    Reconstructs a 2D image from a sinogram using Filtered Back-Projection.
    
    Args:
        sinogram: ndarray of shape (N_angles, N_detectors)
        angles: ndarray of shape (N_angles,) in radians, range [0, pi)
        filter_name: str, one of 'ram-lak', 'hann', 'hamming', 'shepp-logan', 'cosine'
        alpha: float, window parameter (0.54 for hamming, 0.5 for hann)
        d_rho: float, radial sampling step (default 1.0)
        
    Returns:
        image: ndarray of shape (N_detectors, N_detectors)
    """
    N_angles, N_det = sinogram.shape
    image = np.zeros((N_det, N_det))
    
    # 1. Generate Filter Kernel
    freqs = np.fft.fftfreq(N_det, d=d_rho)
    nu_Nyquist = 0.5 / d_rho
    H = np.zeros(N_det)
    
    if filter_name == 'ram-lak':
        H = np.abs(freqs)
    elif filter_name in ['hann', 'hamming']:
        window = alpha + (1 - alpha) * np.cos(np.pi * freqs / nu_Nyquist)
        H = np.abs(freqs) * window
    elif filter_name == 'shepp-logan':
        omega = np.pi * freqs
        H = np.abs(freqs) * np.sinc(omega / np.pi)
    elif filter_name == 'cosine':
        H = np.abs(freqs) * np.cos(np.pi * freqs / (2 * nu_Nyquist))
    else:
        raise ValueError("Unknown filter")

    # 2. Filter the Sinogram
    sinogram_fft = np.fft.fft(sinogram, axis=1)
    filtered_sinogram_fft = sinogram_fft * H[np.newaxis, :]
    filtered_sinogram = np.fft.ifft(filtered_sinogram_fft, axis=1).real

    # 3. Back-Projection
    y_idx, x_idx = np.indices((N_det, N_det))
    x = x_idx - N_det / 2.0
    y = y_idx - N_det / 2.0
    
    for i, theta in enumerate(angles):
        proj = filtered_sinogram[i, :]
        t = x * np.cos(theta) + y * np.sin(theta)
        idx = t + N_det / 2.0
        
        idx0 = np.floor(idx).astype(int)
        idx1 = np.ceil(idx).astype(int)
        idx0 = np.clip(idx0, 0, N_det - 1)
        idx1 = np.clip(idx1, 0, N_det - 1)
        
        w = idx - idx0
        val = (1 - w) * proj[idx0] + w * proj[idx1]
        image += val

    return image
```

## Subtopics

### [Ramp Filter](12314-ramp-filter.md)
The basic high-pass filter $|\nu|$ applied to projection data before back-projection. It corrects for the blurring inherent in simple back-projection by weighting frequencies proportional to their magnitude. Choose when maximum spatial resolution is required and noise levels are low.

### [Discrete Inverse Radon Transform](14348-discrete-inverse-radon-transform.md)
Reconstructs a 2D image from its Radon transform by summing projection values into image pixels under parallel-beam geometry. It is conventionally implemented via FBP, which applies a frequency-domain filter before back-projection to correct for blurring. Choose for standard direct tomographic reconstruction.

### [Fourier Slice Theorem](14376-fourier-slice-theorem.md)
States that the 1D Fourier transform of a projection at angle $\theta$ equals the values of the 2D Fourier transform of the original function along a line through the origin at angle $\theta$. It links sinogram data to the object's frequency domain, enabling efficient analytical reconstruction via FFT. Choose to understand the frequency-domain derivation of FBP.

### [Iterative Reconstruction with Basis Expansion](16502-iterative-reconstruction-with-basis-expansion.md)
Models attenuation as a non-negative linear combination of basis functions to solve the inverse problem when FBP fails due to inconsistent projections or limited angles. Unlike FBP, it formulates reconstruction as a convex non-negative least-squares optimization, guaranteeing consistent light fields. Choose when FBP produces severe streaks or negative artifacts.

### Overscan Convolution Filter Generation
Generates convolution filters for tomographic reconstruction with an overscan border (typically 30% extra pixels) to handle boundary conditions and ensure symmetry [S15, unofficial]. It calculates overscan dimensions as $w_{over} = \lceil w \times 0.3 \rceil$ and $h_{over} = \lceil h \times 0.3 \rceil$, then builds the filter with these extended dimensions [S15, unofficial]. This preserves the parity (even/odd nature) of filter dimensions, ensuring pixel alignment consistency compared to non-overscanned filters [S15, unofficial].

### Filtered Backprojection Noise Shaping
Models CT noise from Poisson-distributed photon counting to a frequency-dependent Gaussian distribution via ramp filtering and interpolation [S4, unofficial]. The ideal ramp filter amplifies high-frequency noise, while windowed filters (Hanning, Hamming, Butterworth) create a band-pass noise spectrum [S4, unofficial].

### CT Noise Filtering and Modeling
Shapes CT noise from Poisson-distributed photon counting to a frequency-dependent Gaussian distribution via ramp filtering and interpolation during back-projection [S4, unofficial]. Windowed filters (Hanning, Hamming, Butterworth) attenuate the high-frequency noise amplified by the ramp filter, resulting in a band-pass noise spectrum [S4, unofficial]. Re-sampling during back-projection (e.g., via zoom reconstruction) further shapes the noise spectrum and reduces aliasing [S4, unofficial].

### 1D Fourier Filter Generation
Generates a 1D frequency-domain filter kernel for use in filtered back-projection [S16, unofficial]. For 'shepp-logan', it multiplies frequencies $\omega = \pi \times \text{fftfreq}$ by $\text{sinc}(\omega)$ [S16, unofficial]. For 'cosine', it multiplies by $\text{FFTshift}(\sin(\text{linspace}(0, \pi, \text{size}+1)[:-1]))$ [S16, unofficial]. For 'hamming' or 'hann', it multiplies by the respective window function shifted to center [S16, unofficial]. The ramp filter base array $f$ is defined as $f[0] = 0.25$, $f[1::2] = -1 / (\pi \times n)^2$ where $n = [1, 3, ..., \text{size}//2] \text{ concatenated with } [\text{size}//2-1, ..., 1]$, and the filter is $2 \times \text{real}(\text{FFT}(f))$ [S16, unofficial]. Returns a tensor of shape `(size, 1)` [S16, unofficial].

### Filtered Residual Update (FWI-style)
Updates the volume using a gradient-based approach with Fourier filtering and Poisson weighting, typical for Full Waveform Inversion [S17, unofficial]. Steps: 1. Forward project residual. 2. Filter residual. 3. Compute L2 norm. 4. Scale residual. 5. Backproject to temporary volume. 6. Normalize back-projection weights. 7. Update volume [S17, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N \log N)$ due to FFT-based filtering, making it competitive with Fourier methods [S13, unofficial].
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Significantly faster than iterative methods, with GPU-parallelizable implementations due to independent pixel contributions [S2][S7, unofficial][S14, unofficial].
*   **Strengths:** Fast, deterministic, non-iterative, provides direct control over noise reduction via filter selection [S3][S7, unofficial].
*   **Limitations:** Prone to streak artifacts from metal or sparse views [S7, unofficial]. Amplifies high-frequency noise [S5, unofficial][S7, unofficial]. Requires projections over 180 degrees (π radians) [S13, unofficial]. The ramp filter introduces negative values to cancel star artifacts [S5, unofficial].
*   **When to Use:** Standard CT reconstruction with adequate angular coverage and manageable noise levels [S3][S7, unofficial].
*   **When Not to Use:** Sparse view tomography, low-dose scenarios with high noise, or inconsistent data where iterative methods are preferred [S2][S7, unofficial].

## Background
FBP was developed as the most widely used direct reconstruction method, implemented in commercial scanners, PET, and SPECT [S1, unofficial][S3]. It is based on the Radon transform inversion and the Fourier Slice Theorem [S1, S13, unofficial]. The method was popularized by Hounsfield for CT scanners [S1, unofficial]. It remains an analytic, non-iterative technique that provides control over noise reduction [S3].

## Sources
[S1] Reconstruction Tomographique Mojette, https://theses.hal.science/tel-00426920v1, fetched 2026-10-26 (unofficial)
[S2] Improved dynamic imaging of multiphase flow by constrained tomographic reconstruction., https://doi.org/10.1038/s41598-021-91776-1, fetched 2026-10-26
[S3] Tomographic image reconstruction and rendering with texture-mapping hardware, https://doi.org/10.1117/12.179259, fetched 2026-10-26
[S4] Iso-Surface Volume Rendering : speed and accuracy for medical applications, https://doi.org/10.3990/1.9789036513982, fetched 2026-10-26 (unofficial)
[S5] Élaboration d'une méthode tomographique de reconstruction 3D en vélocimétrie par image de particules basée sur les processus ponctuels marqués, https://hal.science/tel-01292656v3, fetched 2026-10-26 (unofficial)
[S6] guibo-tech/Tomographic-Reconstruction, https://github.com/guibo-tech/Tomographic-Reconstruction, fetched 2026-10-26 (unofficial)
[S7] 3D reconstruction from CT, https://pycad.co/blog/3-d-reconstruction-ct/, fetched 2026-10-26 (unofficial)
[S8] GPU-Accelerated D2VR, https://doi.org/10.2312/vg/vg06/023-030, fetched 2026-10-26 (unofficial)
[S9] The Principles and Practice of Computed Tomography Volume Rendering, https://www.flyriver.com/g/ct-volume-rendering, fetched 2026-10-28 (unofficial)
[S10] Llama version of Ct Volume Rendering, https://www.flyriver.com/l/ct-volume-rendering, fetched 2026-10-29 (unofficial)
[S11] ChatGPT version of Ct Volume Rendering, https://www.flyriver.com/s/ct-volume-rendering, fetched 2026-10-29 (unofficial)
[S12] Cone-beam backprojection tool, https://elektronika.kvalitne.cz/SW/graphics/cone_beam_backprojection/cone_beam_backprojection_eng.html, fetched 2026-10-29
[S13] The Theory of Diffraction Tomography, https://doi.org/10.48550/arxiv.1507.00466, fetched 2026-10-29 (unofficial)
[S14] Précision et qualité en reconstruction tomographique : algorithmes et applications, https://doi.org/10.70675/d2bc4875z6a5az46afz9289z2fe16b3a43f3, fetched 2026-10-30 (unofficial)
[S15] plot_radon_transform.rst.txt, https://scikit-image.org/docs/stable/_sources/auto_examples/transform/plot_radon_transform.rst.txt, fetched 2026-10-30 (unofficial)
[S16] simon-frankau/rediscovering-tomography, https://github.com/simon-frankau/rediscovering-tomography, fetched 2026-10-26 (unofficial)
[S17] tomluetjen/torchskradon, https://github.com/tomluetjen/torchskradon, fetched 2026-10-27 (unofficial)
