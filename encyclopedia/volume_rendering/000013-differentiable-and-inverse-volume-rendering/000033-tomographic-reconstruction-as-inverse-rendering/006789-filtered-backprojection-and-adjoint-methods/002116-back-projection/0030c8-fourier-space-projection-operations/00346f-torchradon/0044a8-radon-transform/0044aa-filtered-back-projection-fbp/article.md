# Filtered Back-Projection (FBP)

Also called: Filter Back Projection, Rétro-projection filtrée

## Overview
Filtered Back-Projection (FBP) is the most widely used direct, analytic method for reconstructing a 2D image (or 3D volume via slice-by-slice processing) from its Radon transform (sinogram) [S1, unofficial][S3][S7, S8, unofficial]. It solves the inverse problem of tomography by compensating for the inherent blurring of simple back-projection through high-pass filtering of the projection data in the frequency domain [S3][S4, S13, unofficial]. Unlike iterative methods such as [Iterative Reconstruction with Basis Expansion](16502-iterative-reconstruction-with-basis-expansion.md), which solve linear systems directly, FBP provides a closed-form solution based on the [Fourier Slice Theorem](14376-fourier-slice-theorem.md), making it significantly faster but prone to noise amplification and streak artifacts from sparse or inconsistent data [S1, unofficial][S2][S7, unofficial]. It is the most widely used direct reconstruction method, implemented in commercial scanners [S1, unofficial][S3].

## How it works
**Inputs:** A sinogram $P$ containing $N_\theta$ projection profiles, where each profile $p_\theta(t)$ corresponds to a projection angle $\theta \in [0, \pi)$ and spatial coordinate $t$. The projections are assumed to be uniformly spaced over 180 degrees [S3][S13, unofficial].
**Outputs:** A reconstructed 2D image $f(x,y)$ defined on a Cartesian grid [S1, unofficial][S3].

**Data Structures:**
*   **Sinogram:** A 2D array of shape $(N_\theta, N_\rho)$, where $N_\theta$ is the number of angles and $N_\rho$ is the number of detector samples per projection [S3][S13, unofficial].
*   **Image:** A 2D array of shape $(N_x, N_y)$, typically square ($N \times N$) [S3][S13, unofficial].
*   **Filter Kernel:** A 1D array representing the frequency-domain filter, typically of length $N_\rho$ [S13, unofficial].

**Parameters:**
*   **Filter Type:** The frequency response $H(\nu)$. Common choices are Ram-Lak (ramp), Hann, Hamming, Shepp-Logan, or Cosine [S1, S4, S13, S14, unofficial].
*   **Window Parameter ($\alpha$):** Controls the roll-off of windowed filters. For Hamming, $\alpha = 0.54$; for Hann, $\alpha = 0.5$ [S1, S13, unofficial].
*   **Nyquist Frequency ($\nu_{Nyquist}$):** Determined by the sampling step $d\rho$ of the projection data [S13, unofficial].

**Algorithm Steps:**

1.  **Filtering:** For each projection angle $\theta$, the 1D projection $p_\theta(t)$ is filtered to produce $\tilde{p}_\theta(t)$ [S5, S13, unofficial]. This is most efficiently done in the frequency domain using the Fast Fourier Transform (FFT) [S3][S5, S13, unofficial].
    *   Compute the 1D FFT of the projection: $\hat{P}_\theta(\nu) = \text{FFT}(p_\theta(t))$ [S13, unofficial].
    *   Multiply by the filter kernel $H(\nu)$: $\hat{\tilde{P}}_\theta(\nu) = \hat{P}_\theta(\nu) \cdot H(\nu)$ [S13, unofficial].
    *   Compute the inverse 1D FFT to get the filtered projection: $\tilde{p}_\theta(t) = \text{IFFT}(\hat{\tilde{P}}_\theta(\nu))$ [S13, unofficial].

2.  **Back-Projection:** The filtered projections are "smeared" back across the image grid [S5, S13, unofficial]. For each pixel $(x,y)$ in the output image, the value is the sum of the filtered projection values at the location corresponding to the ray passing through $(x,y)$ for all angles $\theta$ [S3][S13, unofficial].
    *   For each angle $\theta \in [0, \pi)$:
        *   Calculate the projection coordinate $t = x \cos \theta + y \sin \theta$ for each pixel $(x,y)$ [S3][S13, unofficial].
        *   Interpolate the value from the filtered projection $\tilde{p}_\theta(t)$ at coordinate $t$. Linear interpolation is common, though Area kernels provide better SSIM [S3][S13, unofficial].
        *   Accumulate the interpolated value into the pixel $(x,y)$ [S3][S13, unofficial].

**Formulas:**
The continuous reconstruction formula derived from the Fourier Slice Theorem is [S1, S5, unofficial]:
$$ f(x, y) = \int_{0}^{\pi} \int_{-\infty}^{+\infty} \hat{P}_\theta(\nu) \exp(2i\pi\nu(x \cos \theta + y \sin \theta)) |\nu| \, d\nu \, d\theta $$
This separates into three main steps: projection, filtering, and back-projection [S1, unofficial]:
1.  **Filtering:** $\tilde{p}_\theta(t) = p_\theta(t) * k(t)$, where $k(t)$ is the inverse Fourier transform of $|\nu|$ [S1, unofficial][S3].
2.  **Back-projection:** $f(x, y) = \int_{0}^{\pi} \tilde{p}_\theta(x \cos \theta + y \sin \theta) \, d\theta$ [S1, unofficial][S3].

**Filter Kernels:**
*   **Ram-Lak (Ramp):** $H(\nu) = |\nu|$ for $|\nu| \le \nu_{Nyquist}$, 0 otherwise. Amplifies high frequencies, leading to noise [S1, S5, S7, unofficial].
*   **Windowed Filters:** To reduce noise, the ramp filter is multiplied by a window $W(\nu)$ [S1, S4, unofficial]:
    $$ H(\nu) = |\nu| \cdot W(\nu) $$
    For Hann/Hamming windows [S1, S13, unofficial]:
    $$ W(\nu) = \begin{cases} \alpha + (1 - \alpha) \cos\left(\frac{\pi \nu}{\nu_{Nyquist}}\right) & \text{if } |\nu| < \nu_{Nyquist} \\ 0 & \text{otherwise} \end{cases} $$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def filtered_back_projection(sinogram, angles, filter_name='ram-lak', alpha=0.54):
    """
    Reconstructs a 2D image from a sinogram using Filtered Back-Projection.
    
    Args:
        sinogram: ndarray of shape (N_angles, N_detectors)
        angles: ndarray of shape (N_angles,) in radians, range [0, pi)
        filter_name: str, one of 'ram-lak', 'hann', 'hamming', 'shepp-logan', 'cosine'
        alpha: float, window parameter (0.54 for hamming, 0.5 for hann)
        
    Returns:
        image: ndarray of shape (N_detectors, N_detectors)
    """
    N_angles, N_det = sinogram.shape
    image = np.zeros((N_det, N_det))
    
    # 1. Generate Filter Kernel
    freqs = np.fft.fftfreq(N_det, d=1.0)
    H = np.zeros(N_det)
    nu_max = 0.5  # Nyquist frequency for d=1
    
    if filter_name == 'ram-lak':
        H = np.abs(freqs)
    elif filter_name in ['hann', 'hamming']:
        window = alpha + (1 - alpha) * np.cos(np.pi * freqs / nu_max)
        H = np.abs(freqs) * window
    elif filter_name == 'shepp-logan':
        omega = np.pi * freqs
        sinc_vals = np.sinc(omega / np.pi)
        H = np.abs(freqs) * sinc_vals
    elif filter_name == 'cosine':
        H = np.abs(freqs) * np.cos(np.pi * freqs / (2 * nu_max))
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

**Edge Cases and Pitfalls:**
*   **Interpolation:** The ray defined by $t = x \cos \theta + y \sin \theta$ rarely aligns with integer detector indices. Interpolation errors can cause artifacts [S3][S4, unofficial].
*   **Noise Amplification:** The ramp filter $|\nu|$ amplifies high-frequency noise [S5, S7, unofficial].
*   **Negative Values:** The ramp filter zeroes the DC component, introducing negative values in the filtered projections [S5, S13, unofficial].
*   **Aliasing:** Under-sampling in angle ($N_\theta$) or detector ($N_\rho$) causes streak artifacts and loss of contrast [S4, S13, unofficial].

## Subtopics

### [Ramp Filter](12314-ramp-filter.md)
The basic high-pass filter $|\nu|$ used in FBP. It corrects for blurring but amplifies noise. Choose when high resolution is needed and noise is low.

### [Discrete Inverse Radon Transform](14348-discrete-inverse-radon-transform.md)
The mathematical framework for FBP. It assumes parallel beam geometry and uniform angular sampling. Choose for standard CT reconstruction.

### [Fourier Slice Theorem](14376-fourier-slice-theorem.md)
The theoretical basis for FBP, linking 1D projections to 2D Fourier slices. Choose to understand the frequency-domain derivation of FBP.

### [Iterative Reconstruction with Basis Expansion](16502-iterative-reconstruction-with-basis-expansion.md)
An alternative to FBP for inconsistent data or limited angles. Choose when FBP fails due to sparse views or noise.

### Overscan Convolution Filter Generation
A method to generate convolution filters for tomographic reconstruction that includes an overscan border (typically 30% extra pixels) to handle boundary conditions and ensure symmetry [S15, unofficial]. It calculates overscan dimensions as $w_{over} = \lceil w \times 0.3 \rceil$ and $h_{over} = \lceil h \times 0.3 \rceil$, then builds the filter with these extended dimensions [S15, unofficial]. This preserves the parity (even/odd nature) of the filter dimensions, ensuring pixel alignment consistency compared to non-overscanned filters [S15, unofficial].

### Filtered Backprojection Noise Shaping
Models CT noise from Poisson-distributed photon counting to a frequency-dependent Gaussian distribution via ramp filtering and interpolation [S4, unofficial]. The ideal ramp filter amplifies high-frequency noise, while windowed filters (Hanning, Hamming, Butterworth) create a band-pass noise spectrum [S4, unofficial]. Re-sampling during backprojection (e.g., via zoom reconstruction) further shapes the noise spectrum and reduces aliasing [S4, unofficial].

### CT Noise Filtering and Modeling
Models and shapes CT noise from Poisson-distributed photon counting to a frequency-dependent Gaussian distribution via ramp filtering and interpolation during backprojection [S4, unofficial]. Windowed filters (Hanning, Hamming, Butterworth) attenuate the high-frequency noise amplified by the ramp filter, resulting in a band-pass noise spectrum [S4, unofficial]. Re-sampling during backprojection (e.g., via zoom reconstruction) further shapes the noise spectrum and reduces aliasing [S4, unofficial].

### 1D Fourier Filter Generation
Generates a 1D frequency domain filter kernel for use in filtered backprojection [S16, unofficial]. For 'shepp-logan', it multiplies frequencies by $\text{sinc}(\omega)$ where $\omega = \pi \times \text{fftfreq}$ [S16, unofficial]. For 'cosine', it multiplies by $\text{FFTshift}(\sin(\text{linspace}(0, \pi, \text{size}+1)[:-1]))$ [S16, unofficial]. For 'hamming' or 'hann', it multiplies by the respective window function shifted to center [S16, unofficial]. The ramp filter base array $f$ is defined as $f[0] = 0.25$, $f[1::2] = -1 / (\pi \times n)^2$ where $n = [1, 3, ..., \text{size}//2] \text{ concatenated with } [\text{size}//2-1, ..., 1]$, and the filter is $2 \times \text{real}(\text{FFT}(f))$ [S16, unofficial]. Returns a tensor of shape `(size, 1)` [S16, unofficial].

### Filtered Residual Update (FWI-style)
Updates the volume using a gradient-based approach with Fourier filtering and Poisson weighting, typical for Full Waveform Inversion [S17, unofficial]. Steps: 1. Forward project residual. 2. Filter residual. 3. Compute L2 norm. 4. Scale residual. 5. Backproject to temporary volume. 6. Normalize backprojection weights. 7. Update volume [S17, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N \log N)$ due to the use of FFTs for filtering, making it competitive with Fourier methods [S13, unofficial].
*   **Memory Complexity:** $O(N^2)$ for storing the sinogram and the reconstructed image [S13, unofficial].
*   **Performance:** FBP is significantly faster than iterative methods [S2][S7, unofficial]. It is the most widely used direct reconstruction method, implemented in commercial scanners [S1, unofficial][S3].
*   **Strengths:** Fast, deterministic, non-iterative, provides control over noise via filter selection [S3][S7, unofficial].
*   **Limitations:** Prone to streak artifacts from metal or sparse views [S7, unofficial]. Amplifies noise [S5, S7, unofficial]. Requires projections over a full hemisphere (180 degrees) [S13, unofficial]. Can produce negative values with inconsistent data [S13, unofficial].
*   **When to Use:** Standard CT reconstruction with adequate angular coverage and manageable noise levels [S3][S7, unofficial].
*   **When Not to Use:** Sparse view tomography, low-dose scenarios with high noise, or inconsistent data where iterative methods are preferred [S2][S7, unofficial].

## Background
FBP was developed as the most widely used direct reconstruction method, implemented in commercial scanners, PET, and SPECT [S1, unofficial][S3]. It is based on the Radon transform inversion and the Fourier Slice Theorem [S1, S13, unofficial]. The method was popularized by Hounsfield for CT scanners [S1, unofficial]. It is an analytic, non-iterative technique that provides control over noise reduction [S3].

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
[S13] Précision et qualité en reconstruction tomographique : algorithmes et applications, https://doi.org/10.70675/d2bc4875z6a5az46afz9289z2fe16b3a43f3, fetched 2026-10-30 (unofficial)
[S14] plot_radon_transform.rst.txt, https://scikit-image.org/docs/stable/_sources/auto_examples/transform/plot_radon_transform.rst.txt, fetched 2026-10-30 (unofficial)
[S15] simon-frankau/rediscovering-tomography, https://github.com/simon-frankau/rediscovering-tomography, fetched 2026-10-26 (unofficial)
[S16] tomluetjen/torchskradon, https://github.com/tomluetjen/torchskradon, fetched 2026-10-27 (unofficial)
[S17] cicwi/flexTOMO, https://github.com/cicwi/flexTOMO, fetched 2026-10-27 (unofficial)
