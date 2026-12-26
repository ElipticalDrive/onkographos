# Windowed Fourier Transform

Also called: Gabor Transform

## Overview
The Windowed Fourier Transform (WFT), also known as the Gabor Transform, addresses the lack of spatial localization in the classical Fourier Transform by applying a sliding window to the signal [S1, unofficial]. Unlike the standard Fourier Transform, which covers the entire spatial domain and makes it difficult to locate irregularities, the WFT translates a window function along the spatial axis to provide a joint time-frequency (or space-frequency) representation [S1, unofficial]. This allows for the localization of high-frequency components within specific regions of the signal [S1, unofficial]. It builds on [Fourier Transform](2288-fourier-transform.md) and differs from [Centered DFT](6328-centered-dft.md) by explicitly localizing frequency content via windowing rather than global spectral analysis.

## How it works
**Inputs and Outputs:**
*   **Input:** A signal $f(x)$ (typically in $L^2(\mathbb{R})$) and a window function $g(x)$ (or $w(x)$) with finite support or rapid decay [S1, unofficial].
*   **Output:** A 2D complex-valued function $G_f(u, \omega)$ representing the transform at position $u$ and frequency $\omega$ [S1, unofficial].

**Data Structures:**
*   The output is typically stored as a 2D grid (spectrogram or coefficient map) where one axis represents spatial position and the other represents frequency [G].
*   The window function is a 1D array (or kernel) centered at the current position [G].

**Numbered Steps:**
1.  Select a window function $g(x)$ with finite support or rapid decay [S1, unofficial].
2.  Discretize the signal and the window [G].
3.  Slide the window across the signal at discrete positions $u$ [S1, unofficial].
4.  At each position $u$, compute the Fourier Transform of the windowed signal segment $f(x)g(x-u)$ [S1, unofficial].
5.  Store the resulting complex coefficients [G].

**Formulas:**
The continuous Windowed Fourier Transform is defined as [S1, unofficial]:
$$ G_f(u, \omega) = \int_{-\infty}^{\infty} f(x) g^*(x - u) e^{-i \omega x} \, dx $$
Where:
*   $u$ is the spatial translation (center of the window) [S1, unofficial].
*   $\omega$ is the frequency variable [S1, unofficial].
*   $g^*$ denotes the complex conjugate of the window function [G].
*   $f(x)$ is the input signal [S1, unofficial].

In the context of holographic light field reconstruction, the observable light field $L$ is computed as the squared magnitude of the Short-Time Fourier Transform (STFT) of the complex-valued hologram $h$ [S2]:
$$ L(x, y, u_x, u_y) = \left| \text{STFT} \left[ h(x', y'), (x, y), (u_x, u_y) \right] \right|^2 $$
Where the STFT integral is [S2]:
$$ \text{STFT} = \int_{-\infty}^{\infty} \int_{-\infty}^{\infty} h(x', y') w(x - x', y - y') e^{-i (u_x x' + u_y y')} \, dx' dy' $$
Here, $w$ is the window function (e.g., Hann window), and $u_x, u_y$ are spatial frequencies related to angles $\theta_x, \theta_y$ by $u_{x,y} = \sin(\theta_{x,y})/\lambda$ [S2].

**Parameters:**
*   **Window Function:** Common choices include the Hann window [S2]. The window determines the trade-off between spatial and frequency resolution [S3].
*   **Window Size:** Determines the resolution. A wider window provides finer frequency resolution but coarser spatial resolution [S3].

**Edge Cases and Pitfalls:**
*   **Phase Loss:** While the STFT contains both amplitude and phase and is invertible, its squared magnitude (the observable light field) does not contain phase information and is therefore not invertible [S2]. This creates an ill-posed problem for holographic stereograms [S2].
*   **Uncertainty Principle:** A wider time-window leads to coarser timing resolution but finer frequency resolution, and vice versa [S3].

## Subtopics

### [Aperture Apodization](10803-aperture-apodization.md)
Aperture Apodization suppresses side-lobe leakage and aperture diffraction artifacts caused by the sharp intensity edges of a rectangular synthetic aperture during numerical holographic reconstruction. It smoothly tapers the aperture edges to zero, reducing strong diffraction effects at the borders. The method is applied after selecting a sub-region of the hologram to define a specific viewpoint.

### [Anisotropic Noise](16450-anisotropic-noise.md)
Anisotropic noise is a procedural noise function that supports high-quality anisotropic filtering by tiling the frequency domain into oriented subbands. Unlike isotropic noise functions which force a trade-off between aliasing artifacts and loss of detail on tilted surfaces, anisotropic noise adapts its frequency content to non-uniform perspective distortions by blending pre-computed oriented bands. It sets itself apart from its sibling [Aperture Apodization](10803-aperture-apodization.md) by explicitly modeling orientation in the frequency decomposition, allowing it to approximate any desired anisotropic frequency spectrum on a surface.

### Short-Time Fourier Transform (STFT)
**Definition:** A computationally efficient tool for computing the observable light field directly from a hologram [S2]. It uses a sliding window to compute local Fourier transforms of the complex-valued hologram [S2].
**Pitfall:** The STFT contains both amplitude and phase and is invertible, but its squared magnitude (the observable light field) does not contain phase information and is therefore not invertible [S2]. Holographic stereograms solve the ill-posed problem of inverting a spectrogram [S2].

### Hierarchical Fourier Transform Mapping
**Definition:** Mapping Fourier-related transforms to a neural network by expressing them as Fredholm equations with window functions applied to define intermediate domains [S3].
**Steps:**
1.  Apply a window function to the integral to define intermediate domains between input and output [S3].
2.  Vary window size to obtain a progressive transform between time- and frequency-domains, factorizing the Fourier transform into incremental steps [S3].
3.  If the window function is widened by a factor of two at each hierarchical stage, the data flow resembles the radix-2 FFT algorithm [S3].
**Formula:** The Fredholm equation kernel is $K(u, v) = e^{-iuv}$, where $K$ is the integration kernel, and $u$ and $v$ are frequency/space variables [S3].
**Comparison:** Factorizes the Fourier transform into incremental steps, achieving similar computational complexity savings as brute-force fully-connected models [S3].
**Usage:** Conceptually extendable to MRI reconstruction and other Fourier-related tomographic problems [S3].

## Operating characteristics
*   **Time Complexity:** Not explicitly given in the sources. However, the hierarchical variant resembles the radix-2 FFT algorithm, suggesting $O(N \log N)$ complexity for specific hierarchical implementations [S3].
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Provides spatial localization of frequency information, which the standard Fourier Transform lacks [S1, unofficial]. Efficient for computing observable light fields from holograms [S2].
*   **Limitations:** The squared magnitude (spectrogram) loses phase information, making inversion ill-posed [S2]. Resolution is constrained by the uncertainty principle [S3].

## Background
The Windowed Fourier Transform was defined by Gabor to localize the information provided by the Fourier Transform [S1, unofficial]. It is used in various applications including holographic near-eye displays [S2] and tomographic reconstruction via hierarchical neural networks [S3].

## Sources
[S1] Direct rendering of multiresolution decomposed volume data., https://doi.org/10.82465/4870, fetched 2026-10-26 (unofficial)
[S2] Holographic near-eye displays based on overlap-add stereograms, https://doi.org/10.1145/3355089.3356517, fetched 2026-11-01
[S3] A hierarchical approach to deep learning and its application to tomographic reconstruction, https://doi.org/10.1117/12.2534615, fetched 2026-10-27
