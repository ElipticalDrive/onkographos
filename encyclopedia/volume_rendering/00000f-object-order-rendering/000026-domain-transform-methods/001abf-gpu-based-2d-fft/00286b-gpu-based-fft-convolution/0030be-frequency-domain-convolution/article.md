# Frequency Domain Convolution

Also called: Energy-dependent PSF convolution blur, FFT Convolution, Point Spread Function (PSF) Convolution

## Overview
Frequency Domain Convolution is a blurring technique that applies energy-specific point-spread functions (PSFs) to monoenergetic sub-images via convolution before summing, assuming normally-incident, isoplanatic, and isotropic detector response [S1, unofficial]. It solves the problem of efficiently computing large-kernel spatial convolutions by transforming inputs to the frequency domain, multiplying transforms, and inverse transforming, which is computationally economical for large kernels [S3, unofficial]. Unlike direct spatial convolution, it leverages the Convolution Theorem to reduce computational cost [S3, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** A set of monoenergetic sub-images (or radial energy tallies remapped to Cartesian pixels) $T_{m,n,j}$ for each energy group $j$, and a corresponding Point Spread Function (PSF) kernel $PSF_j$ for each energy group [S1, unofficial].
- **Output:** A final blurred image $I$ formed by summing the convolved sub-images [S1, unofficial].

**Data Structures:**
- **Sub-images:** 2D arrays $T_{m,n,j}$ where $m,n$ are spatial coordinates and $j$ indexes energy groups [S1, unofficial].
- **PSF Kernels:** 2D arrays $PSF_j$ describing the spreading of a point signal for energy $j$ [S2, unofficial].
- **Frequency Transforms:** Complex-valued arrays $G_{u,v}$ and $H_{u,v}$ representing the Fourier transforms of the image and kernel, respectively [S3, unofficial].

**Steps:**
1. **Remap Radial Tallies (if applicable):** If starting from Monte Carlo radial energy tallies, remap them onto the Cartesian pixel array at runtime by calculating the overlap integral fraction of each tally volume contained within each pixel [S1, unofficial]. If tally radii are fixed across energy groups, compute these remapping integrals once and reuse them [S1, unofficial].
2. **Generate PSF:** Determine the PSF $PSF_j$ appropriate for the photon energy of the specific sub-image $j$ [S1, unofficial]. The PSF describes the spreading of a point signal, such as optical blurring [S2, unofficial].
3. **Pad Kernel:** Pad the PSF kernel $PSF_j$ with zeros to match the dimensions of the sub-image $T_{m,n,j}$ to avoid circular convolution artifacts [S3, unofficial].
4. **Forward FFT:** Compute the 2D Fast Fourier Transform (FFT) of the sub-image $T_{m,n,j}$ to obtain $G_{u,v}$ and the FFT of the padded PSF $PSF_j$ to obtain $H_{u,v}$ [S3, unofficial].
5. **Frequency Multiplication:** Multiply the transforms element-wise: $G_{u,v} \cdot H_{u,v}$ [S3, unofficial].
6. **Inverse FFT:** Compute the inverse 2D FFT of the product to obtain the convolved sub-image in the spatial domain [S3, unofficial].
7. **Summation:** Sum the convolved sub-images across all energy groups $j$ to form the total image $I$ [S1, unofficial].

**Formula:**
The 2-D Convolution Theorem states that spatial convolution is equivalent to multiplication in the frequency domain [S3, unofficial]:

$$g_{x,y} * h_{x,y} = \sum_{a=0}^{N-1} \sum_{b=0}^{N-1} h_{a,b} \cdot g_{x-a,y-b} \Leftrightarrow G_{u,v} H_{u,v}$$

where:
- $*$ is spatial convolution.
- $g_{x,y}$ and $h_{x,y}$ are the spatial domain signals (image and kernel) [S3, unofficial].
- $G_{u,v}$ and $H_{u,v}$ are their frequency domain transforms [S3, unofficial].
- $a, b$ are dummy variables for the summation ranging over the entire image size $N$ [S3, unofficial].
- $N$ is the dimension size assumed in the convolution sum limits (0 to $N-1$) [S3, unofficial].

**Normalization:**
To conserve energy, the sum over all pixel positions in the kernel should equal 1, ensuring the filter does not generate new energy in the image [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def zeros_like(arr):
    return np.zeros_like(arr)

def pad_zeros(kernel, target_shape):
    padded = np.zeros(target_shape, dtype=kernel.dtype)
    kh, kw = kernel.shape
    padded[:kh, :kw] = kernel
    return padded

def fft2(arr):
    return np.fft.fft2(arr)

def ifft2(arr):
    return np.fft.ifft2(arr)

def real(arr):
    return np.real(arr)

def frequency_domain_convolution(sub_images, psf_kernels, n_groups):
    """
    Convolve monoenergetic sub-images with energy-specific PSFs using FFT.
    
    Args:
        sub_images: List of 2D arrays T_{m,n,j} for j in 0..n_groups-1.
        psf_kernels: List of 2D arrays PSF_j for j in 0..n_groups-1.
        n_groups: Number of energy groups.
        
    Returns:
        final_image: 2D array representing the summed blurred image.
    """
    final_image = zeros_like(sub_images[0])
    
    for j in range(n_groups):
        image = sub_images[j]
        kernel = psf_kernels[j]
        
        # Ensure kernel is normalized to conserve energy [S2, unofficial]
        kernel = kernel / np.sum(kernel)
        
        # Pad kernel to match image dimensions to prevent circular convolution [S3, unofficial]
        padded_kernel = pad_zeros(kernel, image.shape)
        
        # Forward FFT of image and padded kernel [S3, unofficial]
        G = fft2(image)
        H = fft2(padded_kernel)
        
        # Multiply in frequency domain [S3, unofficial]
        product = G * H
        
        # Inverse FFT to get convolved sub-image [S3, unofficial]
        convolved_sub_image = real(ifft2(product))
        
        # Sum into final image [S1, unofficial]
        final_image += convolved_sub_image
        
    return final_image
```

**Edge Cases and Pitfalls:**
- **Circular Convolution:** If the kernel is not padded to the image size, the FFT-based convolution will wrap around, causing artifacts. Zero-padding is required [S3, unofficial].
- **Normalization:** Incorrect kernel normalization can lead to energy gain or loss in the final image [S2, unofficial].
- **Isoplanatic Assumption:** This method assumes the PSF is constant across the image (isoplanatic) [S1, unofficial].

## Subtopics

### [Foveated Spatially Varying Lens Approximation](14591-foveated-spatially-varying-lens-approximation.md)
This method approximates spatially variant focus and aberration control by providing the correct lens function where the user is looking, rather than computing the full spatially variant solution. It builds on [Frequency Domain Convolution](6341-frequency-domain-convolution.md) by substituting a fixed lens phase function with a temporally varying one derived from eye tracking. Unlike piece-wise methods, it provides a smooth and continuous falloff of aberration correction outside the foveal region without sharp phase discontinuities.

## Operating characteristics
- **Time Complexity:** Not given in the sources. The method is noted as computationally economical for large kernels compared to direct spatial convolution [S3, unofficial].
- **Memory Complexity:** Requires storage for the image, the padded kernel, and their frequency transforms [S3, unofficial].
- **Strengths:** High performance for large kernels [S3, unofficial].
- **Limitations:** Assumes isoplanatic (spatially invariant) blur; requires padding which increases memory usage [S3, unofficial].
- **When to Use:** When applying large, spatially invariant blurs (e.g., optical PSF simulation) to images or sub-images [S1, S3, unofficial].
- **When Not to Use:** When the blur is strongly spatially variant and cannot be approximated by a fixed PSF [S1, unofficial].

## Background
The method originates from the application of the Convolution Theorem to image processing, where spatial convolution is performed by transforming inputs to the frequency domain, multiplying transforms, and inverse transforming [S3, unofficial]. It is used in computer graphics and physics to blur images or fix imperfections of optical systems by convolving with the inverse of a PSF [S2, unofficial]. In medical imaging and tomography simulations, it is used to account for energy-dependent blurring on the part of the detector by blurring sub-images for each energy individually before summing the results [S1, unofficial].

## Sources
[S1] Concluding Report: Quantitative Tomography Simulations and Reconstruction Algorithms, https://digital.library.unt.edu/ark:/67531/metadc1402437/?q=tomographic reconstruction, fetched 2026-10-28 (unofficial)
[S2] PDF Real-Time Light Transport in Analytically Integrable Participating Media, https://cgg.mff.cuni.cz/~tomas/publications/pub-thesis-real-time-scattering/thesis.pdf, fetched 2026-10-29 (unofficial)
[S3] Fourier volume rendering, https://shiftleft.com/mirrors/www.hpl.hp.com/techreports/95/HPL-95-73.pdf, fetched 2026-10-31 (unofficial)
