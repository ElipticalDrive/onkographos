# Frequency Domain Shear-Warp Volume Rendering

Also called: FDVR, Resampling in the Frequency Domain

## Overview
Frequency Domain Shear-Warp Volume Rendering is a domain-transform rendering technique that performs the shear transformation of the shear-warp factorization in the frequency domain using the shifting theorem [S1]. It allows for arbitrary, view-independent sampling distances along viewing rays via zero-padding interpolation, solving the view-dependent sampling artifacts inherent in standard shear-warp methods [S1]. Unlike standard shear-warp, which uses spatial domain shearing and fixed sampling distances, this method achieves high-quality reconstruction by exploiting the packing theorem in the frequency domain, avoiding the large spatial zero-padding required by spatial shear methods [S1].

## How it works
The method follows the shear-warp factorization (permutation, shearing, compositing, warping) but executes the shearing and resampling stages in the frequency domain [S1].

**Inputs and Outputs:**
*   **Input:** Volume dataset $V$ of size $N \times N \times N$ (cubiform, power of two), viewing vector $\vec{v}_{so}$, slice distance $d_k$, desired sampling distance $s'$ [S1].
*   **Output:** Rendered image with arbitrary sampling distance $s'$ along viewing rays [S1].

**Data Structures:**
*   **Volume:** 3D array of real numbers (spatial) or complex numbers (frequency domain) [S1].
*   **Frequency Domain:** 3D array of complex numbers [S1].

**Steps:**

1.  **Permutation:** Change the storage order of voxels in memory to maximize cache coherency, such that the $(i, j)$ plane is most perpendicular to the viewing direction [S1]. The volume starts in the standard object coordinate system, already permuted [S1].

2.  **3D Fourier Transform:** Compute the 3D Fourier transform of the permuted volume to reach the frequency domain representation [S1].

3.  **Calculate Pre-Resampling Sampling Distance ($s$):** Compute the sampling distance along the viewing rays before resampling using the viewing vector and slice distance [S1].
    *   Normalize the viewing vector $\vec{v}_{so} = (v_{so,i}, v_{so,j}, v_{so,k})$ in the $k$ direction:
        $$ \vec{v}'_{so} = \left( \frac{v_{so,i}}{v_{so,k}}, \frac{v_{so,j}}{v_{so,k}}, 1.0 \right) $$
    *   Calculate $s$:
        $$ s = d_k \sqrt{(v'_{so,i})^2 + (v'_{so,j})^2 + (v'_{so,k})^2} $$
        where $d_k$ is the distance between volume slices along the $k$ axis [S1].

4.  **Calculate Post-Resampling Slice Count ($K'$):** Determine the number of slices needed after resampling to achieve the desired sampling distance $s'$ using the ratio of desired to current sampling distance and the current slice count $K$ [S1].
    *   Calculate $K'$:
        $$ K' = \frac{s K}{s'} $$
    *   Round $K'$ to the closest integer $K'_{pad} \in \mathbb{N}$ [S1].
    *   Note: For $K'_{pad} > 50$, the deviation from the desired sampling distance $s'$ is below $\pm 1.0\%$ [S1].

5.  **Zero-Padding:** Append zeros in the frequency domain along the $k$ direction to increase the number of slices from $K$ to $K'_{pad}$, exploiting the packing theorem (zero-padding interpolation property) [S1]. This avoids the need for large spatial domain zero-padding, which causes periodicity errors in spatial shear methods [S1].

6.  **Inverse Fourier Transform in $k$:** Apply an inverse Fourier transform in the $k$ direction while keeping the $i$ and $j$ directions in the frequency domain to obtain sheared slices [S1]. This step effectively performs the shear transformation via the shifting theorem [S1].

7.  **Compositing:** Perform numeric integration along the viewing rays on the resampled slices. This stage uses the arbitrary sampling distance $s'$ independent of the viewing direction [S1].

8.  **Warping:** Transform the intermediate image of the compositing stage into the final image. The warping in this method remains similar to the standard shear-warp method [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def frequency_domain_shear_warp(volume, viewing_vector, d_k, s_prime, N):
    # Step 1: Permutation
    permuted_volume = permute_volume_for_cache_coherency(volume, viewing_vector)

    # Step 2: 3D Fourier Transform
    freq_volume = fft3(permuted_volume)

    # Step 3: Calculate Pre-Resampling Sampling Distance (s)
    vx, vy, vz = viewing_vector
    v_prime_i = vx / vz
    v_prime_j = vy / vz
    v_prime_k = 1.0
    s = d_k * math.sqrt(v_prime_i**2 + v_prime_j**2 + v_prime_k**2)

    # Step 4: Calculate Post-Resampling Slice Count (K')
    K = N
    K_prime_pad = round((s * K) / s_prime)

    # Step 5: Zero-Padding
    freq_volume_padded = [[[0.0 + 0.0j for _ in range(K_prime_pad)] for _ in range(N)] for _ in range(N)]
    for i in range(N):
        for j in range(N):
            for k in range(N):
                freq_volume_padded[i][j][k] = freq_volume[i][j][k]

    # Step 6: Inverse Fourier Transform in k
    sheared_slices_freq = ifft1d(freq_volume_padded, axis=2)

    # Step 7: Compositing
    image = compositing_rays(sheared_slices_freq, viewing_vector, s_prime, N)

    # Step 8: Warping
    final_image = warp_image(image, viewing_vector)

    return final_image

def permute_volume_for_cache_coherency(volume, viewing_vector):
    # Reorders memory layout so (i, j) planes are most perpendicular to viewing direction.
    return volume

def fft3(volume):
    # Standard 3D Discrete Fourier Transform.
    return volume

def ifft1d(data, axis=2):
    # Standard 1D Inverse Discrete Fourier Transform along specified axis.
    return data

def compositing_rays(sheared_slices_freq, viewing_vector, s_prime, N):
    # Numeric integration along viewing rays using arbitrary sampling distance s_prime.
    image = [[0.0 for _ in range(N)] for _ in range(N)]
    for y in range(N):
        for x in range(N):
            # Accumulate samples along the ray at spacing s_prime
            image[y][x] = 0.0
    return image

def warp_image(image, viewing_vector):
    # Transforms intermediate image to final image.
    return image
```

**Parameters:**
*   **Desired Sampling Distance ($s'$):** The target sampling distance along the viewing rays, independent of the view direction [S1].
*   **Slice Distance ($d_k$):** The distance between volume slices along the $k$ axis in the object coordinate system [S1].

**Pitfalls:**
*   If spatial domain zero-padding is too small in shear-based methods, data passes over the border and re-enters from the other side due to periodicity, an error amplified by consecutive shears. This method avoids this by not requiring large spatial domain zero-padding [S1].

## Subtopics

### Frequency Domain Zero-Padding for Resampling
A technique to reduce sample distance and improve high-frequency response in MR imaging by padding frequency domain data with zeros before inverse transformation [S2, unofficial]. Steps: 1. Acquire frequency domain data. 2. Pad with zeros to increase array size. 3. Inverse transform to spatial domain. 4. Re-sample with higher sampling frequency [S2, unofficial]. A zero-padding factor of two reduces the step edge location error by a factor of 8 to 10 of the pixel-size [S2, unofficial]. Pitfall: Cannot recover original data or use an ideal low-pass filter because phase information is lost due to the complex modulus operator in the reconstruction process [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** $6 \cdot N^3 \log_2 N$ for a cubiform dataset with edge length $N$ (power of two). This consists of one 3D FFT ($3 \cdot N^3 \log_2 N$), $N^2$ 1D IFFTs ($N^3 \log_2 N$), and $N^2$ 2D IFFTs ($N^3 \log_2 N$) [S1].
*   **Memory Complexity:** Lower than spatial shear methods like Li et al.'s, which require memory >5x higher due to large spatial domain zero-padding [S1].
*   **Performance:** Outperforms established algorithms in the quality of produced images [S1]. If the data is sampled above the Nyquist rate, the method is capable of perfect reconstruction of the original function [S1].
*   **Strengths:** Arbitrary, view-independent sampling distances; high reconstruction quality; avoids periodicity errors from spatial zero-padding [S1].
*   **Limitations:** Requires FFT computation; deviation from desired sampling distance is below $\pm 1.0\%$ only for $K'_{pad} > 50$ [S1].
*   **When to use:** When high-quality, view-independent sampling is required and computational resources allow for FFT operations [S1].

## Background
Originated from the work introducing a volume rendering technique conceptually based on the shear-warp factorization, performing shear transformation in the frequency domain [S1]. The method was designed to allow arbitrary sampling distances along viewing rays, independent from the view direction, and to provide high-quality gradient estimation using the derivative theorem of the Fourier transform [S1]. It addresses the drawbacks of standard shear-warp techniques where sampling distance is coarse ($\ge 1.0$) and view-dependent [S1].

## Sources
[S1] High-Quality Volume Rendering with Resampling in the Frequency Domain, https://doi.org/10.2312/vissym/eurovis05/085-092, fetched 2026-10-26
[S2] Iso-Surface Volume Rendering : speed and accuracy for medical applications, https://doi.org/10.3990/1.9789036513982, fetched 2026-10-26 (unofficial)
