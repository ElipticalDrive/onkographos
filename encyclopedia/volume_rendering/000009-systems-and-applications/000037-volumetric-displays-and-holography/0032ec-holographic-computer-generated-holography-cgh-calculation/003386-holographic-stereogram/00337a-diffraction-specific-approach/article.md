# Diffraction-Specific Approach

Also called: Hogel Vector Approach, Hogel-based CGH, Hogel-based holography, Holographic Stereogram (HS), Interference-Based Approach

## Overview
The Diffraction-Specific Approach is a method for computing holographic computer-generated holograms (CGH) by treating the hologram as a collection of independent, mutually incoherent sub-holograms called hogels [S1, S2]. Unlike the Interference-Based Approach, which simulates the physical optical interference of wavefronts from all object points across the entire hologram plane, this method works backwards from a 3D image or light field, approximating the local wavefront at each hogel location with a single plane wave [S1, S2]. This approach significantly increases computation speed and achieves bandwidth compression compared to interference-based methods, at the cost of reduced image sharpness and limited depth of field due to the lack of phase coherence between hogels [S1, S2].

## How it works
**Inputs:** A 3D scene representation (list of 3D points/primitives with color, lighting, shading, and occlusion) or a light field $L(\theta_x, \theta_y)$ defined at specific spatial locations [S1, S2].
**Outputs:** A holographic fringe pattern (bitmap of intensity values) or a compressed hogel-vector array [S1, S2].

**Data Structures:**
1.  **Hogel:** A discrete 2D region of the hologram plane, treated as an independent sub-hologram [S2].
2.  **Hogel Vector:** A spectral representation of the light field within a hogel, derived from orthographic projections [S1].
3.  **Basis Fringes:** Precomputed fringe patterns corresponding to specific plane wave angles, used during decoding [S1].

**Parameters:**
*   **Hogel Size ($n \times n$):** The spatial resolution of each hogel [S2]. Typical values are not explicitly fixed in the sources, but examples use $13 \times 13$ and $26 \times 26$ pixels [S2].
*   **Hologram Resolution ($m \times m$):** The total resolution of the hologram [S2].
*   **Compression Ratio (CR):** The ratio between the size of the full fringe and the size of the hogel-vector array [S1]. Typical values are 8:1, 16:1, and 32:1 [S1].

**Steps:**

1.  **Scene Preparation (Interference-Based Path):** Perform a 3D filling operation to generate a list of 3D points (or other primitives) including information about color, lighting, shading, and occlusion [S1].
2.  **Light Field Sampling / Orthographic Projection:** Render a series of orthographic projections, each corresponding to a spectral sample of the hogels [S1]. These projections provide a discrete sampling of space (pixels) and spectrum (projection direction) [S1]. Alternatively, if starting from a light field, identify the light field angles $L(\theta_x, \theta_y)$ at the center of each hogel $(x_0, y_0)$ [S2].
3.  **Hogel Vector Computation:** For each hogel at spatial location $(x_0, y_0)$, compute the 2D Fourier transform of the light field angles $L(\theta_x, \theta_y)$ to determine the plane wave coefficients [S2].
    *   The spatial frequency $u$ of a plane wave is calculated as:
        $$ u = \frac{\sin(\theta)}{\lambda} $$
        where $\theta$ is the propagation angle and $\lambda$ is the wavelength [S2].
    *   This Fourier transform effectively approximates the local wavefront of the point within the hogel with a single plane wave (a small grating with specific spatial frequency and orientation) that steers light toward the point [S2].
4.  **Hogel Vector Array Construction:** Convert the orthographic projections or Fourier coefficients into a hogel-vector array [S1]. Each element in the array represents the spectral content (plane wave coefficients) for a specific hogel [S1].
5.  **Decoding (Fringe Reconstruction):** Recover a usable fringe from the hogel-vector representation during a decoding step [S1].
    *   This involves computing the inner product between the array of hogel vectors and a set of precomputed "basis fringes" [S1].
    *   The basis fringes represent the diffraction pattern of a single plane wave component [S1].
    *   The final fringe is the superposition of the contributions from all hogels [S1, S2]. Note that because hogels are treated as mutually incoherent, their intensities are summed rather than their complex amplitudes [S2].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_2d_dft(light_field_angles, freqs_x, freqs_y):
    """Computes 2D DFT coefficients for given spatial frequencies."""
    coeffs = []
    for ux in freqs_x:
        for uy in freqs_y:
            coeff = 0.0 + 0.0j
            for theta_x, theta_y, intensity in light_field_angles:
                phase = -2.0 * math.pi * (ux * theta_x + uy * theta_y)
                coeff += intensity * complex(math.cos(phase), math.sin(phase))
            coeffs.append(coeff)
    return coeffs

def compute_diffraction_specific_hologram(scene_points, hogel_size, hologram_resolution, wavelength):
    num_hogels_x = hologram_resolution // hogel_size
    num_hogels_y = hologram_resolution // hogel_size
    fringe = [[0.0] * hologram_resolution for _ in range(hologram_resolution)]

    # Precompute basis fringes for discrete plane wave angles [S1]
    basis_fringes = []
    # Define discrete spatial frequencies corresponding to plane wave angles [S2]
    freq_steps = hogel_size // 2
    for i in range(-freq_steps, freq_steps + 1, 2):
        for j in range(-freq_steps, freq_steps + 1, 2):
            u_x = math.sin(math.radians(i)) / wavelength
            u_y = math.sin(math.radians(j)) / wavelength
            fringe_pattern = [[math.cos(2 * math.pi * (u_x * x + u_y * y)) for x in range(hogel_size)] for y in range(hogel_size)]
            basis_fringes.append(fringe_pattern)

    # Spectral sampling grid for DFT [S2]
    spectral_freqs_x = [math.sin(math.radians(a)) / wavelength for a in range(-90, 91, 10)]
    spectral_freqs_y = [math.sin(math.radians(a)) / wavelength for a in range(-90, 91, 10)]

    for y_hogel in range(num_hogels_y):
        for x_hogel in range(num_hogels_x):
            x0 = x_hogel * hogel_size + hogel_size / 2
            y0 = y_hogel * hogel_size + hogel_size / 2

            # Render orthographic projections for this hogel's spectral samples [S1]
            # Not given in the sources. Returns list of (theta_x, theta_y, intensity) for the hogel.
            light_field_angles = []

            # Compute hogel vector: 2D Fourier transform of light field angles [S2]
            hogel_vector = compute_2d_dft(light_field_angles, spectral_freqs_x, spectral_freqs_y)

            # Decode: inner product of hogel vector and basis fringes [S1]
            hogel_contribution = [[0.0] * hogel_size for _ in range(hogel_size)]
            for i, coeff in enumerate(hogel_vector):
                if i < len(basis_fringes):
                    for r in range(hogel_size):
                        for c in range(hogel_size):
                            hogel_contribution[r][c] += coeff.real * basis_fringes[i][r][c]

            # Incoherent sum of intensities across hogels [S2]
            for r in range(hogel_size):
                for c in range(hogel_size):
                    fringe[y_hogel * hogel_size + r][x_hogel * hogel_size + c] += abs(hogel_contribution[r][c]) ** 2
    return fringe
```

**Edge Cases and Pitfalls:**
*   **Spatio-Angular Resolution Tradeoff:** Increasing hogel size improves angular resolution (and depth of field) but decreases spatial resolution [S2].
*   **Phase Incoherence:** Hogels are treated as mutually incoherent (out of phase), leading to poor focusing capabilities and a focused point much larger than that of a Fresnel hologram [S2].
*   **Limited Numerical Aperture:** The effective numerical aperture is limited to the size of the individual hogel, not the entire hologram, resulting in poorer overall resolution compared to Fresnel holograms [S2].
*   **Blur:** The method introduces added blur. For Compression Ratios (CR) $\le$ 8:1, this blur is invisible to the Human Visual System (HVS) [S1]. For CR 16:1 or 32:1, good images are achieved with acceptable degradation [S1].

## Subtopics

### Holographic Bandwidth Compression
A technique within the diffraction-specific approach to increase fringe computation speed and reduce data volume [S1]. It includes spatial subsampling, nonuniform sampling, and standard video compression algorithms [S1]. Nonuniformly sampled fringes provide lossless bandwidth compression, whereas standard MPEG algorithms can be used for encoding/decoding computed fringes [S1]. This approach can increase fringe computation speed by 3000 times for the same hardware implementation [S1].

### Hogel-Vector Bandwidth Compression
A specific implementation of bandwidth compression where the fringe is subsampled spatially into hogels and spectrally into hogel vectors [S1]. It uses standard 3D computer graphics rendering (orthographic projections) to generate the data [S1]. Decoding is performed rapidly by exploiting texture mapping functions and accumulation buffers to compute the inner product between hogel vectors and precomputed basis fringes [S1]. This method achieved a computation time of 0.9 seconds for 6-MB fringes with CR=32:1 using a Silicon Graphics RealityEngine2 (RE2) [S1].

## Operating characteristics
**Time Complexity:** The algorithm has a complexity of $O(m^2 \log n)$, where $n$ is the hogel size and $m$ is the hologram resolution [S2]. This is significantly faster than the interference-based approach, which requires billions of computational steps for small images due to the summation of complex wavefronts at millions of fringe samples [S1].

**Memory Complexity:** The memory requirement is proportional to the size of the hogel-vector array, which is smaller than the full fringe size by the Compression Ratio (CR) [S1].

**Measured Performance:**
*   Using specialized hardware (DSP card or graphics subsystem with texture mapping), computation times of about one second were achieved for 6-MB fringes [S1].
*   Specifically, 0.9 seconds for 6-MB fringes with CR=32:1 on a Silicon Graphics RealityEngine2 (RE2) [S1].
*   Holographic bandwidth compression increases fringe computation speed by 3000 times compared to baseline hardware implementations [S1].

**Strengths:**
*   High computation speed suitable for interactive holographic displays [S1].
*   Bandwidth compression reduces data volume and transmission requirements [S1].
*   Blur can be matched to the acuity of the human visual system (HVS) by choosing appropriate CR and sampling parameters [S1].

**Limitations:**
*   Poor focusing capabilities due to phase incoherence between hogels [S2].
*   Limited depth of field compared to Fresnel holograms [S2].
*   Lower overall resolution because the effective numerical aperture is limited to the hogel size [S2].
*   Loss of image sharpness (added blur) as CR increases [S1].

**When to Use:**
*   When interactive frame rates are required for holographic displays [S1].
*   When bandwidth is a constraint and some loss of sharpness is acceptable [S1].
*   When the scene is viewed by the human eye, allowing blur to be masked by HVS acuity [S1].

**When Not to Use:**
*   When high-resolution, precise focusing is required (e.g., scientific visualization, medical imaging) [S2].
*   When phase coherence across the entire hologram is necessary for accurate wavefront reconstruction [S2].

## Background
The Diffraction-Specific Approach was first proposed for computer-generated holography by Yatagai in 1976 [S2]. The first optically recorded Holographic Stereogram (HS) was created in 1967 by Benton [S2]. The approach breaks from the traditional simulation of optical holographic interference by working backwards from the 3D image, treating the fringe as subsampled spatially into hogels and spectrally into hogel vectors [S1]. It was developed to address the immense computational cost of interference-based methods, which require expensive floating-point calculations involving trigonometric functions and square roots, often necessitating supercomputers for simple images [S1]. The method leverages standard 3D computer graphics rendering techniques and specialized hardware (such as DSPs and graphics accelerators) to achieve interactive performance [S1]. It is a core component of Holographic Stereograms, which are composed of a series of discrete 2D perspective views [S1].

## Sources
[S1] Interactive three-dimensional holographic displays, https://doi.org/10.1145/271283.271312, fetched 2026-11-05
[S2] Holographic near-eye displays based on overlap-add stereograms, https://doi.org/10.1145/3355089.3356517, fetched 2026-11-01
