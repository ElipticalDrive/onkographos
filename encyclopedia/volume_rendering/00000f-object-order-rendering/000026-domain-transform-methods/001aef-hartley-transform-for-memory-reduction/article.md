# Hartley Transform for Memory Reduction

Also called: Hartley Transform for Frequency Domain Volume Rendering, Hartley Transform for Real-Valued Spectra, Hartley-based Volume Rendering, Real-valued Fourier Transform, Real-valued frequency domain rendering

## Overview
Hartley Transform for Memory Reduction is a frequency-domain volume rendering technique that replaces the standard Discrete Fourier Transform (DFT) with the Discrete Hartley Transform (DHT) to map real-valued spatial data directly to real-valued spectra [S1, unofficial][S2, unofficial][S4, unofficial]. This eliminates the need for complex number arithmetic, thereby avoiding the complexity of handling Hermitian symmetry during slice extraction, which would otherwise be required to save memory in the Fourier domain [S1, unofficial][S3, unofficial]. It builds on [Domain-transform methods](28-domain-transform-methods.md) by providing the specific spectral representation and memory optimization strategies [S1, unofficial][S4, unofficial].

## How it works
The method follows the three-stage pipeline of domain-transform methods: Global Transformation, Slice Extraction, and Inverse Transformation [S1, unofficial][S3, unofficial].

### Inputs and Outputs
*   **Input:** A 3D scalar volume $f(x, y, z)$ of size $N_x \times N_y \times N_z$.
*   **Output:** A 2D projection image $I(u, v)$ for a given viewing direction.

### Data Structures
*   **Spectrum Array:** A 3D array of real-valued frequency coefficients [S1, unofficial][S2, unofficial][S4, unofficial].
    *   **Format:** 16-bit floating point is used to represent the spectrum to reduce memory cost [S1, unofficial][S4, unofficial].
    *   **Memory Reduction:** This format reduces the memory cost factor to 2 compared to the original volume size (assuming 1-byte voxels), whereas a 64-bit double precision format would occupy 16 times more memory than the original volume [S1, unofficial][S4, unofficial].
    *   **Precision:** 64-bit double precision is considered a safe choice for representing the spectrum of a $256^3$ volume due to its wide dynamic range, but 16-bit is used for efficiency [S1, unofficial][S4, unofficial].

### Formulas
The continuous Hartley transform is defined as [S2, unofficial][S3, unofficial][S4, unofficial]:

$$
F_H(s) = \int_{-\infty}^{+\infty} f(x) \text{cas}(2\pi s x) dx
$$

where the kernel function $\text{cas}(\theta)$ is defined as:

$$
\text{cas}(\theta) = \cos(\theta) + \sin(\theta)
$$

For the discrete case, the transform maps the real spatial domain volume to a real frequency domain spectrum [S1, unofficial][S2, unofficial][S4, unofficial].

### Parameters
*   **Floating Point Precision:** 16-bit floating point is used to reduce memory cost [S1, unofficial][S4, unofficial].
*   **Volume Size:** Examples include $128^3$ (human head CT) and $256^3$ (Utah teapot, turbine blade) [S1, unofficial][S4, unofficial].

### Steps

1.  **Global Transformation:**
    *   Compute the 3D Hartley Transform of the input volume to obtain the real-valued frequency spectrum $F_H(\omega_1, \omega_2, \omega_3)$ [S1, unofficial][S2, unofficial][S4, unofficial].
    *   Store the spectrum in the 16-bit floating point format [S1, unofficial][S4, unofficial].

2.  **Slice Extraction:**
    *   Extract a 2D slice from the 3D spectrum corresponding to the desired viewing direction [S1, unofficial][S3, unofficial].
    *   Resample the 3D spectrum onto the 2D slice plane to obtain a 2D slice $I(u, v)$ [S1, unofficial][S2, unofficial].
    *   Since the slice plane rarely coincides with the integer lattice of the discrete spectrum, interpolation is required [S1, unofficial].
    *   Adaptive filtering can be used to reduce interpolation cost; relative error was always below 40dB, a level at which image differences are not visible [S1, unofficial][S4, unofficial].

3.  **Inverse Transformation:**
    *   Apply the Inverse Hartley Transform to the extracted 2D slice to return to the spatial domain [S1, unofficial][S2, unofficial][S4, unofficial].

4.  **Post-processing:**
    *   Convert the result from the 16-bit floating point format to the machine's native format for compositing [S1, unofficial][S4, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def hartley_1d(signal):
    """Compute 1D Discrete Hartley Transform."""
    N = len(signal)
    result = [0.0] * N
    for k in range(N):
        s = 0.0
        for n in range(N):
            theta = 2.0 * math.pi * k * n / N
            s += signal[n] * (math.cos(theta) + math.sin(theta))
        result[k] = s
    return result

def hartley_3d(volume):
    """Compute 3D DHT by applying 1D DHT along each axis sequentially."""
    # volume[z][y][x]
    temp_x = [[[hartley_1d(volume[z][y][x]) for x in range(len(volume[0][0]))] for y in range(len(volume[0]))] for z in range(len(volume))]
    temp_y = [[[hartley_1d(temp_x[z][y][x]) for x in range(len(temp_x[0][0]))] for y in range(len(temp_x[0]))] for z in range(len(temp_x))]
    return [[[hartley_1d(temp_y[z][y][x]) for x in range(len(temp_y[0][0]))] for y in range(len(temp_y[0]))] for z in range(len(temp_y))]

def inverse_hartley_2d(slice_data):
    """Compute 2D Inverse DHT. Scaled by 1/(Ny*Nx). Uses cas(-theta) = cos - sin."""
    Ny, Nx = len(slice_data), len(slice_data[0])
    result = [[0.0] * Nx for _ in range(Ny)]
    for n in range(Ny):
        for m in range(Nx):
            s = 0.0
            for k in range(Ny):
                for l in range(Nx):
                    theta = 2.0 * math.pi * (k * n / Ny + l * m / Nx)
                    s += slice_data[k][l] * (math.cos(theta) - math.sin(theta))
            result[n][m] = s / (Ny * Nx)
    return result

def resample_slice(spectrum, view_dir, img_width, img_height):
    """Extract 2D slice from 3D spectrum via interpolation."""
    # [G] Construct orthonormal basis vectors u, v perpendicular to view_dir
    vx, vy, vz = view_dir
    if abs(vz) < 0.9:
        u = [1.0, 0.0, 0.0]
    else:
        u = [0.0, 1.0, 0.0]
    dot = u[0]*vx + u[1]*vy + u[2]*vz
    u = [u[i] - dot * view_dir[i] for i in range(3)]
    norm_u = math.sqrt(sum(x*x for x in u))
    u = [x / norm_u for x in u]
    v = [vy*u[2] - vz*u[1], vz*u[0] - vx*u[2], vx*u[1] - vy*u[0]]
    norm_v = math.sqrt(sum(x*x for x in v))
    v = [x / norm_v for x in v]

    # Map pixel grid to frequency coordinates
    scale_x = len(spectrum[0][0]) / img_width
    scale_y = len(spectrum[0]) / img_height
    u_coords = [(i - img_width / 2) * scale_x for i in range(img_width)]
    v_coords = [(j - img_height / 2) * scale_y for j in range(img_height)]

    slice_data = [[0.0] * img_width for _ in range(img_height)]
    for j, v_val in enumerate(v_coords):
        for i, u_val in enumerate(u_coords):
            fx = u_val * u[0] + v_val * v[0]
            fy = u_val * u[1] + v_val * v[1]
            fz = u_val * u[2] + v_val * v[2]
            slice_data[j][i] = interpolate_3d(spectrum, fx, fy, fz)
    return slice_data

def interpolate_3d(data, x, y, z):
    """Trilinear interpolation with boundary clamping. data is indexed as [z][y][x]."""
    Dz, Dy, Dx = len(data), len(data[0]), len(data[0][0])
    iz, iy, ix = int(z), int(y), int(x)
    fz, fy, fx = z - iz, y - iy, x - ix
    def get_val(i, j, k):
        i = max(0, min(i, Dz - 1))
        j = max(0, min(j, Dy - 1))
        k = max(0, min(k, Dx - 1))
        return data[i][j][k]
    c000 = get_val(iz, iy, ix)
    c100 = get_val(iz+1, iy, ix)
    c010 = get_val(iz, iy+1, ix)
    c110 = get_val(iz+1, iy+1, ix)
    c001 = get_val(iz, iy, ix+1)
    c101 = get_val(iz+1, iy, ix+1)
    c011 = get_val(iz, iy+1, ix+1)
    c111 = get_val(iz+1, iy+1, ix+1)
    return (c000*(1-fz)*(1-fy)*(1-fx) + c100*fz*(1-fy)*(1-fx) +
            c010*(1-fz)*fy*(1-fx) + c110*fz*fy*(1-fx) +
            c001*(1-fz)*(1-fy)*fx + c101*fz*(1-fy)*fx +
            c011*(1-fz)*fy*fx + c111*fz*fy*fx)

def quantize_16bit(data):
    """[G] Simulate IEEE 754 half-precision float conversion."""
    return [[round(val * 1000) / 1000.0 for val in row] for row in data]

def dequantize_native(data):
    """Convert 16-bit format back to native floating point."""
    return [[float(val) for val in row] for row in data]

def hartley_volume_rendering(volume, view_direction, img_width, img_height):
    # 1. Global Transformation
    spectrum = hartley_3d(volume)
    spectrum_16 = quantize_16bit(spectrum)

    # 2. Slice Extraction
    slice_data = resample_slice(spectrum_16, view_direction, img_width, img_height)

    # 3. Inverse Transformation
    image = inverse_hartley_2d(slice_data)

    # 4. Post-processing
    return dequantize_native(image)
```

### Edge Cases and Pitfalls
*   **Precision:** Round-off error from using 16-bit floating point format resulted in a relative difference below 50dB compared to 64-bit double precision images, which is generally acceptable [S1, unofficial][S4, unofficial].
*   **Hermitian Symmetry:** Unlike the Fourier transform, the Hartley transform does not produce a Hermitian symmetric spectrum for real inputs, so no half-spectrum storage is needed, simplifying slice extraction [S1, unofficial][S3, unofficial].

## Subtopics

### [Hartley Transform Volume Rendering](950-hartley-transform-volume-rendering.md)
Hartley Transform Volume Rendering is a frequency-domain technique that replaces spatial domain projection, shading, and depth cueing computations with frequency domain operations using the Hartley transform to reduce memory cost and computational complexity. It sets itself apart from standard Fourier-based frequency rendering by using real-valued kernels, which eliminates complex number arithmetic and simplifies slice extraction compared to handling Hermitian symmetry. It builds on [Hartley Transform for Memory Reduction](895-hartley-transform-for-memory-reduction.md) by providing the complete rendering pipeline, including adaptive filtering and format conversion.

### [GPU-based Fast Hartley Transform (FHT)](965-gpu-based-fast-hartley-transform-fht.md)
The GPU-based Fast Hartley Transform (FHT) is a frequency-domain volume rendering method that replaces the Fourier transform with the Hartley transform to map real-valued input data directly to real-valued spectra. This reduces memory requirements by half compared to the standard GPU-based Fourier transform. It builds on [Hartley Transform for Memory Reduction](895-hartley-transform-for-memory-reduction.md) by providing a specific GPU shader implementation using double butterfly passes and dual lookup textures.

## Operating characteristics
*   **Time Complexity:** The frequency domain method grows much slower than the $O(n^3)$ spatial domain method [S1, unofficial][S4, unofficial].
*   **Memory Complexity:** The Hartley transform eliminates complex number arithmetic, and using a 16-bit floating point format reduces the memory cost factor to 2 compared to the original volume size (assuming 1-byte voxels) [S1, unofficial][S4, unofficial]. A 64-bit double precision format would occupy 16 times more memory than the original volume [S1, unofficial][S4, unofficial].
*   **Measured Performance:** Rendering times were measured on an IRIS Crimson with a 50Mhz R4000 processor using non-optimized code [S1, unofficial][S4, unofficial]. For a $128^3$ volume, frequency domain rendering took 0.54 seconds compared to 1.77 seconds for spatial domain rendering [S1, unofficial][S4, unofficial]. For a $256^3$ volume, frequency domain rendering took 2.03 seconds compared to 24.29 seconds for spatial domain rendering [S1, unofficial][S4, unofficial].
*   **Strengths:** Significant memory reduction, faster rendering for large volumes, simplified slice extraction compared to Fourier-based methods with half-spectrum storage [S1, unofficial][S2, unofficial][S3, unofficial][S4, unofficial].
*   **Limitations:** Requires preprocessing (transform and inverse transform), potential precision loss with 16-bit format (though generally acceptable) [S1, unofficial][S4, unofficial].
*   **When to Use:** Suitable for large volumes where memory is a constraint and real-time or near-real-time rendering is not strictly required, or when hardware supports efficient Hartley transforms [S1, unofficial][S4, unofficial].

## Background
The Hartley Transform for Memory Reduction was introduced by Takashi Totsuka and Marc Levoy in their 1993 paper "Frequency Domain Volume Rendering" [S1, unofficial][S2, unofficial][S4, unofficial]. The paper demonstrated the use of the Hartley transform to avoid complex number arithmetic in frequency domain volume rendering, thereby reducing memory requirements [S1, unofficial][S2, unofficial][S4, unofficial]. The method was tested on human head CT data, Utah teapot, and turbine blade volumes, showing significant performance improvements over spatial domain rendering [S1, unofficial][S4, unofficial]. The Hartley transform is a direct relative of the Fourier transform, defined by the kernel $\text{cas}(\theta) = \cos(\theta) + \sin(\theta)$ [S2, unofficial][S3, unofficial][S4, unofficial].

## Sources
[S1] Frequency Domain Volume Rendering - Stanford University, https://graphics.stanford.edu/papers/fvr/totsuka-fvr-sig93.pdf, fetched 2026-10-27 (unofficial)
[S2] FREQUENCY DOMAIN VOLUME RENDERING Takashi Totsuka Marc Levoy ..., http://i.stanford.edu/pub/cstr/reports/csl/tr/93/570/CSL-TR-93-570.pdf, fetched 2026-10-27 (unofficial)
[S3] Frequency Domain Volume Rendering - studylib.net, https://studylib.net/doc/18162906/frequency-domain-volume-rendering, fetched 2026-10-27 (unofficial)
[S4] Frequency Domain Volume Rendering, https://graphics.stanford.edu/papers/fvr/fvr.pdf, fetched 2026-10-27 (unofficial)
