# 3D Gaussian Smoothing

Also called: 3D Gaussian filter, 9-tap Gaussian smoothing, 9-tap filter algorithm, Gaussian Smoothing, N-tap Gaussian kernel, Tap-filter algorithm, binomial filter

## Overview
3D Gaussian Smoothing is a voxelization post-processing technique that convolves a spectral cube with a 3D Gaussian distribution to reduce noise and provide smoother transitions than box filters [S1]. It is distinguished from its parent, the [Separable 3D Gaussian Filter](8956-separable-3d-gaussian-filter.md), by its specific implementation using a binomial approximation via bilinear texture sampling to minimize texture fetches [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D spectral cube (texture), the current voxel location `loc`, the original voxel value `oVal` (before convolution), the cube resolution `resolution` (dimensions), and a `direction` vector/matrix defining the axis of lookup [S1].
*   **Output:** The smoothed value `val` (RGBA) [S1].

**Data Structures:**
The method operates on standard 3D array indices and floating-point offsets. The kernel coefficients are precomputed constants derived from the binomial series [S1].

**Mathematical Foundation:**
The continuous Gaussian distribution is defined as [S1]:
$$G(x, y, z) = A \exp \left( - \left( \frac{(x-x_0)^2}{2\sigma_x^2} + \frac{(y-y_0)^2}{2\sigma_y^2} + \frac{(z-z_0)^2}{2\sigma_z^2} \right) \right)$$
where $\sigma_i$ is linked to the Full Width at Half Maximum (FWHM) [S1]:
$$FWHM_i = 2\sqrt{\ln(2)}\sigma_i$$
*(Note: Source [S1] also lists $FWHM_i = 2\sqrt{2\ln(2)}\sigma_i$ [S1]).*

To approximate this efficiently, the method uses a discrete binomial filter obtained by cascaded convolution of a kernel $[1, 1]$ [S1]. The coefficients for the $n$-th filter in the series, $b_n(m)$, are defined by [S1]:
$$b_n(m) = [1, 1]^{*n}$$
where $*n$ denotes $n$ autoconvolutions. These coefficients correspond to the binomial series and can be precomputed using Pascal's triangle [S1]. Common isotropic kernel sizes are 5-tap ($b_4$), 9-tap ($b_8$), and 13-tap ($b_{12}$) [S1].

**Algorithm (9-tap case):**
The 9-tap filter is implemented as a fragment shader kernel that leverages bilinear texture filtering to fetch two voxels at once by sampling at non-center positions, reducing the total number of texture fetches [S1]. The number of texture fetches for an N-tap kernel is $3 \times \frac{N-1}{2} + 1$ [S1]. To obtain the full 3D kernel, this 1D pass is applied successively along each data axis [S1].

For the 9-tap filter, the specific coefficients and offsets are [S1]:
*   `coef0` = 0.2270270270
*   `coef1` = 0.3162162162
*   `coef2` = 0.0702702703
*   `off1` = $\vec{3}(1/3.846153846) \times \text{direction}$
*   `off2` = $\vec{3}(3/2.307692308) \times \text{direction}$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def smooth_9tap(cube, oVal, loc, resolution, direction):
    """
    Performs a 1D pass of 9-tap Gaussian smoothing along a specified direction.
    To obtain the full 3D kernel, this function must be applied successively on each axis [S1].
    """
    # Initialize accumulator [S1]
    val = (0.0, 0.0, 0.0, 0.0)
    
    # Precomputed constants for 9-tap binomial filter [S1]
    coef0 = 0.2270270270
    coef1 = 0.3162162162
    coef2 = 0.0702702703
    
    # Calculate offsets in voxel units [S1]
    off1 = (1.0 / 3.846153846) * direction
    off2 = (3.0 / 2.307692308) * direction
    
    # Step 1: Add center contribution [S1]
    val = val + oVal * coef0
    
    # Step 2: Add contributions from off1 positions [S1]
    # Bilinear texture fetch at normalized coordinates (loc + off1) / resolution
    tempVal = texture_fetch_bilinear(cube, (loc + off1) / resolution)
    val = val + tempVal * coef1
    
    tempVal = texture_fetch_bilinear(cube, (loc - off1) / resolution)
    val = val + tempVal * coef1
    
    # Step 3: Add contributions from off2 positions [S1]
    tempVal = texture_fetch_bilinear(cube, (loc + off2) / resolution)
    val = val + tempVal * coef2
    
    tempVal = texture_fetch_bilinear(cube, (loc - off2) / resolution)
    val = val + tempVal * coef2
    
    return val

def texture_fetch_bilinear(cube, coord):
    """Performs bilinear interpolation on the 3D texture at normalized coordinates [0,1] [S1]."""
    # Standard bilinear sampling implementation [G]
    pass
```

**Edge Cases and Pitfalls:**
*   **Boundary Conditions:** The source does not specify boundary handling (e.g., clamping, wrapping, or reflection) for lookups outside the cube bounds [S1]. Implementers must define this behavior [G].
*   **Precision:** The coefficients are given to high precision; standard floating-point precision is assumed sufficient [S1].
*   **Anisotropy:** The source notes that while isotropic kernels are considered for simplicity, anisotropic kernels could use a similar solution [S1].

## Operating characteristics
*   **Complexity:** The tap-filter algorithm has a complexity of $O(N)$, where $N$ is the number of lookups [S1]. In conjunction with ray-tracing, the total algorithm complexity becomes $O(NMD)$, where $M$ is the number of voxels visited by a ray, $N$ is the number of lookups, and $D$ is the dimensionality of the convolution kernel [S1].
*   **Texture Fetches:** For an N-tap 3D Gaussian kernel, the number of texture fetches per step is $3 \times \frac{N-1}{2} + 1$ [S1].
*   **Performance:** Kernel size (e.g., 9-tap) affects rendering speed, but because $M$ and $D$ are small in typical implementations, the slowdown is minor and manageable by modern graphics hardware [S1]. Benchmarks indicate that without smoothing, median frame rates on some GPUs drop to ~2 fps, while adding smoothing introduces only a minor slowdown [S1].
*   **Strengths:** Provides smoother transitions than box filters and effectively denoises spectral cubes, particularly when rays traverse the cube at an angle [S1].
*   **Limitations:** The smoothing effect is purely spatial, relying on coordinate proximity rather than intensity values for weighting [S1].

## Background
The method is described in the context of real-time colouring and filtering of astronomical spectral cubes using graphics shaders [S1]. It builds on the work of Crowley et al. (2002) regarding cascaded convolution of $[1,1]$ kernels and Daniel Rákos's blog post on efficient Gaussian blur with linear sampling, which proposed using bilinear texture filtering to reduce fetch counts [S1]. It is used in radio astronomy visualization (e.g., Antennae cube) to improve the visual quality of Maximum Intensity Projection (MIP) and Average Intensity Volume Projection (AVIP) renderings [S1].

## Sources

[S1] Real-time colouring and filtering with graphics shaders, https://doi.org/10.1093/mnras/stx1676, fetched 2026-10-26
