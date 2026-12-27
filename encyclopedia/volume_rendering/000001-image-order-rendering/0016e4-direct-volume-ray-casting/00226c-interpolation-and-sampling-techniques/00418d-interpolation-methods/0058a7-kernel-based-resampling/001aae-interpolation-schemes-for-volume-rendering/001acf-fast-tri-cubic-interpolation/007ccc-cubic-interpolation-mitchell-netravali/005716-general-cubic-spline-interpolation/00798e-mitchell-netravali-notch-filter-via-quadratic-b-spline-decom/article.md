# Mitchell-Netravali Notch Filter via Quadratic B-Spline Decomposition

Also called: Fast Mitchell-Netravali, Mitchell-Netravali Notch Filtering

## Overview
This method provides an efficient evaluation of the Mitchell-Netravali notch filter kernel by decomposing it into a discrete pre-filtering step followed by a quadratic B-spline convolution [S1]. It solves the problem of expensive cubic interpolation in volume rendering by reusing the fast, 8-sample triquadratic evaluation scheme [S1]. Unlike standard cubic interpolation which requires more complex weights or samples, this approach allows the use of the same fast evaluation scheme as the triquadratic B-spline, while maintaining the antialiasing properties of the notch filter [S1]. It builds on [General Cubic Spline Interpolation](15870-general-cubic-spline-interpolation.md).

## How it works
**Inputs:** Original volume data $f_k$ (discrete samples) [S1].
**Outputs:** Reconstructed function value $f_{\text{notch}}(x)$ and its analytic derivatives at arbitrary position $x$ [S1].

**Data Structures:**
1.  **Original Volume:** 3D grid of scalar values $f_{i,j,k}$ [S1].
2.  **Precalculated Volume:** 3D grid of scalar values $a_{i,j,k}$ [S1]. Each voxel is the average of 8 neighboring voxels from the original volume [S1]. In 1D, $a_k = (f_k + f_{k+1})/2$ [S1]. In 3D, this is the tensor product extension of the 1D average [S1].

**Kernel Definitions:**
The Mitchell-Netravali notch filter kernel $\varphi_{\text{notch}}(x)$ corresponds to BC-spline parameters $B=3/2, C=-1/4$ [S1]. It is defined as:
$$
\varphi_{\text{notch}}(x) = \frac{1}{4} \begin{cases} -|x|^2 + 2 & \text{if } |x| \le 1 \\ |x|^2 - 4|x| + 4 & \text{if } 1 < |x| \le 2 \\ 0 & \text{otherwise} \end{cases}
$$
This kernel has a frequency response of zero at the Nyquist frequency [S1].

The decomposition relies on the quadratic B-spline kernel $\varphi_{\text{quad}}(x)$:
$$
\varphi_{\text{quad}}(x) = \frac{1}{8} \begin{cases} -8|x|^2 + 6 & \text{if } |x| \le \frac{1}{2} \\ 4|x|^2 - 12|x| + 9 & \text{if } \frac{1}{2} < |x| \le \frac{3}{2} \\ 0 & \text{otherwise} \end{cases}
$$
And the discrete filter $p(x)$:
$$
p(x) = \frac{1}{2} \left[ \delta\left(x - \frac{1}{2}\right) + \delta\left(x + \frac{1}{2}\right) \right]
$$
Such that $\varphi_{\text{notch}}(x) = (p * \varphi_{\text{quad}})(x)$ [S1].

**Steps:**
1.  **Preprocessing (Offline):** Create the precalculated volume [S1]. For each voxel in the precalculated volume, compute the average of the 8 neighboring voxels from the original volume [S1]. This implements the discrete filter $p$ [S1].
2.  **Runtime Evaluation:** To evaluate $f_{\text{notch}}(x)$ at position $x$:
    *   Compute grid indices and fractional offsets for trilinear sampling on the precalculated volume [S1].
    *   Fetch 8 samples from the precalculated volume [S1].
    *   Compute the weighted sum using the quadratic B-spline basis functions [S1]. The result is $f_{\text{notch}}(x) = \sum_k a_k \Phi_{\text{quad}}(x - \frac{1}{2} - k)$ [S1].
    *   The analytic partial derivatives are provided for free by the same evaluation scheme, as the derivative of the quadratic B-spline is computed alongside the function value [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def evaluate_mitchell_netravali_notch(x, y, z, precalculated_volume):
    """
    Evaluates the Mitchell-Netravali notch filter at (x, y, z)
    using the precalculated volume via quadratic B-spline interpolation.
    """
    # 1. Determine grid indices and fractional offsets.
    # j = floor(x + 0.5) ensures beta in [-0.5, 0.5]
    ix = int(x + 0.5)
    iy = int(y + 0.5)
    iz = int(z + 0.5)
    fx = x - ix
    fy = y - iy
    fz = z - iz

    # 2. Fetch 8 samples from the precalculated volume.
    # Indices range from [ix-1, ix+1] in each dimension.
    v000 = precalculated_volume[ix-1, iy-1, iz-1]
    v100 = precalculated_volume[ix, iy-1, iz-1]
    v010 = precalculated_volume[ix-1, iy, iz-1]
    v110 = precalculated_volume[ix, iy, iz-1]
    v001 = precalculated_volume[ix-1, iy-1, iz]
    v101 = precalculated_volume[ix, iy-1, iz]
    v011 = precalculated_volume[ix-1, iy, iz]
    v111 = precalculated_volume[ix, iy, iz]

    # 3. Compute 1D quadratic B-spline weights for each axis.
    # w_{-1}(beta) for ix-1: (2*beta - 1)^2 / 8
    # w_0(beta)    for ix:   (-8*beta^2 + 6) / 8
    # w_1(beta)    for ix+1: (2*beta + 1)^2 / 8
    wx = [(2*fx - 1)**2 / 8.0, (-8*fx**2 + 6) / 8.0, (2*fx + 1)**2 / 8.0]
    wy = [(2*fy - 1)**2 / 8.0, (-8*fy**2 + 6) / 8.0, (2*fy + 1)**2 / 8.0]
    wz = [(2*fz - 1)**2 / 8.0, (-8*fz**2 + 6) / 8.0, (2*fz + 1)**2 / 8.0]

    # 4. Compute value using tensor product of weights.
    value = (wx[0]*wy[0]*wz[0]*v000 + wx[1]*wy[0]*wz[0]*v100 +
             wx[0]*wy[1]*wz[0]*v010 + wx[1]*wy[1]*wz[0]*v110 +
             wx[0]*wy[0]*wz[1]*v001 + wx[1]*wy[0]*wz[1]*v101 +
             wx[0]*wy[1]*wz[1]*v011 + wx[1]*wy[1]*wz[1]*v111)

    # 5. Compute analytic derivatives.
    # Derivatives of 1D weights: w_{-1}' = (2*beta-1)/2, w_0' = -2*beta, w_1' = (2*beta+1)/2
    dwx = [(2*fx - 1) / 2.0, -2*fx, (2*fx + 1) / 2.0]
    dwy = [(2*fy - 1) / 2.0, -2*fy, (2*fy + 1) / 2.0]
    dwz = [(2*fz - 1) / 2.0, -2*fz, (2*fz + 1) / 2.0]

    # Gradient is computed via tensor product derivative rules.
    dx = (dwx[0]*wy[0]*wz[0]*v000 + dwx[1]*wy[0]*wz[0]*v100 +
          dwx[0]*wy[1]*wz[0]*v010 + dwx[1]*wy[1]*wz[0]*v110 +
          dwx[0]*wy[0]*wz[1]*v001 + dwx[1]*wy[0]*wz[1]*v101 +
          dwx[0]*wy[1]*wz[1]*v011 + dwx[1]*wy[1]*wz[1]*v111)
    dy = (wx[0]*dwy[0]*wz[0]*v000 + wx[1]*dwy[0]*wz[0]*v100 +
          wx[0]*dwy[1]*wz[0]*v010 + wx[1]*dwy[1]*wz[0]*v110 +
          wx[0]*dwy[0]*wz[1]*v001 + wx[1]*dwy[0]*wz[1]*v101 +
          wx[0]*dwy[1]*wz[1]*v011 + wx[1]*dwy[1]*wz[1]*v111)
    dz = (wx[0]*wy[0]*dwz[0]*v000 + wx[1]*wy[0]*dwz[0]*v100 +
          wx[0]*wy[1]*dwz[0]*v010 + wx[1]*wy[1]*dwz[0]*v110 +
          wx[0]*wy[0]*dwz[1]*v001 + wx[1]*wy[0]*dwz[1]*v101 +
          wx[0]*wy[1]*dwz[1]*v011 + wx[1]*wy[1]*dwz[1]*v111)

    return value, (dx, dy, dz)
```

**Parameters:**
*   **Prefiltering:** The discrete prefilter $p$ averages 8 neighbors. No free parameters [S1].
*   **Quadratic B-Spline:** Fixed kernel definition [S1].

**Edge Cases and Pitfalls:**
*   **Oversmoothing:** Without the proposed discrete deconvolution prefilter, triquadratic Mitchell-Netravali notch filtering suffers from severe oversmoothing that removes high-frequency details [S1].
*   **Boundary Conditions:** The preprocessing step assumes a periodic extension or requires specific boundary handling to maintain the number of discrete samples [S1].

## Subtopics

### Prefiltered Triquadratic Mitchell-Netravali Notch Filtering
A volume resampling technique that combines the decomposition with a discrete deconvolution prefilter to make the reconstruction quasi-interpolating of order three [S1]. It uses a derived deconvolution prefilter to optimally exploit the approximation power of the Mitchell-Netravali notch filter, reducing oversmoothing while maintaining antialiasing properties [S1]. Compared to the standard B-spline variant, this technique is recommended when the primary goal is suppressing annoying staircase artifacts while still preserving high-frequency details [S1]. Rendering performance was measured at 6.74 fps on a CT scan of a carp using semitransparent volume rendering [S1].

## Operating characteristics
*   **Time Complexity:** Equivalent to triquadratic B-spline interpolation, requiring 8 trilinear texture fetches per sample [S1].
*   **Memory Complexity:** Requires storing an additional precalculated volume of the same size as the original volume [S1].
*   **Measured Performance:** On a CT scan of a carp, prefiltered Mitchell-Netravali notch filtering achieved 6.74 fps, comparable to triquadratic B-spline (6.69 fps) and faster than trilinear with central differences (7.14 fps) or nonseparable Catmull-Rom (7.17 fps) in the tested environment [S1].
*   **Strengths:** Provides analytic derivatives for free, suitable for semitransparent volume rendering; maintains antialiasing properties of the notch filter; fast evaluation via trilinear texture hardware [S1].
*   **Limitations:** Without the deconvolution prefilter, it causes severe oversmoothing [S1]. Requires extra memory for the precalculated volume [S1].

## Background
This method was introduced in the paper "One Step Further Beyond Trilinear Interpolation and Central Differences: Triquadratic Reconstruction and its Analytic Derivatives at the Cost of One Additional Texture Fetch" [S1]. The work was supported by the Hungarian Scientific Research Fund (OTKA K–124124) and uses the carp data set courtesy of Michael Scheuring, Computer Graphics Group, University of Erlangen [S1]. The key insight—that the Mitchell-Netravali notch filter can be decomposed into a discrete filter and a quadratic B-spline—was recognized for the first time in this paper [S1].

## Sources
[S1] One Step Further Beyond Trilinear Interpolation and Central Differences: Triquadratic Reconstruction and its Analytic Derivatives at the Cost of One Additional Texture Fetch, https://doi.org/10.1111/cgf.14753, fetched 2026-11-05
