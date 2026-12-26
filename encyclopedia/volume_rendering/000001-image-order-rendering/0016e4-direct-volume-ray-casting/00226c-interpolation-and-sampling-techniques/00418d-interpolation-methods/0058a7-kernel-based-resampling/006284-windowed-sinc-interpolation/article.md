# Windowed Sinc Interpolation

Also called: Cosine-windowed sinc, Windowed Sinc Filter, Windowed sinc resampling, Cosine-windowed Sinc Filter, Sinc interpolation with window function

## Overview
Windowed Sinc Interpolation is a kernel-based resampling method that approximates the ideal sinc reconstruction filter by multiplying the sinc function by a window function to suppress ringing and postaliasing artifacts caused by simple truncation [S2]. It is chosen when high-fidelity reconstruction is required, offering superior postaliasing and smoothing characteristics compared to cubic splines, at the cost of significantly higher computational expense [S2].

## How it works
**Inputs and Outputs:**
*   **Input:** Discrete volume data $V(x_i, y_j, z_k)$, query point $\mathbf{p} = (x_p, y_p, z_p)$, window half-width $x_m$ (WHW), and optionally a blur factor $BF(z)$ for anisotropic handling [S1, S2].
*   **Output:** Interpolated scalar value $V(\mathbf{p})$ [G].

**Data Structures:**
The method relies on the separable kernel definition [G]. For a 1D axis, the kernel $h_s(x_m)(x)$ is defined over the support $[-x_m, x_m]$ [S2].

**Formulas:**
The 1D windowed sinc kernel using a cosine bell window is defined as [S2]:

$$
h_s(x_m)(x) = \begin{cases} 
(1 + \cos(\pi x/x_m)) \sin(4x/x_m) & \text{if } |x| < x_m \\
0 & \text{otherwise}
\end{cases}
$$

Where:
*   $x$ is the distance from the sample center to the query point [G].
*   $x_m$ is the window half-width (radius) [S2]. The window is designed to reach zero after two cycles of the sinc function [S2].

For 3D interpolation, the kernel is typically applied separably along the axes [G]. If anisotropic voxel dimensions require specific handling along the slice thickness (z-axis), a blur factor $BF(z)$ modulates the intensity fluctuations [S1].

**Parameters:**
*   **WHW ($x_m$):** Controls the truncation of the sinc kernel. Default in VTK is 3 [S1]. Values $>5$ show no noticeable increase in smoothness but increase interpolation time [S1]. Recommended value for high quality is 5 [S1].
*   **BF(z):** Modulates intensity fluctuations along the slice thickness axis. Default in VTK is 1.0 [S1]. Increasing BF(z) up to 2.5 increases smoothness and decreases Full Width at Half Maximum (FWHM), improving structure delineation [S1]. Value of 2.0 is often selected as a balance between quality and time [S1].
*   **Radius Selection:** The radius should be chosen such that the Fourier transform of the filter is zero at the sampling frequency to eliminate sample-frequency ripple [S2].

**Steps:**
1. Determine the support range for each axis based on the query point $\mathbf{p}$ and the window half-width $x_m$. The integer indices $i, j, k$ range from $\lfloor p - x_m \rfloor$ to $\lceil p + x_m \rceil$ [G].
2. For each axis, compute the distance $d$ between the grid coordinate and the query coordinate [G].
3. Evaluate the kernel weight $h_s(x_m)(d)$ using the cosine-windowed sinc formula [S2].
4. If anisotropic blurring is enabled, apply the $BF(z)$ modulation to the z-axis weights [S1].
5. Compute the final value as the product of the voxel value and the weights along all three axes, summed over the support [G].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def windowed_sinc_1d(dist, half_width):
    """
    Computes the 1D cosine-windowed sinc kernel weight.
    :param dist: Distance from sample center.
    :param half_width: Window half-width (x_m).
    :return: Kernel weight.
    """
    if abs(dist) >= half_width:
        return 0.0
    term_cos = math.cos(math.pi * dist / half_width)
    term_sin = math.sin(4.0 * dist / half_width)
    return (1.0 + term_cos) * term_sin

def windowed_sinc_interpolate(volume, p, half_width, blur_factor_z=1.0, bounds=None):
    """
    Interpolate value at continuous point p using separable windowed sinc.
    :param volume: 3D array of voxel values.
    :param p: Tuple (x, y, z) of continuous coordinates.
    :param half_width: Window half-width (WHW).
    :param blur_factor_z: BF(z) parameter for z-axis modulation.
    :param bounds: Tuple ((xmin, xmax), (ymin, ymax), (zmin, zmax)).
    :return: Interpolated scalar value.
    """
    x_p, y_p, z_p = p
    
    x_min = max(bounds[0][0], int(math.floor(x_p - half_width)))
    x_max = min(bounds[0][1], int(math.ceil(x_p + half_width)))
    y_min = max(bounds[1][0], int(math.floor(y_p - half_width)))
    y_max = min(bounds[1][1], int(math.ceil(y_p + half_width)))
    z_min = max(bounds[2][0], int(math.floor(z_p - half_width)))
    z_max = min(bounds[2][1], int(math.ceil(z_p + half_width)))

    result = 0.0
    
    x_weights = {}
    for i in range(x_min, x_max + 1):
        dx = i - x_p
        w = windowed_sinc_1d(dx, half_width)
        if w != 0.0:
            x_weights[i] = w
            
    y_weights = {}
    for j in range(y_min, y_max + 1):
        dy = j - y_p
        w = windowed_sinc_1d(dy, half_width)
        if w != 0.0:
            y_weights[j] = w

    for k in range(z_min, z_max + 1):
        dz = k - z_p
        wz_raw = windowed_sinc_1d(dz, half_width)
        wz = wz_raw * blur_factor_z if blur_factor_z != 1.0 else wz_raw
        
        if wz == 0.0:
            continue
            
        for i, wx in x_weights.items():
            for j, wy in y_weights.items():
                result += volume[i, j, k] * wx * wy * wz
                
    return result
```

## Subtopics

### [Spherically Symmetric Filters](23849-spherically-symmetric-filters.md)
Spherically symmetric filters are a family of interpolation kernels used in direct volume ray casting that depend only on the distance from the origin, providing isotropic reconstruction properties. They differ from their parent [Windowed Sinc Interpolation](18705-windowed-sinc-interpolation.md) by replacing separable axis-aligned kernels with radially symmetric functions, which eliminates directional artifacts but may introduce sample-frequency ripple.

## Operating characteristics
**Time and Memory Complexity:**
*   The method is $O(r^3)$ in a standard ray-tracing algorithm, where $r$ is the radius (window half-width) [S2].
*   It is roughly two orders of magnitude more expensive than trilinear interpolation [S2].
*   It is much more expensive than cubic filters [S2]. The 9-point pass-band optimal filter is comparable in cost to windowed sincs of radius 4.78 [S2].

**Measured Performance:**
*   In breast tomosynthesis (DBT) volume rendering, rendering times for constant sampling distance ranged from 0.29 s (nearest) to 0.37 s (Nuttall windowed sinc) [S1].
*   Changing voxel count from ~8M to ~95M had a greater impact on rendering time than the interpolation method itself [S1].
*   Increasing WHW beyond 5 increases interpolation time without noticeable smoothness gain [S1].
*   Increasing BF(z) increases interpolation time [S1].

**Strengths and Limitations:**
*   **Strengths:** Superior to the entire family of cubics in terms of postaliasing and smoothing; for any cubic filter, there exist windowed sincs with better performance [S2]. Can provide arbitrarily good reconstruction for demanding problems [S2].
*   **Limitations:** High computational cost makes it impractical for real-time ray-tracing without optimization (e.g., $O(r)$ resampling algorithms) [S2]. Anisotropy in separable implementation causes significant variations in smoothing (smoothes more near axes than diagonals) [S2].

**When to Use:**
*   Use for the most demanding reconstruction problems where fidelity is critical [S2].
*   Use when sample-frequency ripple must be eliminated by choosing a radius where the Fourier transform is zero at the sampling frequency [S2].
*   Avoid in real-time ray-tracing unless using $O(r)$ resampling techniques [S2].

## Background
**Origin:**
The windowed sinc filter, specifically the cosine-windowed variant, was evaluated in the context of reconstruction filters for volume rendering [S2]. It is implemented in VTK via the `vtkImageInterpolator` class for breast tomosynthesis (DBT) volume rendering optimization [S1].

**History and Development:**
The method addresses the limitations of simple truncation of the ideal sinc function, which causes ringing and postaliasing [S2]. The cosine bell window is widely used in 1D signal processing and was adapted for 3D volume reconstruction [S2].

**Usage:**
*   VTK `vtkImageInterpolator` [S1].
*   High-quality medical imaging (e.g., DBT) [S1].

## Sources
[S1] Optimization of Breast Tomosynthesis Visualization through 3D Volume Rendering, https://doi.org/10.3390/jimaging6070064, fetched 2026-10-26
[S2] An Evaluation of Reconstruction Filters for Volume Rendering, https://www.cs.cornell.edu/~srm/publications/Vis94-filters.pdf, fetched 2026-10-30
