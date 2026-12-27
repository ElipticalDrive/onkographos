# Bilinear Interpolation in Fourier Space

Also called: F RBiLin

## Overview
Bilinear Interpolation in Fourier Space reconstructs a Cartesian Fourier grid from polar samples by interpolating the four nearest polar points surrounding a target pixel [S1, unofficial]. It differs from its sibling [Polar Coordinate Fourier Volume Rendering](7426-polar-coordinate-fourier-volume-rendering.md) by explicitly mapping polar frequency samples to a Cartesian grid using distance-weighted interpolation [S1, unofficial].

## How it works
**Inputs:**
- Polar Fourier grid samples $R_{\theta_t}(\rho_r)$, where $\theta_t$ are angular indices and $\rho_r$ are radial indices [S1, unofficial].
- Target Cartesian pixel coordinates $(i, j)$ [S1, unofficial].

**Outputs:**
- Cartesian Fourier grid value $F_{2D}(i, j)$ [S1, unofficial].

**Data Structures:**
- Polar grid: Array of complex values indexed by $(\theta_t, \rho_r)$ [S1, unofficial].
- Interpolation intervals: $x_v$ and $y_v$ representing the spacing in the Cartesian x and y directions derived from the polar grid bounds [S1, unofficial].

**Steps:**
1. Convert target Cartesian pixel $(i, j)$ to polar coordinates $(\theta, \rho)$: $\theta = \arctan(j/i)$ and $\rho = \sqrt{i^2 + j^2}$ [S1, unofficial].
2. Identify the bounding polar grid indices $t$ and $r$ such that $\theta_t \le \theta \le \theta_{t+1}$ and $\rho_r \le \rho \le \rho_{r+1}$ [S1, unofficial].
3. Calculate interpolation interval sizes $x_v$ and $y_v$ over all polar grid points $(\theta_{t_0}, \rho_{r_0})$: $x_v = \max\{\rho_{r_0} \cos \theta_{t_0}\} - \min\{\rho_{r_0} \cos \theta_{t_0}\}$ and $y_v = \max\{\rho_{r_0} \sin \theta_{t_0}\} - \min\{\rho_{r_0} \sin \theta_{t_0}\}$ [S1, unofficial].
4. Compute weights $\alpha_{t,r}$ for each of the four surrounding polar points $(\theta_t, \rho_r)$, $(\theta_{t+1}, \rho_r)$, $(\theta_t, \rho_{r+1})$, and $(\theta_{t+1}, \rho_{r+1})$ using the formula $\alpha_{t,r} = |x_v - |\rho_r \cos \theta_t - \rho \cos \theta|| \times |y_v - |\rho_r \sin \theta_t - \rho \sin \theta||$ [S1, unofficial].
5. Calculate the interpolated value: $F_{2D}(i, j) = \frac{\alpha_{t,r} R_{\theta_t}(\rho_r) + \alpha_{t+1,r} R_{\theta_{t+1}}(\rho_r) + \alpha_{t,r+1} R_{\theta_t}(\rho_{r+1}) + \alpha_{t+1,r+1} R_{\theta_{t+1}}(\rho_{r+1})}{\alpha_{t,r} + \alpha_{t+1,r} + \alpha_{t,r+1} + \alpha_{t+1,r+1}}$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def interpolate_cartesian_from_polar(polar_samples, theta_grid, rho_grid, i, j, x_v, y_v):
    # 1. Convert Cartesian (i, j) to polar (θ, ρ)
    theta = math.atan2(j, i)
    rho = math.sqrt(i**2 + j**2)

    # 2. Find bounding indices t and r
    # (Standard search over sorted grid arrays)
    t = 0
    while t < len(theta_grid) - 1 and theta_grid[t+1] < theta:
        t += 1
    r = 0
    while r < len(rho_grid) - 1 and rho_grid[r+1] < rho:
        r += 1

    # 3. Extract surrounding polar coordinates
    th0, th1 = theta_grid[t], theta_grid[t+1]
    ro0, ro1 = rho_grid[r], rho_grid[r+1]

    # 4. Compute weights α for each corner
    def compute_weight(th, ro):
        dx = abs(x_v - abs(ro * math.cos(th) - rho * math.cos(theta)))
        dy = abs(y_v - abs(ro * math.sin(th) - rho * math.sin(theta)))
        return dx * dy

    w00 = compute_weight(th0, ro0)
    w10 = compute_weight(th1, ro0)
    w01 = compute_weight(th0, ro1)
    w11 = compute_weight(th1, ro1)

    # 5. Compute interpolated value F2D(i, j)
    numerator = (w00 * polar_samples[th0, ro0] +
                 w10 * polar_samples[th1, ro0] +
                 w01 * polar_samples[th0, ro1] +
                 w11 * polar_samples[th1, ro1])
    denominator = w00 + w10 + w01 + w11
    return numerator / denominator
```

**Pitfalls:**
- Bi-interpolation always uses exactly four points [S1, unofficial].
- If a pixel contains more than four polar points, the excess points are ignored [S1, unofficial].
- Points used for border pixels may lie outside the pixel's geometric area [S1, unofficial].

## Subtopics

### Radial-Angular Bilinear Interpolation
A variant of bilinear interpolation that accounts for angular distance along the arc and radial distance, rather than Euclidean distance [S1, unofficial]. The weight $\mathring{\alpha}_{t,r}$ is calculated as $\mathring{\alpha}_{t,r} = |d_\theta - |\theta_t - \theta|| \times |d_\rho - |\rho_r - \rho||$, where $d_\theta$ and $d_\rho$ are scaling factors for angular and radial distances respectively [S1, unofficial]. This method is noted as $F R_{BiRA}$ [S1, unofficial].

## Operating characteristics
- **Time Complexity:** The reconstruction grid complexity is $O(N)$, where $N$ is the number of pixels in the Cartesian grid [S1, unofficial]. The global complexity remains that of the FFT [S1, unofficial].
- **Memory Complexity:** Not given in the sources.
- **Strengths:** Efficient for converting polar samples to Cartesian grids for tomographic reconstruction [S1, unofficial].
- **Limitations:** Always uses exactly four points per pixel; if a pixel contains more than four polar points, the excess points are ignored; points used for border pixels may lie outside the pixel's geometric area [S1, unofficial].
- **When to use:** When reconstructing volumes from polar Fourier samples and a Cartesian grid is required for subsequent processing [S1, unofficial].

## Background
The method is used in tomographic reconstruction algorithms that operate in the frequency domain [S1, unofficial]. The reconstruction of the Fourier grid based on linear bi-interpolation is denoted as $F R_{BiLin}$ [S1, unofficial].

## Sources
[S1] Précision et qualité en reconstruction tomographique : algorithmes et applications, https://doi.org/10.70675/d2bc4875z6a5az46afz9289z2fe16b3a43f3, fetched 2026-10-30 (unofficial)
