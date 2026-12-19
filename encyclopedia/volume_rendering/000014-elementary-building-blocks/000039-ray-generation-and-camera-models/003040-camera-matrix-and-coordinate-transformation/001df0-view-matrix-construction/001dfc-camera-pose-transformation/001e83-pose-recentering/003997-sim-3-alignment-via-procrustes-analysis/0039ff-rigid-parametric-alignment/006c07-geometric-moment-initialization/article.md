# Geometric Moment Initialization

Also called: Moment-based Initialization

## Overview
Geometric Moment Initialization provides a closed-form estimate for the initial rigid transformation parameters $(tx_0, ty_0, tz_0, rx_0, ry_0, rz_0)$ for 3D volume registration [S1, unofficial]. It solves the problem of poor convergence in mutual information (MI) optimization by avoiding local extrema that arise from zero or random initial guesses [S1, unofficial]. It relies on global intensity distribution statistics (geometric moments) to determine initial translation and rotation, rather than feature correspondences or point clouds [S1, unofficial].

## How it works
**Inputs:**
- Floating volume $F(i,j,k)$: A 3D discrete image grid [S1, unofficial].
- Reference volume $R(i,j,k)$: A 3D discrete image grid [S1, unofficial].

**Outputs:**
- Initial translation vector $\mathbf{t}_0 = (tx_0, ty_0, tz_0)$ [S1, unofficial].
- Initial rotation parameters $\mathbf{r}_0 = (rx_0, ry_0, rz_0)$ [S1, unofficial].

**Steps:**

1.  **Calculate First-Order Geometric Moments (Center of Gravity):**
    Compute the center of gravity for both volumes [S1, unofficial]. The geometric moment of order $u+v+w$ is defined as [S1, unofficial]:
    $$ m_{uvw} = \sum_{i} \sum_{j} \sum_{k} i^u j^v k^w f(i,j,k) $$
    The center of gravity $(\bar{x}, \bar{y}, \bar{z})$ is calculated using the zeroth-order moment $m_{000}$ and first-order moments:
    $$ \bar{x} = \frac{m_{100}}{m_{000}}, \quad \bar{y} = \frac{m_{010}}{m_{000}}, \quad \bar{z} = \frac{m_{001}}{m_{000}} $$
    Let $(\bar{x}_F, \bar{y}_F, \bar{z}_F)$ be the center of the floating volume and $(\bar{x}_R, \bar{y}_R, \bar{z}_R)$ be the center of the reference volume [S1, unofficial].

2.  **Set Initial Translation:**
    The initial translation vector is the difference between the centers of gravity [S1, unofficial]:
    $$ tx_0 = \bar{x}_F - \bar{x}_R $$
    $$ ty_0 = \bar{y}_F - \bar{y}_R $$
    $$ tz_0 = \bar{z}_F - \bar{z}_R $$

3.  **Calculate Second-Order Geometric Moments (Main Axes):**
    Compute the second-order geometric moments to determine the main direction axes for each volume [S1, unofficial].

4.  **Estimate Rotation Matrix:**
    Estimate a rotation matrix from the main axes and derive initial rotation parameters $(rx_0, ry_0, rz_0)$ from this matrix [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def geometric_moment_initialization(floating_vol, reference_vol):
    """
    Computes initial rigid transformation parameters using geometric moments.
    
    Args:
        floating_vol: 3D numpy array (Nx, Ny, Nz)
        reference_vol: 3D numpy array (Nx, Ny, Nz)
        
    Returns:
        tx0, ty0, tz0: Initial translation
        rx0, ry0, rz0: Initial rotation parameters
    """
    
    # 1. Calculate Zeroth and First Order Moments for Centers of Gravity
    x, y, z = np.meshgrid(np.arange(floating_vol.shape[0]), 
                          np.arange(floating_vol.shape[1]), 
                          np.arange(floating_vol.shape[2]), indexing='ij')
    
    f_flat = floating_vol.flatten()
    r_flat = reference_vol.flatten()
    x_flat, y_flat, z_flat = x.flatten(), y.flatten(), z.flatten()
    
    # Zeroth order moments (sum of intensities)
    m000_f = np.sum(f_flat)
    m000_r = np.sum(r_flat)
    
    # Handle division by zero if volume is empty
    if m000_f == 0 or m000_r == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    # First order moments
    cx_f = np.sum(x_flat * f_flat) / m000_f
    cy_f = np.sum(y_flat * f_flat) / m000_f
    cz_f = np.sum(z_flat * f_flat) / m000_f
    
    cx_r = np.sum(x_flat * r_flat) / m000_r
    cy_r = np.sum(y_flat * r_flat) / m000_r
    cz_r = np.sum(z_flat * r_flat) / m000_r
    
    # 2. Initial Translation
    tx0 = cx_f - cx_r
    ty0 = cy_f - cy_r
    tz0 = cz_f - cz_r
    
    # 3. Calculate Second-Order Geometric Moments
    # Floating volume
    m200_f = np.sum(x_flat**2 * f_flat)
    m020_f = np.sum(y_flat**2 * f_flat)
    m002_f = np.sum(z_flat**2 * f_flat)
    m110_f = np.sum(x_flat * y_flat * f_flat)
    m101_f = np.sum(x_flat * z_flat * f_flat)
    m011_f = np.sum(y_flat * z_flat * f_flat)
    
    # Reference volume
    m200_r = np.sum(x_flat**2 * r_flat)
    m020_r = np.sum(y_flat**2 * r_flat)
    m002_r = np.sum(z_flat**2 * r_flat)
    m110_r = np.sum(x_flat * y_flat * r_flat)
    m101_r = np.sum(x_flat * z_flat * r_flat)
    m011_r = np.sum(y_flat * z_flat * r_flat)
    
    # 4. Estimate Rotation Matrix and Derive Parameters
    # The source states that second-order moments determine the main direction axes,
    # from which a rotation matrix is estimated and initial rotation parameters are derived [S1, unofficial].
    # The exact mathematical formulation for axis extraction and parameter derivation is not provided in the sources.
    # A standard principal axis extraction from the second-order moment tensor would be applied here [G].
    return tx0, ty0, tz0, 0.0, 0.0, 0.0
```

**Edge cases and pitfalls:**
- Initializing parameters to zero when real values are non-zero leads to many local extrema and an inconspicuous global extremum in the MI surface [S1, unofficial].
- Empty volumes (zero total intensity) cause division by zero during center of gravity calculation [G].

## Subtopics

### Downhill Simplex Optimization
This method is the primary optimizer paired with Geometric Moment Initialization in the referenced medical volume registration context [S1, unofficial]. It is a multi-variable direct search method used to maximize Mutual Information (MI) after the initial parameters $(tx_0, ty_0, tz_0, rx_0, ry_0, rz_0)$ are set by moments [S1, unofficial]. It is chosen for its speed and accuracy, though it has a higher probability of converging to local extrema compared to simulated annealing [S1, unofficial]. It requires careful initial parameter selection to ensure a smooth MI surface [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Strengths:** Provides a robust, closed-form initial guess that significantly reduces the search space for MI optimization [S1, unofficial]. It avoids the "inconspicuous global extremum" problem seen with zero-initialization [S1, unofficial].
- **Limitations:** Assumes the object has a distinct intensity distribution with a clear center of gravity and principal axes [S1, unofficial]. It assumes rigid registration [S1, unofficial].
- **When to use:** Used when a smooth MI surface is needed to avoid local extrema during optimization [S1, unofficial].
- **When not to use:** Not given in the sources.

## Background
Geometric Moment Initialization was developed for rigid registration of medical volumes to initialize parameters and avoid local extrema in MI optimization [S1, unofficial]. The method leverages the properties of image geometric moments to initialize rigid registration parameters, addressing the issue where zero initialization leads to many local extrema and an inconspicuous global extremum on the MI surface [S1, unofficial]. The approach is typically paired with the Downhill Simplex optimization method for the subsequent MI maximization [S1, unofficial].

## Sources
[S1] Research of New Medical Volume Visualization Methods: Application in the Kidney Preoperative Planning System, https://theses.hal.science/tel-00355629v1, fetched 2026-10-26 (unofficial)
