# Discrete Volume Transmittance Integration

Also called: Transmittance Integration, tau integration, step-wise optical depth

## Overview
Discrete Volume Transmittance Integration computes the probability that light travels between two points in a participating medium without being absorbed or scattered by numerically integrating the extinction coefficient along the ray path [S1, S3, S4, unofficial]. It solves the visibility problem in heterogeneous media where the extinction coefficient varies spatially, replacing the continuous integral of the Beer-Lambert law with a discrete summation [S1, S6, unofficial]. Unlike [Analytic Transmittance Integration](5116-analytic-transmittance-integration.md) which relies on closed-form solutions for simple geometries, or [Unbiased Line Integration](9583-unbiased-line-integration.md) which samples continuously, this method discretizes the ray path into fixed or variable segments and evaluates transmittance piecewise [S1, S3, unofficial]. It sets itself apart by explicitly handling material heterogeneity, allowing different transparent materials or varying densities within a single traversal path [S3, unofficial].

## How it works
**Inputs:**
*   Ray origin $\mathbf{o}$ and direction $\mathbf{d}$ (normalized) [S3, S4, unofficial].
*   Ray segment bounds $[t_{start}, t_{end}]$ (intersection interval with volume bounds) [S3, unofficial].
*   Extinction coefficient field $\sigma_t(\mathbf{x})$ (or density $\rho(\mathbf{x})$) [S1, S3, S7, unofficial].
*   Number of integration steps $N$ or step size $\Delta s$ [S1, S3, unofficial].

**Outputs:**
*   Total transmittance $T$ along the ray segment [S1, S3, unofficial].

**Data Structures:**
*   Accumulator for optical depth: $\tau$ (scalar, initialized to 0) [S1, S3, unofficial].
*   Accumulator for transmittance: $T$ (scalar, initialized to 1.0) [S2, unofficial].

**Steps:**
1.  **Validate Ray:** If the ray direction length is zero, return $T=0$ immediately to avoid division by zero or invalid sampling [S3, unofficial].
2.  **Compute Bounds:** Calculate the intersection interval $[t_0, t_1]$ of the ray with the volume bounds using AABB intersection logic [S3, unofficial]. If the ray does not intersect the volume bounds, return $T=0$ (fully transparent/empty) [S3, unofficial].
3.  **Initialize:** Set $\tau = 0$ [S1, S3, unofficial] or $T = 1.0$ [S2, unofficial].
4.  **Iterate Samples:** Loop $i$ from $0$ to $N-1$ (or while position is within bounds):
    a.  **Sample Position:** Compute the 3D position $\mathbf{p}_i = \mathbf{o} + \mathbf{d} \cdot t_i$, where $t_i$ is the distance along the ray [S1, S3, unofficial].
        *   If using fixed steps: $t_i = t_0 + i \cdot \Delta s$ [S1, S3, unofficial].
        *   Apply an offset to the start distance $t_0$ based on the sampling step size to align samples with the grid or previous steps [S3, unofficial].
    b.  **Evaluate Extinction:** Sample the extinction coefficient $\sigma_t(\mathbf{p}_i)$ (or density $\rho(\mathbf{p}_i)$) from the volume field [S1, S3, S7, unofficial].
    c.  **Accumulate Optical Depth:**
        *   Method A (Summation): Add the product of extinction, density, and step size to $\tau$: $\tau \leftarrow \tau + \sigma_t(\mathbf{p}_i) \cdot \Delta s$ [S1, S3, unofficial].
        *   Method B (Multiplicative): Update transmittance directly: $T \leftarrow T \cdot \exp(-\sigma_t(\mathbf{p}_i) \cdot \Delta s)$ [S2, unofficial].
    d.  **Advance:** Increment loop index $i$ by 1.
    e.  **Early Exit:** If using multiplicative accumulation, break if $T < T_{min}$ (a threshold for negligible transmittance) or if the position is outside the valid bounds [S2, unofficial].
5.  **Finalize:** If using Method A, compute final transmittance: $T = \exp(-\tau)$ [S1, S3, unofficial].

**Formulas:**
*   Transmittance: $T = e^{-\tau}$ [S1, S3, S4, unofficial].
*   Optical Depth (Discrete): $\tau = \Delta t \sum_{i} \sigma_t(\mathbf{p}_i)$ [S3, unofficial].
*   Multiplicative Update: $T_{new} = T_{old} \cdot \exp(-\sigma_t \cdot \Delta s)$ [S2, unofficial].
*   Continuous Integral (Reference): $T(t) = \exp\left(-\int_0^t \sigma(s) ds\right)$ [S4, unofficial].

**Parameters:**
*   $N$ (STEPS): Number of integration steps. A typical value is 16 [S1, unofficial].
*   $\Delta s$ (mStepSize): The distance between sample points along the ray. In some implementations, it is multiplied by 2 during the integration call [S3, unofficial].
*   $T_{min}$: Threshold for early exit. Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Zero Ray Direction:** If the ray direction length is zero, the function returns 0 immediately [S3, unofficial].
*   **No Intersection:** If the ray does not intersect the volume bounds, the function returns 0 transmittance [S3, unofficial].
*   **Monte Carlo Bias:** Monte Carlo cannot be used to estimate the attenuation integral itself because $E\{\exp(X)\} \neq \exp(E\{X)\}$. A sufficiently accurate numerical estimate is required [S10, unofficial].
*   **Heterogeneous Error:** Using the equation $L(x, \omega) = \tau(x,y)L_e(x,\omega)$ for heterogeneous absorption-only models is incorrect because it fails to account for the cumulative attenuation along the path, leading to incorrect images [S6, unofficial].
*   **Sample Generation:** Generating samples independently is quadratic in complexity because each sample requires integrating from the eye. Samples must be generated together using sorted random numbers if multiple samples are needed [S10, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ray_aabb_intersection(ray_o, ray_d, box_min, box_max):
    """Standard slab method for ray-AABB intersection."""
    t_min = (box_min - ray_o) / ray_d
    t_max = (box_max - ray_o) / ray_d
    t_enter = max(min(t_min), min(t_max))
    t_exit = min(max(t_min), max(t_max))
    if t_enter > t_exit or t_exit < 0:
        return None, None
    if t_enter < 0:
        t_enter = 0.0
    return t_enter, t_exit

def discrete_volume_transmittance_integration(ray_origin, ray_direction, volume_field, num_steps, bounds_min, bounds_max):
    """
    Computes transmittance along a ray through a heterogeneous volume.
    
    Args:
        ray_origin: Vector3D, origin of the ray.
        ray_direction: Vector3D, normalized direction of the ray.
        volume_field: Object with method get_extinction(pos) returning sigma_t.
        num_steps: Integer, number of integration steps.
        bounds_min: Vector3D, minimum corner of the volume AABB.
        bounds_max: Vector3D, maximum corner of the volume AABB.
        
    Returns:
        Float, transmittance T.
    """
    # 1. Validate Ray
    if ray_direction.length() == 0:
        return 0.0

    # 2. Compute Bounds
    t0, t1 = ray_aabb_intersection(ray_origin, ray_direction, bounds_min, bounds_max)
    if t0 is None or t1 is None:
        return 0.0

    # 3. Initialize
    tau = 0.0
    
    # Step size
    step_size = (t1 - t0) / num_steps
    
    # 4. Iterate Samples
    for i in range(num_steps):
        # a. Sample Position
        t = t0 + i * step_size
        pos = ray_origin + ray_direction * t
        
        # b. Evaluate Extinction
        sigma_t = volume_field.get_extinction(pos)
        
        # c. Accumulate Optical Depth (Method A)
        tau += sigma_t * step_size
        
        # d. Advance (implicit in loop)
        
        # e. Early Exit (optional, for Method B)
        # if tau > 10.0: return 0.0 

    # 5. Finalize
    transmittance = exp(-tau)
    return transmittance
```

## Subtopics

### [Heterogeneous Medium Transmittance](4909-heterogeneous-medium-transmittance.md)
Heterogeneous Medium Transmittance computes the probability that light travels between two points through a medium with spatially varying optical properties, solving the visibility problem in participating media where extinction coefficients are not uniform. Unlike [Analytic Transmittance Integration](5116-analytic-transmittance-integration.md) which relies on closed-form solutions for simple geometries, or [Unbiased Line Integration](9583-unbiased-line-integration.md) which samples continuously, this method discretizes the ray path into segments (often aligned with voxel boundaries or refraction points) and evaluates transmittance piecewise. It sets itself apart by explicitly handling material heterogeneity, allowing different transparent materials or varying densities within a single traversal path.

### [Analytic Transmittance Integration](5116-analytic-transmittance-integration.md)
Analytic Transmittance Integration computes radiance along a ray with floating-point accuracy by integrating the radiative transfer equation analytically over each segment where optical properties (extinction coefficient and emission) are constant. It sets itself apart from discrete summation methods (like Iteration A or standard ray marching) by solving the integral of the transmittance term exactly, which prevents significant accuracy loss when the optical depth $\tau \Delta s$ is large and transmittance varies significantly between samples.

### [Unbiased Line Integration](9583-unbiased-line-integration.md)
Unbiased Line Integration is a method for estimating the transmittance-weighted integral along a light ray in participating media, specifically designed to split primary rays and estimate contributions from both the volume and the surface boundary. It solves the problem of accurately computing the integral $C$ defined in the radiative transfer context without the bias introduced by fixed-step ray marching. Unlike biased ray marching, this method uses transformed equidistant sampling to achieve smoothness approaching that of ray marching while remaining perfectly unbiased.

### Heterogeneous Volume Absorption via Ray Marching
A technique for calculating the transmittance of a heterogeneous participating medium between an eye point and a surface intersection by discretely sampling the medium along the ray path, as an alternative to the analytical Beer-Lambert law used for homogeneous media [S6, unofficial]. For homogeneous media, transmittance is calculated analytically using $L_y = L_x e^{-\mu|x-y|}$ [S6, unofficial]. For heterogeneous media, ray marching is required [S6, unofficial]. Using the equation $L(x, \omega) = \tau(x,y)L_e(x,\omega)$ for heterogeneous absorption-only models is incorrect because it fails to account for the cumulative attenuation along the path [S6, unofficial].

### Ray-marched Volume Attenuation with Summation
A method to compute light attenuation through a volume using a discrete sum of densities along a ray, replacing the continuous integral to account for line integrals through surfaces going to zero [S7, unofficial]. It models the volume as a 'texel' model where each voxel contributes density [S7, unofficial]. The transmittance is computed as $T = e^{-r \sum_{t_{start}}^{t_{end}} \rho (e+td)}$ where $r$ is a constant, $\rho$ is the 3D density function, $e$ is the ray origin, and $d$ is the ray direction [S7, unofficial]. The light is placed at infinity in the direction defined by vector $d$ [S7, unofficial].

### Distance-to-Density Conversion Derivation
Mathematical derivation converting the spatial derivative of a distance field $D$ into volume density $\sigma$, based on the relationship between distance, transmittance, and density along a ray [S8, unofficial]. The derivative of the distance field $D(r(t))$ at $t=0$ in direction $v$ is $\frac{\partial D(r(t))}{\partial t}|_{t=0} = \lim_{\Delta t \to 0} \frac{d(r(\Delta t), v) - d(r(0), v)}{\Delta t}$ [S8, unofficial]. Assumptions include $t_f$ being sufficiently large such that $T(t_f) = 0$ and $t_n$ being small enough such that $T(t_n) = 1$ [S8, unofficial].

### Optical Depth Discretization
Calculation of optical depth $\tau$ for a specific transition $(i,j)$ along a ray, discretized from an integral over the path length through intersected grid cells [S9, unofficial]. The formula is $\tau(p, \mathbf{q}, i, j) = \frac{A_{ij} c^3}{8\pi \nu_{ij}^3} \frac{1}{\Delta u(p)} \sum_k \left[ \frac{n_j g_i}{g_j} - n_i \right]_k r_{\text{cell},k}$ where $A_{ij}$ is the Einstein coefficient, $c$ is speed of light, $\nu_{ij}$ is frequency, $\Delta u(p)$ is RMS velocity, $n_i, n_j$ are level populations, $g_i, g_j$ are statistical weights, $k$ indexes intersected cells, and $r_{\text{cell},k}$ is path length in cell $k$ [S9, unofficial]. $\Delta u(p) = (8k_B T(p)/\pi m_H + \nu_{\text{turb}}^2)^{1/2}$ [S9, unofficial].

### Numerical Transmittance Integration for Ray Marching
Samples points in an inhomogeneous medium by numerically integrating attenuation to find the distance $s$ where transmittance equals a random value $\xi$ [S10, unofficial]. Uses Riemann sum or trapezoid rule [S10, unofficial]. The estimator for inhomogeneous medium is $g = \frac{\varepsilon(\mathbf{x}', \boldsymbol{\omega})}{\sigma_t(\mathbf{x}')}$ [S10, unofficial]. Pitfalls include that Monte Carlo cannot be used to estimate the attenuation integral itself because $E\{\exp(X)\} \neq \exp(E\{X)\}$, and generating samples independently is quadratic in complexity [S10, unofficial].

### Discrete Radiance Step Integration
Discrete Radiance Step Integration computes the outgoing radiance contribution for a single sample step of length $ds$ through a participating medium, given the incoming radiance, extinction coefficient, and emission source term [S1, unofficial]. It serves as the fundamental kernel for accumulating radiance along a ray, building on the transmittance computed by [Discrete Volume Transmittance Integration](3905-discrete-volume-transmittance-integration.md) [G]. Unlike [Heterogeneous Medium Transmittance](4909-heterogeneous-medium-transmittance.md) which focuses solely on energy loss, or [Analytic Transmittance Integration](5116-analytic-transmittance-integration.md) which assumes constant coefficients over the step, this method explicitly handles the coupled update of radiance and accounts for the source term's contribution, using a numerically stable approximation for small optical depths [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of integration steps per ray [S1, S3, unofficial].
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Performance depends heavily on the cost of sampling the volume field (e.g., trilinear interpolation in a 3D texture) and the number of steps $N$. A typical value for $N$ is 16 [S1, unofficial].
*   **Scaling:** Linear with respect to the number of steps and the number of rays.
*   **Strengths:** Simple to implement; handles arbitrary heterogeneous media; robust for non-analytic density fields [S1, S3, S6, unofficial].
*   **Limitations:** Biased approximation of the continuous integral; accuracy depends on step size; suffers from aliasing if steps are too large [S1, S3, S10, unofficial].
*   **When to Use:** When the medium is heterogeneous and no analytic solution exists; when using voxel-based or neural density representations [S1, S3, S6, unofficial].
*   **When Not to Use:** When high accuracy is required for homogeneous media (use Analytic Transmittance Integration); when unbiased sampling is critical (use Unbiased Line Integration) [S1, S3, S6, unofficial].

## Background
Discrete Volume Transmittance Integration is a fundamental technique in volume rendering, derived from the numerical integration of the Radiative Transfer Equation (RTE) [S1, S4, unofficial]. It is widely used in scientific visualization, medical imaging (CT volume rendering), and computer graphics for rendering participating media like fog, smoke, and clouds [S1, S4, S5, unofficial]. The method is closely related to ray marching, a standard technique for rendering implicit surfaces and volumes [S3, S6, unofficial]. The specific formulation of summing extinction coefficients and exponentiating the result is a direct discretization of the Beer-Lambert law [S4, S6, unofficial].

## Sources
[S1] ainagutierrez01/Volumetric-Path-Tracing-, https://github.com/ainagutierrez01/Volumetric-Path-Tracing-, fetched 2026-10-26 (unofficial)
[S2] rbaravalle/webgl-volumetric, https://github.com/rbaravalle/webgl-volumetric, fetched 2026-10-27 (unofficial)
[S3] cgibson/Mr-Voxel, https://github.com/cgibson/Mr-Voxel, fetched 2026-10-27 (unofficial)
[S4] Volume Rendering Integral: Definition & AI/ML Use, https://inferensys.com/glossary/neural-radiance-fields-and-spatial-computing/neural-scene-representations/volume-rendering-integral, fetched 2026-10-28 (unofficial)
[S5] ChatGPT version of Ct Volume Rendering, https://www.flyriver.com/s/ct-volume-rendering, fetched 2026-10-29 (unofficial)
[S6] How to do heterogeneous volume absorption using path tracing?, https://computergraphics.stackexchange.com/questions/5797/how-to-do-heterogeneous-volume-absorption-using-path-tracing, fetched 2026-10-26 (unofficial)
[S7] PDF A Volumetric Approach to Rendering Microgeometry Using PRT, https://www.cs.umbc.edu/~ugrad/honors/theses/JohnKloetzli.pdf, fetched 2026-10-28 (unofficial)
[S8] Neural Density-Distance Fields, https://doi.org/10.48550/arXiv.2207.14455, fetched 2026-10-27 (unofficial)
[S9] RAYTHEIA: A high-performance ray-tracing algorithm for three-dimensional direction-dependent equations in astronomical simulations, https://arxiv.org/pdf/2605.09882, fetched 2026-10-24 (unofficial)
[S10] PDF Volumetric Path Tracing - Department of Computer Science, https://www.cs.cornell.edu/courses/cs6630/2012sp/notes/09volpath.pdf, fetched 2026-10-27 (unofficial)
