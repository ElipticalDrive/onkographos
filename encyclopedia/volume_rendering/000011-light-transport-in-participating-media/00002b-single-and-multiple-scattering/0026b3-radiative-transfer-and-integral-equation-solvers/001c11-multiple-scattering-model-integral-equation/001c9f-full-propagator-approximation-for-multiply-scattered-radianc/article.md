# Full Propagator Approximation for Multiply-Scattered Radiance

Also called: Approximate G_s, Approximate Multiply-Scattered Propagator, Full Multiply-Scattered Radiance Calculation, Multiply-Scattered Radiance Formula

## Overview
The Full Propagator Approximation computes the radiance contribution of multiply-scattered light by approximating the integral over all possible curved light paths with a simplified model centered on the Most Probable Path (MPP) [S1][S2, unofficial]. It solves the problem of efficiently estimating multiple scattering in participating media by replacing the complex path integral with a product of attenuation factors and a phase function [S1].

## How it works
The method calculates the multiply-scattered radiance $L_s$ by convolving the singly-scattered radiance $b L_0$ with an approximate propagator $G_s$ [S1][S2, unofficial]. The core idea is to approximate the integral over the complete path space by restricting it to paths surrounding the MPP, treating the attenuation along the MPP as representative for all such paths [S1].

### Inputs and Outputs
*   **Inputs:**
    *   Extinction coefficient field $c(\mathbf{x})$ [S1][S2, unofficial].
    *   Singly-scattered radiance source term $b(\mathbf{x}') L_0(\mathbf{x}', \vec{\omega}')$, where $b$ is the scattering coefficient and $L_0$ is the incident radiance [S1].
    *   Directional light source direction $\vec{\omega}'$ [S1].
    *   Observation point $\mathbf{x}$ and direction $\vec{\omega}$ [S1][S2, unofficial].
    *   Total path length $s$ [S1].
    *   Precomputed MPP path points `mpp_path` and action curvature `action_curvature` [G].
*   **Outputs:**
    *   Multiply-scattered radiance $L_s(s, \mathbf{x}, \vec{\omega})$ [S1][S2, unofficial].

### Data Structures
The method relies on the geometric representation of the **Most Probable Path (MPP)** [S1].
*   **MPP Structure:** Defined by a start point $\mathbf{x}_0$, end point $\mathbf{x}$, and a curvature parameter $A_c$ [S1]. The MPP is approximated as a Gaussian distribution of paths centered on this curve [S1].
*   **Gaussian Support:** The integration is restricted to a plane perpendicular to the MPP at the observation point, with a width $w(s)$ determined by the scattering properties [S1].

### Formulas
The multiply-scattered propagator $G_s$ is defined as the expected value of the standard single-path attenuation over the probability density function (pdf) of paths [S1][S2, unofficial]:

$$ G_s(s, \mathbf{x}, \vec{\omega}, \mathbf{x}', \vec{\omega}') = \int \exp\left(-\int_0^s c(\vec{\gamma}(s')) ds'\right) C \exp(-A(\vec{\gamma}(s'))) \mathcal{D}x $$

Where:
*   $c$ is the extinction coefficient [S1][S2, unofficial].
*   $C$ is a normalization constant [S1][S2, unofficial].
*   $A$ is the action associated with the path $\vec{\gamma}$, representing the probability of the specific sequence of scattering events [S1][S2, unofficial].
*   $\mathcal{D}x$ denotes the path integral measure [S2, unofficial].

The multiply-scattered radiance $L_s$ is obtained by convolving the source term with $G_s$ [S1][S2, unofficial]:

$$ L_s(s, \mathbf{x}, \vec{\omega}) = \int_{\mathbf{x}', \vec{\omega}'} G_s(s, \mathbf{x}, \vec{\omega}, \mathbf{x}', \vec{\omega}') b(\mathbf{x}', \vec{\omega}') L_0(\mathbf{x}', \vec{\omega}') d\mathbf{x}' d\vec{\omega}' $$

### Approximation Steps
To make this computationally feasible, the following approximations are applied [S1]:

1.  **Restrict Path Space:** Replace the integral over the complete path space with an integral over only paths surrounding the MPP [S1].
2.  **Factorize Attenuation:** Treat the first term (standard attenuation $\exp(-\int c ds')$) as approximately constant for all paths in the vicinity of the MPP and extract it from the path integral [S1]. It is evaluated along the MPP:
    $$ \exp\left(-\int_0^s c(\text{MPP}_s(s')) ds'\right) $$
3.  **Factorize Action:** Express the second term (action $A$) using the MPP's curvature component $A_c$ and extract $\exp(-A_c(\text{MPP}_s))$ from the path integral [S1].
4.  **Simplify Path Fraction:** The remaining path integral represents the fraction of paths satisfying boundary conditions [S1]. Assuming directional light sources and that singly-scattered light is strongly forward-peaked (ignoring angular spreading from single scattering), this fraction is given by the **multiply-scattered phase function** $P_{MS}(\vec{\omega} - \vec{\omega}')$, which gives the probability of light being scattered by a given angle after a given number of scattering events [S1].
5.  **Integrate over Gaussian Support:** The remaining spatial integration is performed only over the support of the Gaussian distribution perpendicular to the MPP [S1].

The final approximate formula for multiply-scattered radiance is [S1]:

$$ L(s, \mathbf{x}, \vec{\omega}) = \exp\left(-\int_0^s c(\text{MPP}_s(s')) ds'\right) \exp(-A_c(\text{MPP}_s)) \times P_{MS}(\vec{\omega} - \vec{\omega}') \int_{\text{plane} \perp \text{MPP}} \text{gauss}(\mathbf{x}', w(s)) b(\mathbf{x}') L_0(\mathbf{x}', \vec{\omega}') d\mathbf{x}' $$

Where:
*   $\text{gauss}(\mathbf{x}', w(s))$ is a Gaussian function of width $w(s)$ centered at the MPP projection [S1].
*   $A_c$ is the curvature part of the action function [S1].
*   $s$ emphasizes that the MPP is constructed for the given total length $s$ [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_multiply_scattered_radiance(x, omega, x_prime, omega_prime, s, c_field, b_field, L0_field, P_MS_func, mpp_path, action_curvature, w_s, grid_res):
    # Helper: Euclidean norm
    def norm(v):
        return math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)

    # 1. Attenuation along MPP: exp(-int_0^s c(MPP_s(s')) ds')
    attenuation = 0.0
    for i in range(len(mpp_path) - 1):
        p1, p2 = mpp_path[i], mpp_path[i+1]
        seg_vec = [p2[0]-p1[0], p2[1]-p1[1], p2[2]-p1[2]]
        seg_len = norm(seg_vec)
        attenuation += c_field([(p1[0]+p2[0])/2.0, (p1[1]+p2[1])/2.0, (p1[2]+p2[2])/2.0]) * seg_len
    attenuation_factor = math.exp(-attenuation)

    # 2. Action factor: exp(-A_c(MPP_s))
    action_factor = math.exp(-action_curvature)

    # 3. Phase function: P_MS(omega - omega')
    diff_omega = [omega[0]-omega_prime[0], omega[1]-omega_prime[1], omega[2]-omega_prime[2]]
    phase_value = P_MS_func(diff_omega)

    # 4. Integrate source over Gaussian support (plane perpendicular to MPP at x)
    tangent = [mpp_path[-1][0]-mpp_path[-2][0], mpp_path[-1][1]-mpp_path[-2][1], mpp_path[-1][2]-mpp_path[-2][2]]
    t_len = norm(tangent)
    tangent = [tangent[0]/t_len, tangent[1]/t_len, tangent[2]/t_len]
    
    # Construct orthonormal basis (u, v) for the plane perpendicular to tangent
    ref = [1, 0, 0] if abs(tangent[0]) < 0.9 else [0, 1, 0]
    u = [tangent[1]*ref[2]-tangent[2]*ref[1], tangent[2]*ref[0]-tangent[0]*ref[2], tangent[0]*ref[1]-tangent[1]*ref[0]]
    u_len = norm(u)
    u = [u[0]/u_len, u[1]/u_len, u[2]/u_len]
    v = [tangent[1]*u[2]-tangent[2]*u[1], tangent[2]*u[0]-tangent[0]*u[2], tangent[0]*u[1]-tangent[1]*u[0]]

    source_integral = 0.0
    step = w_s / grid_res
    half_res = grid_res // 2
    for i in range(-half_res, half_res + 1):
        for j in range(-half_res, half_res + 1):
            offset = [u[0]*(i*step) + v[0]*(j*step), u[1]*(i*step) + v[1]*(j*step), u[2]*(i*step) + v[2]*(j*step)]
            dist = norm(offset)
            gauss_weight = math.exp(-0.5 * (dist / w_s)**2)
            sample_point = [x[0]+offset[0], x[1]+offset[1], x[2]+offset[2]]
            source_integral += gauss_weight * b_field(sample_point) * L0_field(sample_point, omega_prime) * (step**2)

    # 5. Combine factors
    return attenuation_factor * action_factor * phase_value * source_integral
```

### Parameters
*   **$C$**: Normalization constant [S1][S2, unofficial].
*   **$w(s)$**: Gaussian width parameter [S1].
*   **$P_{MS}$**: Multiply-scattered phase function, giving the probability of light being scattered by a given angle after a given number of scattering events [S1].

### Edge Cases and Pitfalls
*   **Optically Thin Media:** The approximation assumes multiple scattering is significant. In optically thin media, single scattering dominates, and this method may overestimate scattering effects [G].
*   **Strongly Absorbing Media:** The attenuation factor $\exp(-\int c ds')$ can become very small, leading to numerical underflow [G].
*   **Directional Sources and Forward Peaking:** The derivation explicitly assumes directional light sources and strongly forward-peaked single scattering, ignoring angular spreading from single scattering events [S1].
*   **MPP Construction:** The accuracy of the method depends heavily on the correct construction of the MPP. If the MPP is not accurately determined, the attenuation and action factors will be incorrect [G].

## Subtopics

### Path Integral for the Propagator
An explicit, exact, mathematically formal expression for the scattered light propagator $\Delta G$ using path integration, developed for ocean and cloud optics [S3, unofficial]. It treats light rays as following curved paths due to scattering and attenuation, summing the attenuation for all possible curved paths sorted by path length [S3, unofficial]. This serves as the theoretical foundation for the approximation used in the Full Propagator method [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. The method reduces the path integral to a simpler integration over a 2D plane perpendicular to the MPP [S1].
*   **Memory Complexity:** Not given in the sources. Requires storage for the MPP, the Gaussian width, and the integration grid for the plane [G].
*   **Strengths:** Provides a physically motivated approximation for multiple scattering that is more accurate than diffusion approximations in certain regimes [G]. It avoids the high variance of Monte Carlo methods [G].
*   **Limitations:** Relies on the assumption of forward-peaked single scattering and directional sources [S1]. The accuracy depends on the quality of the MPP approximation [G].
*   **When to use:** Suitable for rendering participating media with significant multiple scattering where directional lighting is dominant and single scattering is forward-peaked [S1].
*   **When not to use:** Not suitable for optically thin media, strongly absorbing media, or media with isotropic scattering sources [G].

## Background
The Full Propagator Approximation is derived from the path integral formulation of light transport in scattering media, originally developed for ocean and cloud optics [S3, unofficial]. The specific rendering algorithm and approximations described in the notes are from the work on "Practical Rendering of Multiple Scattering Effects in Participating Media" [S1][S2, unofficial]. The method aims to provide a practical way to compute multiple scattering effects in computer graphics by leveraging the concept of the Most Probable Path [S1].

## Sources
[S1] Practical Rendering of Multiple Scattering Effects in Participating Media, https://cseweb.ucsd.edu/~ravir/HRPIEG.pdf, fetched 2026-10-28
[S2] Practical Rendering of Multiple Scattering Effects in ParticipatingMedia, https://www.cs.cornell.edu/courses/cs667/2005sp/readings/premoze04.pdf, fetched 2026-10-28 (unofficial)
[S3] Concepts for Volume Rendering, https://jtessen.people.clemson.edu/reports/papers_files/volumerendering.pdf, fetched 2026-10-29 (unofficial)
