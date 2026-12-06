# Monte-Carlo BSSRDF Simulation

Also called: Experimental framework simulation, Photon tracing for BSSRDF

## Overview
This method computes the Bi-directional Sub-surface Scattering Reflectance Distribution Function (BSSRDF) for spatially uniform, homogeneous materials with an infinite plane boundary using Monte-Carlo photon tracing [S1]. It differs from analytical diffusion approximations by explicitly simulating photon paths, including refraction, scattering, and Fresnel interactions, thereby capturing single and multiple scattering effects accurately [S1].

## How it works
**Inputs:**
*   Material parameters: Albedo $\alpha$, anisotropy $g$, index of refraction ratio $\eta$, scattering coefficient $\sigma_s$, absorption coefficient $\sigma_a$ [S1].
*   Incident light direction: Angle $\theta_i$ with respect to the surface normal [S1].
*   Sample points: A set of output positions $\mathbf{x}_o$ on the surface [S1].
*   Simulation parameters: Number of photons $N_p$ [S1].

**Outputs:**
*   The BSSRDF value $S(r, \theta_s, \theta_i, \theta_o, \phi_o)$ for each sample point and angular configuration [S1].

**Data Structures:**
*   **Photon State:** A structure containing position $\mathbf{x}$, direction $\boldsymbol{\omega}_p$, power $\Phi_p$, and remaining path length [S1].
*   **BSSRDF Accumulator:** A 5D array or hash map indexed by $(r, \theta_s, \theta_i, \theta_o, \phi_o)$ storing accumulated power [S1].

**Steps:**
1.  **Normalization:** Normalize spatial coordinates by the mean-free path $\ell = 1/(\sigma_s + \sigma_a)$ to create dimensionless parameters [S1].
2.  **Photon Emission:** Send photons along a collimated beam hitting the material with direction $\boldsymbol{\omega}_i$ making angle $\theta_i$ with the surface normal [S1].
3.  **Refraction:** Refract photons as they enter the material [S1].
4.  **Propagation:** Propagate photons a distance $d$ before scattering or absorption, where $d = -\log \xi / (\sigma_s + \sigma_a)$, with $\xi \in [0, 1]$ [S1].
5.  **Scattering:** When a photon scatters, compute its new direction by importance-sampling the phase function and modulate intensity by albedo $\alpha$ [S1].
6.  **Interface Interaction:** If a photon hits the interface, compute its reflected direction and modify power by applying the Fresnel term [S1].
7.  **Contribution Calculation:** For each sample point $\mathbf{x}_o$ and each photon, compute contribution power $\Phi_e = \alpha p(\tilde{\mathbf{d}} \cdot \boldsymbol{\omega}_p, g) e^{-\|\mathbf{d}\|} F_t(\tilde{\mathbf{d}}) \Phi_p$ and average contributions [S1]. Here, $\mathbf{d}$ is the vector from the photon to the sample point, $\tilde{\mathbf{d}}$ is its normalized version, $\boldsymbol{\omega}_p$ is the photon's propagation direction, and $F_t$ is the Fresnel transmission term. If the angle between $\mathbf{d}$ and the surface normal $\mathbf{n}$ exceeds $\sin^{-1}(1/\eta)$, the photon is fully reflected at the interface and does not contribute to the sample point [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def simulate_bssrdf(alpha, g, eta, sigma_s, sigma_a, theta_i, sample_points, num_photons):
    sigma_t = sigma_s + sigma_a
    ell = 1.0 / sigma_t
    accumulator = {}
    
    for _ in range(num_photons):
        xi = random.uniform(0, 1)
        d = -math.log(xi) / sigma_t
        x_p = [0.0, 0.0, 0.0]
        omega_p = [math.sin(theta_i), 0.0, math.cos(theta_i)]
        omega_p = refract(omega_p, [0, 0, 1], 1.0, eta)
        photon_power = 1.0
        
        while photon_power > 1e-6:
            x_p[0] += d * omega_p[0]
            x_p[1] += d * omega_p[1]
            x_p[2] += d * omega_p[2]
            
            if x_p[2] <= 0:
                break
                
            for x_o in sample_points:
                dx = x_o[0] - x_p[0]
                dy = x_o[1] - x_p[1]
                dz = x_o[2] - x_p[2]
                dist = math.sqrt(dx*dx + dy*dy + dz*dz)
                if dist == 0: continue
                
                d_tilde = [dx/dist, dy/dist, dz/dist]
                cos_theta = d_tilde[2]
                sin_theta = math.sqrt(1 - cos_theta**2)
                if sin_theta > 1.0 / eta: continue
                
                ft = fresnel_transmission(d_tilde, [0, 0, 1], eta)
                dot_prod = d_tilde[0]*omega_p[0] + d_tilde[1]*omega_p[1] + d_tilde[2]*omega_p[2]
                p_val = phase_function(dot_prod, g)
                
                phi_e = alpha * p_val * math.exp(-dist) * ft * photon_power
                
                r = math.sqrt(x_o[0]**2 + x_o[1]**2 + x_o[2]**2)
                theta_s = math.acos(x_o[2] / r) if r > 0 else 0.0
                key = (r, theta_s, theta_i, 0.0, 0.0)
                accumulator[key] = accumulator.get(key, 0.0) + phi_e
                
            omega_p = scatter_direction(omega_p, g)
            photon_power *= alpha
            xi = random.uniform(0, 1)
            d = -math.log(xi) / sigma_t
            
    result = {k: v / num_photons for k, v in accumulator.items()}
    return result

def refract(omega, normal, n1, n2):
    # Refracts direction upon entering the medium [S1]
    cos_theta_i = -omega[2]
    sin_theta_i = math.sqrt(1 - cos_theta_i**2)
    sin_theta_t = (n1/n2) * sin_theta_i
    if sin_theta_t > 1: return None
    cos_theta_t = math.sqrt(1 - sin_theta_t**2)
    scale = n1/n2
    return [scale * omega[0], scale * omega[1], scale * omega[2] - (scale * cos_theta_i - cos_theta_t) * normal[2]]

def phase_function(cos_theta, g):
    # Evaluates phase function [S1]
    denom = 1 + g*g - 2*g*cos_theta
    if denom == 0: return 0
    return (1 - g*g) / (4 * math.pi * (denom**1.5))

def fresnel_transmission(d_tilde, normal, eta):
    # Computes Fresnel transmission term [S1]
    cos_theta = d_tilde[2]
    sin_theta = math.sqrt(1 - cos_theta**2)
    if sin_theta > 1/eta: return 0
    n1, n2 = 1.0, eta
    cos_theta_t = math.sqrt(1 - (n1/n2)**2 * (1 - cos_theta**2))
    if cos_theta_t == 0: return 0
    Rs = ((n1*cos_theta - n2*cos_theta_t) / (n1*cos_theta + n2*cos_theta_t))**2
    Rp = ((n1*cos_theta_t - n2*cos_theta) / (n1*cos_theta_t + n2*cos_theta))**2
    return 1 - (Rs + Rp) / 2

def scatter_direction(omega, g):
    # Importance-samples the phase function as described in [S1]
    u1 = random.uniform(0, 1)
    u2 = random.uniform(0, 2 * math.pi)
    if abs(g) < 1e-6:
        cos_theta = 2 * random.uniform(0, 1) - 1
    else:
        cos_theta = (1 + g*g - ((1 - g*g)/(1 - g + 2*g*u1))**2) / (2*g)
    cos_theta = max(-1.0, min(1.0, cos_theta))
    sin_theta = math.sqrt(1 - cos_theta**2)
    phi = u2
    new_omega = [sin_theta * math.cos(phi), sin_theta * math.sin(phi), cos_theta]
    return new_omega
```

## Subtopics

### BSSRDF Parametrization
This variant focuses on the dimensionality reduction of the BSSRDF. By normalizing spatial coordinates by the mean-free path $\ell$, the BSSRDF depends on only five parameters: $S(r, \theta_s, \theta_i, \theta_o, \phi_o)$, where $r$ and $\theta_s$ are polar coordinates for the spatial difference, and $\theta_i, \theta_o, \phi_o$ are angular parameters [S1]. The material behavior is further reduced to three intrinsic parameters: albedo $\alpha$, anisotropy $g$, and index of refraction ratio $\eta$ [S1]. This parametrization allows for a generic representation of translucent materials, where the response of one material can be scaled to another by the ratio of their mean-free paths [S1].

## Operating characteristics
*   **Time Complexity:** $O(N_p \cdot N_s \cdot N_{steps})$, where $N_p$ is the number of photons, $N_s$ is the number of sample points, and $N_{steps}$ is the average number of scattering events per photon [S1].
*   **Memory Complexity:** $O(N_s)$ to store sample points and $O(B)$ for the BSSRDF bins, where $B$ is the number of bins in the 5D parameter space [S1].
*   **Performance:** The method is computationally expensive due to the high-dimensional parameter space and the need for many photons to reduce noise [S1].
*   **Strengths:** Accurately captures single and multiple scattering effects, including complex boundary interactions like Fresnel reflection and total internal reflection [S1].
*   **Limitations:** Slow convergence due to Monte-Carlo noise. The infinite plane boundary assumption limits its applicability to complex geometries [S1].
*   **When to use:** When high-fidelity BSSRDF data is needed for validation or as input for other methods [S1].

## Background
The method is based on the experimental framework described by Donner et al. [S1]. It follows the approach of Donner et al. [DLR+ 09] for easier comparison with their results. The BSSRDF definition and the Monte-Carlo simulation technique are detailed in "Double- and Multiple-scattering Effects in Translucent Materials" [S1]. The phase function sampling method is attributed to Jensen [Jen01] [S1].

## Sources
[S1] Double- and Multiple-scattering Effects in Translucent Materials, https://doi.org/10.1109/MCG.2013.19, fetched 2026-10-26
