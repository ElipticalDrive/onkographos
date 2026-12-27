# Forward Path Tracing for Participating Media

Also called: Forward Path Tracing

## Overview
Forward Path Tracing for Participating Media is a Monte Carlo integration method that estimates radiance in participating media by generating light paths starting from the light source [S1, unofficial]. It differs from backward path tracing by tracing rays from the light source through the medium, scattering at volume interactions, and terminating when the path hits the detector or leaves the medium [S1, unofficial].

## How it works
**Inputs:** Light source position $\mathbf{x}_{\text{light}}$ and emission radiance $L_e(\mathbf{x}_{\text{light}}, \boldsymbol{\omega})$ [S1, unofficial]. Medium properties: extinction coefficient $\beta(\mathbf{x})$, scattering coefficient $\beta_s(\mathbf{x})$, single scattering albedo $\varpi(\mathbf{x}) = \beta_s(\mathbf{x})/\beta(\mathbf{x})$, and phase function $f_p(\mathbf{x}, \cos \theta)$ [S1, unofficial]. Detector position $\mathbf{x}_d$ and response function $W_d(\mathbf{x}_d, \mathbf{x})$ [S1, unofficial]. Number of samples $N$ [S1, unofficial].

**Outputs:** Estimated radiance $I_d$ at the detector [S1, unofficial].

**Data Structures:** Path $\bar{\mathbf{x}} = \{\mathbf{x}_0, \mathbf{x}_1, \dots, \mathbf{x}_B\}$, where $\mathbf{x}_0$ is the light source and $\mathbf{x}_B$ is the last scattering point [S1, unofficial]. Directions $\boldsymbol{\omega}_b$ from $\mathbf{x}_{b-1}$ to $\mathbf{x}_b$ [S1, unofficial]. PDFs: $\mu_{\text{ray}}(\mathcal{R}_0)$ for the initial ray, $\mu_{\text{ray}}(\mathcal{R}_b|\mathcal{R}_{b-1})$ for subsequent segments [S1, unofficial].

**Steps:**

1.  **Initialize Path:** Set the first vertex $\mathbf{x}_0 = \mathbf{x}_{\text{light}}$ [S1, unofficial]. Sample an initial direction $\boldsymbol{\omega}_0$ uniformly from the unit sphere $\mathcal{S}^2$ [S1, unofficial]. The initial ray is $\mathcal{R}_0 = (\mathbf{x}_0, \boldsymbol{\omega}_0)$ with PDF $\mu_{\text{ray}}(\mathcal{R}_0) = \frac{1}{4\pi}$ [S1, unofficial].
2.  **Distance Sampling:** For each segment $b=1, \dots, B$: Sample a random value $\tau$ from an exponential distribution $\exp(1)$ (i.e., PDF $e^{-\tau}$) [S1, unofficial]. Find the distance $l_b$ such that the transmittance $T(\mathbf{x}_{b-1}, \mathbf{x}_{b-1} + l_b\boldsymbol{\omega}_{b-1}) = \exp(-\tau)$ [S1, unofficial]. This involves solving $\exp(-\int_0^{l_b} \beta(\mathbf{x}_{b-1} + t\boldsymbol{\omega}_{b-1}) dt) = \exp(-\tau)$ for $l_b$ [S1, unofficial]. Set the new vertex $\mathbf{x}_b = \mathbf{x}_{b-1} + l_b\boldsymbol{\omega}_{b-1}$ [S1, unofficial].
3.  **Direction Sampling:** At vertex $\mathbf{x}_b$: If the medium has multiple particle types, sample the particle index $j \in \{1, \dots, N_{\text{par}}\}$ with probability $P(j) = \frac{\beta^{(j)}(\mathbf{x}_b)}{\sum_{j'=1}^{N_{\text{par}}} \beta^{(j')}(\mathbf{x}_b)}$ [S1, unofficial]. Sample the new direction $\boldsymbol{\omega}_b$ from the phase function of the selected particle type: $\boldsymbol{\omega}_b \sim f_p^{(j)}(\cos \theta_{b-1,b})$, where $\theta_{b-1,b}$ is the angle between $\boldsymbol{\omega}_{b-1}$ and $\boldsymbol{\omega}_b$ [S1, unofficial].
4.  **Termination:** The path terminates when it hits the detector or leaves the medium [S1, unofficial]. If it hits the detector, the path contributes to the estimate [S1, unofficial]. If it leaves the medium without hitting the detector, the path is terminated [S1, unofficial].

**Path PDF:**
The total path PDF is the product of the initial ray PDF and the conditional ray PDFs for each segment [S1, unofficial]:
$$ \mu_d(\bar{\mathbf{x}}) = \mu_{\text{ray}}(\mathcal{R}_0) \prod_{b=1}^B \mu_{\text{ray}}(\mathcal{R}_b|\mathcal{R}_{b-1}) $$
where the conditional ray PDF is:
$$ \mu_{\text{ray}}(\mathcal{R}_b|\mathcal{R}_{b-1}) = \mu_l(l_b|\mathbf{x}_{b-1}, \boldsymbol{\omega}_{b-1}) \cdot \mu_\omega(\boldsymbol{\omega}_b|\boldsymbol{\omega}_{b-1}, \mathbf{x}_b) \cdot G(\mathbf{x}_{b-1}, \mathbf{x}_b) $$
Here, $G(\mathbf{x}_{b-1}, \mathbf{x}_b)$ is the geometric term converting solid angles to volume measures [S1, unofficial]. The resulting path PDF for a path with $B$ segments is [S1, unofficial]:
$$ \mu_d(\bar{\mathbf{x}}) = \frac{1}{4\pi} T(\mathbf{x}_0, \mathbf{x}_1) G(\mathbf{x}_0, \mathbf{x}_1) \prod_{b=1}^{B-1} \beta(\mathbf{x}_b) f_p(\mathbf{x}_b, \theta_{b-1,b}) T(\mathbf{x}_b, \mathbf{x}_{b+1}) G(\mathbf{x}_b, \mathbf{x}_{b+1}) $$
Note: The geometric term $G$ cancels out in the final estimator division [S1, unofficial].

**Estimator:**
The path tracing estimator for measurement $d$ is [S1, unofficial]:
$$ I_d \approx \frac{4\pi}{N} \sum_{i=1}^N L_e(\mathbf{x}_0, \boldsymbol{\omega}_0^{(i)}) W_d(\mathbf{x}_{\text{last}}^{(i)}, \mathbf{x}_d) \cdot \prod_{b=1}^{B_i} \varpi(\mathbf{x}_b^{(i)}) $$
where $\mathbf{x}_{\text{last}}^{(i)}$ is the last scattering location of the $i$-th path, and $\varpi$ is the single scattering albedo [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def sample_uniform_sphere():
    u1, u2 = random.random(), random.random()
    theta = 2.0 * math.pi * u1
    cos_phi = 2.0 * u2 - 1.0
    sin_phi = math.sqrt(max(0.0, 1.0 - cos_phi * cos_phi))
    return (sin_phi * math.cos(theta), sin_phi * math.sin(theta), cos_phi)

def sample_exponential():
    u = random.random()
    return -math.log(max(1e-9, u))

def solve_transmittance(beta, tau):
    # Solves exp(-beta * l) = exp(-tau) for l. [G] Assumes constant beta.
    return tau / beta

def sample_phase_direction(omega_in):
    # Samples direction uniformly on sphere relative to omega_in. [G] Assumes isotropic phase function.
    u1, u2 = random.random(), random.random()
    cos_theta = 2.0 * u1 - 1.0
    sin_theta = math.sqrt(max(0.0, 1.0 - cos_theta * cos_theta))
    phi = 2.0 * math.pi * u2
    if abs(omega_in[2]) < 0.999:
        up = (0.0, 0.0, 1.0)
    else:
        up = (1.0, 0.0, 0.0)
    v1 = normalize(cross(omega_in, up))
    v2 = cross(v1, omega_in)
    return (v1[0]*sin_theta*math.cos(phi) + v2[0]*sin_theta*math.sin(phi) + omega_in[0]*cos_theta,
            v1[1]*sin_theta*math.cos(phi) + v2[1]*sin_theta*math.sin(phi) + omega_in[1]*cos_theta,
            v1[2]*sin_theta*math.cos(phi) + v2[2]*sin_theta*math.sin(phi) + omega_in[2]*cos_theta)

def normalize(v):
    length = math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)
    return (v[0]/length, v[1]/length, v[2]/length)

def cross(a, b):
    return (a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0])

def forward_path_tracing(media, light, detector, N):
    total_contribution = 0.0
    for _ in range(N):
        x_curr = light.position
        omega_curr = sample_uniform_sphere()
        L_e = light.emission(x_curr, omega_curr)
        prod_varpi = 1.0
        contribution = 0.0

        while True:
            beta = media.extinction_coefficient(x_curr)
            tau = sample_exponential()
            l_b = solve_transmittance(beta, tau)
            x_next = (x_curr[0] + l_b*omega_curr[0], x_curr[1] + l_b*omega_curr[1], x_curr[2] + l_b*omega_curr[2])

            if not media.contains(x_next):
                break

            if detector.hits(x_next, omega_curr):
                W_d = detector.response(x_next)
                contribution += L_e * W_d * prod_varpi
                break

            beta_s = media.scattering_coefficient(x_next)
            varpi = beta_s / beta
            prod_varpi *= varpi

            omega_next = sample_phase_direction(omega_curr)
            x_curr = x_next
            omega_curr = omega_next

        total_contribution += contribution
    return (4.0 * math.pi / N) * total_contribution
```

## Subtopics

### [Inverse Rendering Optimization](24007-inverse-rendering-optimization.md)
Inverse Rendering Optimization is an optimization framework that retrieves unknown scene parameters $\mathcal{M}$ (such as extinction coefficients or BRDFs) by minimizing the appearance loss between forward model predictions and ground-truth measurements. It differs from standard forward path tracing by computing gradients of the rendering equation with respect to scene parameters, enabling iterative refinement of the scene model rather than just estimating radiance.

### Local Estimation
Local Estimation is a variance reduction technique for Monte Carlo estimation in large 3D domains where reaching a small detector is a rare event [S1, unofficial]. It sends an imaginary ray to the detector at each scattering event and multiplies the path contribution by the probability that light scatters directly to the detector without further interaction [S1, unofficial]. At each scattering event $b$ along the path, the local estimation term $P_{\text{le}}$ is calculated using the direction to the detector and the current scattering angle [S1, unofficial]. The local estimation probability density is $P_{\text{le}}(\mathbf{x}_b, \theta_{b,d}) = f_p(\mathbf{x}_b, \cos \theta_{b,d}) T(\mathbf{x}_b, \mathbf{x}_d) G(\mathbf{x}_b, \mathbf{x}_d)$ [S1, unofficial]. The modified estimator with local estimation is $I_d \approx \frac{4\pi}{N} \sum_{i=1}^N L_e(\mathbf{x}_0, \boldsymbol{\omega}_0^{(i)}) Q_d(\bar{\mathbf{x}}^i)$, where $Q_d(\bar{x}) = \sum_{b=1}^{B-1} \prod_{b'=1}^b \varpi(x_{b'}^{(i)}) P_{\text{le}}(x_{b'}^{(i)}, \theta_{b,d}^{(i)}) W_d(x_d, x_{b'}^{(i)})$ [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [S1, unofficial]
*   **Memory Complexity:** Not given in the sources. [S1, unofficial]
*   **Strengths:** Not given in the sources. [S1, unofficial]
*   **Limitations:** Not given in the sources. [S1, unofficial]
*   **When to use:** Not given in the sources. [S1, unofficial]
*   **When not to use:** Not given in the sources. [S1, unofficial]

## Background
Forward Path Tracing for Participating Media is based on the traditional path tracing algorithm for participating media described by Veach [1997] and Kajiya [1986] [S1, unofficial]. It is a fundamental method in computer graphics for simulating light transport in participating media such as fog, smoke, and clouds [S1, unofficial].

## Sources
[S1] Accelerating Inverse Rendering By Using a GPU and Reuse of Light Paths, https://doi.org/10.48550/arxiv.2110.00085, fetched 2026-10-26 (unofficial)
