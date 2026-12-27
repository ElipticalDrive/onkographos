# Coefficient Definitions

Also called: RTE derivation and components, Radiative Transfer Equation (RTE) derivation and components, Radiative Transfer Equation components, Total absorption coefficient, Total emission coefficient

## Overview

This article defines the physical coefficients and terms required to formulate the Radiative Transfer Equation (RTE) for participating media [S2, unofficial]. It distinguishes between true absorption/emission and scattering contributions, defining the total extinction coefficient $\mu_t$ and the source term $Q$ [S2, unofficial]. While the [Emission-Absorption Model](927-emission-absorption-model.md) solves for radiance along a ray, this article provides the local differential definitions of $\mu_t$, $\mu_e$, $\mu_s$, and the phase function $\phi$ that govern the rate of change of radiance [S2, unofficial].

## How it works

### Inputs and Outputs
Inputs: Position $\mathbf{x}$, direction $\omega$, wavelength $\lambda$ (often omitted in notation if constant), density $\rho(\mathbf{x})$, cross-sections $\sigma_s, \sigma_a, \sigma_e$, emitted radiance $L^e$, incident radiance field $L(\mathbf{x}, \omega_i)$ [S2, unofficial]. Outputs: Coefficients $\mu_t, \mu_s, \mu_a, \mu_e$, transmittance $\tau(s)$, phase function $\phi$, source term $Q(s, \omega_o)$, and the differential radiance change $\frac{dL}{ds}$ [S2, unofficial].

### Data Structures and Layout
The coefficients are scalar fields defined over the volume [S2, unofficial]. Not given in the sources.

### Definitions and Formulas

#### 1. Density and Cross-Sections
The number density of particles is $\rho$ (particles per unit volume) [S2, unofficial]. The interaction probability is governed by cross-sections $\sigma$ (area per particle): $\sigma_s$ (scattering), $\sigma_a$ (absorption), and $\sigma_e$ (emission) [S2, unofficial].

#### 2. Scattering Coefficient ($\mu_s$)
The scattering coefficient represents the change in radiance due to outscattering [S2, unofficial]. It is defined as:
$$ \mu_s = \rho \sigma_s \quad \text{[S2, unofficial]} $$
Units: $1/\text{m}$. The differential change in radiance due to outscattering is:
$$ \frac{dL}{ds} = -\mu_s L = -\rho \sigma_s L \quad \text{[S2, unofficial]} $$

#### 3. Absorption Coefficient ($\mu_a$)
The absorption coefficient represents the loss of radiance due to true absorption [S2, unofficial]. It is defined as:
$$ \mu_a = \rho \sigma_a \quad \text{[S2, unofficial]} $$
Units: $1/\text{m}$. The differential change in radiance due to absorption is:
$$ \frac{dL}{ds} = -\mu_a L \quad \text{[S2, unofficial]} $$

#### 4. Emission Coefficient ($\mu_e$)
Emissive particles are modeled as heated black bodies that emit radiance $L^e$ and absorb incident energy [S2, unofficial]. The emission coefficient is:
$$ \mu_e = \rho \sigma_e \quad \text{[S2, unofficial]} $$
Units: $1/\text{m}$. The change in radiance due to emission is:
$$ \frac{dL}{ds} = \mu_e L^e - \mu_e L \quad \text{[S2, unofficial]} $$

#### 5. Total Extinction Coefficient ($\mu_t$)
The total extinction coefficient combines all processes that remove radiance from the current direction [S2, unofficial]. It is defined as:
$$ \mu_t = \mu_s + \mu_a + \mu_e \quad \text{[S2, unofficial]} $$
Some sources define a total absorption coefficient $\chi = \kappa + \sigma$ (where $\kappa$ is true absorption and $\sigma$ is scattering) [S1, unofficial], which corresponds to $\mu_a + \mu_s$ in the notation of [S2, unofficial]. The differential equation for extinction is:
$$ \frac{d}{ds}L(s) = -\mu_t(s)L(s) \quad \text{[S2, unofficial]} $$

#### 6. Transmittance ($\tau$)
Transmittance is the dimensionless quantity measuring energy transmitted through a slab without scattering or absorption [S2, unofficial]. It is the solution to the extinction differential equation:
$$ \tau(s) = \exp\left(-\int_0^s \mu_t(t) dt\right) \quad \text{[S2, unofficial]} $$
In a homogeneous medium (constant $\mu_t$):
$$ \tau(s) = \exp(-\mu_t s) \quad \text{[S2, unofficial]} $$

#### 7. Free-Flight Distribution and Mean Free Path
The probability density function (PDF) for the distance $s$ to the next interaction is:
$$ p(s) = \mu_t(s) \exp\left(-\int_0^s \mu_t(t) dt\right) \quad \text{[S2, unofficial]} $$
In a homogeneous medium:
$$ p(s) = \mu_t \exp(-\mu_t s) \quad \text{[S2, unofficial]} $$
The mean free path $\bar{l}$ is the expected value of this distribution:
$$ \bar{l} = E[p(s)] = \frac{1}{\mu_t} \quad \text{[S2, unofficial]} $$

#### 8. Phase Function ($\phi$)
The phase function $\phi(\omega_o | \omega_i)$ is the PDF for the scattering direction $\omega_o$ given an incoming direction $\omega_i$ [S2, unofficial]. It satisfies:
$$ \int_{4\pi} \phi(\omega_o | \omega_i) d\omega_o = 1 \quad \forall \omega_i \quad \text{[S2, unofficial]} $$
Units: $1/\text{sr}$. It describes the angular redistribution of light due to scattering [S2, unofficial].

#### 9. Inscattering
The increase in radiance due to photons scattered from other directions into $\omega_o$ is:
$$ \frac{d}{ds} L(s, \omega_o) = \mu_s(s) \int_{4\pi} \phi(\omega_o | \omega_i) L(s, \omega_i) d\omega_i \quad \text{[S2, unofficial]} $$

#### 10. Source Term ($Q$)
The source term combines emission and inscattering:
$$ Q(s, \omega_o) = \mu_e(s) L^e(s, \omega_o) + \mu_s(s) \int_{4\pi} \phi(\omega_o | \omega_i) L(s, \omega_i) d\omega_i \quad \text{[S2, unofficial]} $$

#### 11. Radiative Transfer Equation (RTE)
Combining extinction and the source term, the RTE is:
$$ \frac{dL}{ds}(s, \omega_o) = -\mu_t(s)L(s, \omega_o) + Q(s, \omega_o) \quad \text{[S2, unofficial]} $$
Expanded:
$$ \frac{dL}{ds}(s, \omega_o) = -\mu_t(s)L(s, \omega_o) + \mu_e(s)L^e(s, \omega_o) + \mu_s(s) \int_{4\pi} \phi(\omega_o | \omega_i) L(s, \omega_i) d\omega_i \quad \text{[S2, unofficial]} $$

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_coefficients(density: float, sigma_s: float, sigma_a: float, sigma_e: float) -> dict:
    mu_s = density * sigma_s
    mu_a = density * sigma_a
    mu_e = density * sigma_e
    mu_t = mu_s + mu_a + mu_e
    return {"mu_s": mu_s, "mu_a": mu_a, "mu_e": mu_e, "mu_t": mu_t}

def compute_transmittance(mu_t: float, distance: float) -> float:
    return math.exp(-mu_t * distance)

def compute_source_term(mu_e: float, L_e: float, mu_s: float, inscattering_integral: float) -> float:
    return mu_e * L_e + mu_s * inscattering_integral

def solve_rte_step(mu_t: float, Q: float, L_current: float, ds: float) -> float:
    dL_ds = -mu_t * L_current + Q
    return L_current + dL_ds * ds
```

### Edge Cases and Pitfalls
*   **Zero Density**: If $\rho=0$, all coefficients are zero, $\mu_t=0$, and transmittance is 1 [S2, unofficial].
*   **Homogeneous vs. Inhomogeneous**: The simplified transmittance $\exp(-\mu_t s)$ is only valid if $\mu_t$ is constant; for inhomogeneous media, the integral $\int_0^s \mu_t(t) dt$ must be evaluated numerically [S2, unofficial].
*   **Phase Function Normalization**: The phase function must integrate to 1 over the sphere [S2, unofficial].

## Operating characteristics

Time and memory complexity: Not given in the sources. Measured performance: Not given in the sources. Strengths and limitations: Not given in the sources. When to use/not use: Not given in the sources.

## Background

The Radiative Transfer Equation (RTE) was first formulated by Chandrasekhar in 1960 [S2, unofficial]. It is a fundamental equation in astrophysics and atmospheric science [S2, unofficial]. In computer graphics, it has been adapted for volume rendering to simulate effects like smoke, fire, and clouds [S2, unofficial]. The specific decomposition into $\mu_s, \mu_a, \mu_e$ and the inclusion of emission as a black-body process are detailed in [S2, unofficial]. The notation $\chi = \kappa + \sigma$ for total absorption is found in [S1, unofficial].

## Sources

[S1] Volume Rendering Mathematical Models and Algorithmic Aspects, https://core.ac.uk/works/16970577, fetched 2026-10-29 (unofficial)
[S2] Efficient Simulation of Spectral Light Transport in Dense Participating Media and Granular Materials, https://doi.org/10.5445/ir/1000080080, fetched 2026-10-31 (unofficial)
