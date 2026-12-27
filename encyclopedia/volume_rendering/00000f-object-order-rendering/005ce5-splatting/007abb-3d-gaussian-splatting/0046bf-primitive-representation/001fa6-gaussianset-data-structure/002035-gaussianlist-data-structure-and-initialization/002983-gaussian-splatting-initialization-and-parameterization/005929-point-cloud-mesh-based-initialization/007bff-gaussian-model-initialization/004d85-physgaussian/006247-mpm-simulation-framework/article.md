# MPM Simulation Framework

Also called: Material Point Method

## Overview
The MPM Simulation Framework is a physics-based simulation method used within PhysGaussian to model the deformation of materials such as plasticine, Newtonian fluids, non-Newtonian fluids, and sand [S1, unofficial]. It solves the problem of simulating complex continuum mechanics by tracking deformation gradients on particles and applying constitutive models to compute internal forces [S1, unofficial].

## How it works
**Inputs and Outputs:** Not given in the sources [S1, unofficial].

**Data Structures:** Not given in the sources [S1, unofficial].

**Core Algorithm Steps:**
1. Track deformation gradient $\mathbf{F}$ on MPM particles to measure distortion compared to the initial state [S1, unofficial].
2. Calculate Cauchy stress $\mathbf{T}$ using the specific constitutive model based on $\mathbf{F}$ [S1, unofficial].
3. For plasticity, constrain $\mathbf{F}$ within an elastic region [S1, unofficial].
4. Apply return mapping $Z(\mathbf{F})$ to pull $\mathbf{F}$ back onto the yield surface if it exceeds the elastic region [S1, unofficial].

**Formulas and Parameters:**
*   **Neo-Hookean Elasticity:** $\mathbf{T} = \mu(\mathbf{F}\mathbf{F}^T) + (\lambda \log(J) - \mu)\mathbf{I}$, where $J = \det(\mathbf{F})$ [S1, unofficial]. Lame parameters $\mu, \lambda$ relate to Young’s modulus $E$ and Poisson’s ratio $\nu$ by $\mu = \frac{E}{2(1+\nu)}$ and $\lambda = \frac{\nu E}{(1+\nu)(1-2\nu)}$ [S1, unofficial].
*   **StVK + von-Mises Plasticity:** $\mathbf{T} = \mathbf{U}(2\mu\mathbf{\epsilon} + \lambda \text{Tr}(\mathbf{\epsilon}))\mathbf{U}^T$, with $\mathbf{F} = \mathbf{U}\mathbf{\Sigma}\mathbf{V}$ (SVD) and $\mathbf{\epsilon} = \log(\mathbf{\Sigma})$ (Hencky strain) [S1, unofficial]. Yield condition: $\delta\gamma = \|\hat{\mathbf{\epsilon}}\| - \frac{\tau_Y}{2\mu} > 0$, where $\hat{\mathbf{\epsilon}}$ is the normalized Hencky strain and $\tau_Y$ is the yield stress [S1, unofficial].
*   **Viscoplastic Model:** $\hat{\mu} = \frac{\text{Tr}(\mathbf{\Sigma}^2)}{d}$, $\mathbf{s} = 2\hat{\mu}\hat{\mathbf{\epsilon}}$, $\hat{s} = \|\mathbf{s}\| - \frac{\eta}{1 + 2\hat{\mu}\Delta t}$, where $d$ is dimension, $\eta$ is viscosity, $\Delta t$ is time step [S1, unofficial].
*   **Sand Drucker-Prager:** Yielding criteria: $\text{tr}(\mathbf{\epsilon}) > 0$ or $\delta\gamma = \|\hat{\mathbf{\epsilon}}\| + \alpha \frac{(d\lambda + 2\mu)\text{tr}(\mathbf{\epsilon})}{2\mu} > 0$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def simulate_mpm_step(particles, constitutive_model, dt):
    """
    Updates particle deformation gradients and computes stress based on the selected constitutive model.
    particles: list of objects with attributes F, mu, lam, d, tau_Y, eta, alpha
    constitutive_model: string identifier
    dt: time step
    """
    for p in particles:
        F = p.F
        mu = p.mu
        lam = p.lam
        d = p.d
        tau_Y = p.tau_Y
        eta = p.eta
        alpha = p.alpha

        # SVD decomposition of F
        U, Sigma, Vt = np.linalg.svd(F)
        epsilon = np.log(Sigma)  # Hencky strain (diagonal matrix)
        epsilon_norm = np.linalg.norm(epsilon)
        epsilon_hat = epsilon / epsilon_norm if epsilon_norm > 0 else epsilon

        if constitutive_model == "neo_hookean":
            J = np.linalg.det(F)
            T = mu * (F @ F.T) + (lam * np.log(J) - mu) * np.eye(d)
            p.F = F
            p.stress = T

        elif constitutive_model == "stvk_von_mises":
            T = U @ (2 * mu * epsilon + lam * np.trace(epsilon) * np.eye(d)) @ U.T
            delta_gamma = epsilon_norm - tau_Y / (2 * mu)
            if delta_gamma > 0:
                # Return mapping Z(F) pulls F back to yield surface [G]
                p.F = U @ np.exp(epsilon_hat - delta_gamma * epsilon_hat) @ Vt
            else:
                p.F = F
            p.stress = T

        elif constitutive_model == "viscoplastic":
            mu_hat = np.trace(Sigma**2) / d
            s = 2 * mu_hat * epsilon_hat
            s_hat = np.linalg.norm(s) - eta / (1 + 2 * mu_hat * dt)
            # Source text for return mapping is garbled; implementation omitted [G]
            if s_hat > 0:
                pass  # Return mapping Z(F) not fully specified
            else:
                p.F = F
            # Stress calculation for viscoplastic not explicitly detailed in source [G]
            p.stress = T

        elif constitutive_model == "sand_drucker_prager":
            T = U @ (2 * mu * epsilon + lam * np.trace(epsilon) * np.eye(d)) @ U.T
            delta_gamma = epsilon_norm + alpha * ((d * lam + 2 * mu) * np.trace(epsilon)) / (2 * mu)
            if delta_gamma > 0:
                # Sand return mapping not fully specified in source [G]
                pass
            else:
                p.F = F
            p.stress = T

    return particles
```

**Edge Cases and Pitfalls:**
*   **Precision:** SVD decomposition for $\mathbf{F}$ can be numerically unstable if $\mathbf{F}$ is near singular [G].
*   **Boundaries:** Boundary conditions must be handled carefully to prevent particle explosion or unrealistic penetration [G].
*   **Degenerate Input:** Zero volume or mass particles should be ignored or handled with guards [G].

## Subtopics

### [Neo-Hookean Elasticity](21557-neo-hookean-elasticity.md)
Neo-Hookean elasticity is a constitutive model for elastic objects using Cauchy stress defined by the deformation gradient $\mathbf{F}$. It is distinguished from linear elasticity by its finite strain formulation and from plasticity models by its reversible, energy-conserving nature. The Cauchy stress is defined by $\mathbf{T} = \mu(\mathbf{F}\mathbf{F}^T) + (\lambda \log(J) - \mu)\mathbf{I}$, where $J = \det(\mathbf{F})$. Lame parameters $\mu, \lambda$ are related to Young’s modulus $E$ and Poisson’s ratio $\nu$ by $\mu = \frac{E}{2(1+\nu)}$ and $\lambda = \frac{\nu E}{(1+\nu)(1-2\nu)}$.

### StVK + von-Mises Plasticity Model
Simulates plasticine using St.Venant-Kirchhoff (StVK) constitutive model combined with von-Mises plastic return mapping [S1, unofficial]. The stress is defined by $\mathbf{T} = \mathbf{U}(2\mu\mathbf{\epsilon} + \lambda \text{Tr}(\mathbf{\epsilon}))\mathbf{U}^T$, where $\mathbf{F} = \mathbf{U}\mathbf{\Sigma}\mathbf{V}$ is the SVD of deformation gradient $\mathbf{F}$, and $\mathbf{\epsilon} = \log(\mathbf{\Sigma})$ is the Hencky strain [S1, unofficial]. The von-Mises yielding condition is $\delta\gamma = \|\hat{\mathbf{\epsilon}}\| - \frac{\tau_Y}{2\mu} > 0$, where $\hat{\mathbf{\epsilon}}$ is the normalized Hencky strain and $\tau_Y$ is the yield stress [S1, unofficial]. If $\delta\gamma > 0$, the deformation gradient is projected back onto the yield surface via return mapping $Z(\mathbf{F})$ [S1, unofficial].

### Viscoplastic Model
Models non-Newtonian fluid with yield stress using a viscoplastic model (Yue et al., 2015) with von-Mises criteria for the elastic region [S1, unofficial]. Define $\hat{\mu} = \frac{\text{Tr}(\mathbf{\Sigma}^2)}{d}$, $\mathbf{s} = 2\hat{\mu}\hat{\mathbf{\epsilon}}$, $\hat{s} = \|\mathbf{s}\| - \frac{\eta}{1 + 2\hat{\mu}\Delta t}$, where $d$ is dimension, $\eta$ is viscosity, $\Delta t$ is time step [S1, unofficial]. Return mapping $Z(\mathbf{F})$: If $\delta\gamma \le 0$, $Z(\mathbf{F}) = \mathbf{F}$ [S1, unofficial]. Otherwise, $Z(\mathbf{F}) = \mathbf{U} \exp(\frac{1}{2\mu}\hat{\mathbf{\epsilon}} + \frac{1}{d}\text{Tr}(\mathbf{\epsilon})\mathbf{I}) \mathbf{V}^T$ [S1, unofficial].

### Sand Drucker-Prager
Simulates granular materials using Drucker-Prager yield criteria with an underlying StVK constitutive model [S1, unofficial]. The yielding criteria is defined by $\text{tr}(\mathbf{\epsilon}) > 0$ or $\delta\gamma = \|\hat{\mathbf{\epsilon}}\| + \alpha \frac{(d\lambda + 2\mu)\text{tr}(\mathbf{\epsilon})}{2\mu} > 0$ [S1, unofficial].

## Operating characteristics
Not given in the sources [S1, unofficial].

## Background
The Material Point Method (MPM) is a continuum mechanics simulation technique [S1, unofficial]. The specific implementation details and constitutive models described here are from the PAC-NeRF paper, which integrates MPM with neural radiance fields for physics-augmented system identification [S1, unofficial]. The paper references foundational works on graph networks for physics simulation, continuum foam, and video-guided fluid simulation [S1, unofficial].

## Sources
[S1] PAC-NeRF: Physics Augmented Continuum Neural Radiance Fields for Geometry-Agnostic System Identification, https://arxiv.org/abs/2303.05512v1, fetched 2026-10-26 (unofficial)
