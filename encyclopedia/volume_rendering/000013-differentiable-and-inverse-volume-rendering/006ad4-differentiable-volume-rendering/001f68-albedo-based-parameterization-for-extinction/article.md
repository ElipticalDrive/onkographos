# Albedo-based Parameterization for Extinction

Also called: Albedo/Sigma_t Decoupling

## Overview
This method decouples the scattering coefficient from the extinction coefficient by parameterizing the medium using a visual albedo volume and the total extinction coefficient ($\sigma_t$), rather than the traditional scattering ($\sigma_s$) and extinction ($\sigma_t$) pair [S1, unofficial]. It solves the numerical instability that arises in differentiable volume rendering when optimizing $\sigma_s$ and $\sigma_t$ independently, specifically where the derivative of the rendering integral with respect to $\sigma_s$ involves a division by $\sigma_t$ that becomes singular as extinction approaches zero [S1, unofficial]. By keeping the albedo (a bounded visual quantity) and $\sigma_t$ as the independent parameters, the optimization gradients remain stable across the entire domain [S1, unofficial].

## How it works
The method replaces the standard physical parameterization ($\sigma_s, \sigma_t$) with a visual parameterization (albedo, $\sigma_t$) [S1, unofficial]. The relationship between the physical and visual parameters is defined by the single-scattering albedo [G].
$$
\text{albedo} = \frac{\sigma_s}{\sigma_t}
$$
Consequently, the scattering coefficient is derived as [G].
$$
\sigma_s = \text{albedo} \cdot \sigma_t
$$

**Inputs and Outputs:**
*   **Input:** A scene definition specifying either an albedo volume or a direct $\sigma_s$ volume (mutually exclusive), and a $\sigma_t$ volume [S1, unofficial].
*   **Output:** The rendered color $\hat{C}(\mathbf{r})$ and the gradients with respect to the differentiable parameters (albedo and $\sigma_t$) [S1, unofficial].

**Data Structures:**
The medium stores parameterization flags to indicate differentiability [S1, unofficial].
*   `ParamFlags::Differentiable`: Applied to the albedo volume and the $\sigma_t$ volume when albedo parameterization is active [S1, unofficial].
*   `ParamFlags::NonDifferentiable`: Applied to any scaling factors [S1, unofficial].
*   The scattering coefficient $\sigma_s$ is not stored as a primary differentiable parameter but is computed on-the-fly or queried via a specific accessor [S1, unofficial].

**Steps:**
1.  **Scene Setup:** The user defines the medium using either the albedo volume or the $\sigma_s$ volume. The plugin enforces that these two are mutually exclusive [S1, unofficial].
2.  **Parameter Registration:** The traverse function exposes whichever parameterization the scene provided (never both) alongside $\sigma_t$, marking them `ParamFlags::Differentiable`, while scale is marked `NonDifferentiable` [S1, unofficial].
3.  **Ray Traversal:** During DDA or delta tracking traversal, the integrator queries the medium for interaction properties [S1, unofficial].
4.  **Coefficient Query:** The integrator requests $\sigma_s$ for the current sample point. The medium provides $\sigma_s$ by computing $\text{albedo}(\mathbf{x}) \cdot \sigma_t(\mathbf{x})$ if the albedo parameterization is active [S1, unofficial].
5.  **Gradient Propagation:** Gradients flow back into the albedo and $\sigma_t$ volumes. The system avoids computing gradients through the division $\sigma_s / \sigma_t$ explicitly in the backward pass by treating albedo and $\sigma_t$ as the base variables [S1, unofficial].

**Pitfalls and Edge Cases:**
*   **Singularity at Zero Extinction:** Rebuilding $\sigma_s$ and $\sigma_t$ from albedo and $\sigma_t$ in the backward pass or during intermediate calculations can result in $0/0$ indeterminacies wherever $\sigma_t$ vanishes [S1, unofficial].
*   **Solution:** Use `Medium::get_albedo` for direct albedo lookups. This is both computationally cheaper and numerically better-conditioned than reconstructing coefficients [S1, unofficial].
*   **Mutual Exclusivity:** The system does not allow simultaneous definition of albedo volume and direct $\sigma_s$ volume; the plugin enforces this constraint [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
DIFFERENTIABLE = 1
NON_DIFFERENTIABLE = 0

class Medium:
    def __init__(self, albedo_volume=None, sigma_t_volume=None, sigma_s_volume=None):
        # Mutual exclusivity enforced by the plugin [S1, unofficial]
        if albedo_volume is not None and sigma_s_volume is not None:
            raise ValueError("Albedo volume and sigma_s volume are mutually exclusive")
        self.albedo_volume = albedo_volume
        self.sigma_t_volume = sigma_t_volume
        self.sigma_s_volume = sigma_s_volume
        # Register differentiable parameters as exposed by traverse [S1, unofficial]
        if albedo_volume is not None:
            self.param_flags = {'albedo': DIFFERENTIABLE, 'sigma_t': DIFFERENTIABLE}
        else:
            self.param_flags = {'sigma_s': DIFFERENTIABLE, 'sigma_t': DIFFERENTIABLE}

    def get_sigma_s(self, position):
        # Integrator always queries sigma_s [S1, unofficial]
        if self.albedo_volume is not None:
            a = self.albedo_volume.sample(position)
            t = self.sigma_t_volume.sample(position)
            return a * t
        else:
            return self.sigma_s_volume.sample(position)

    def get_albedo(self, position):
        # Direct albedo lookup is cheaper and better-conditioned [S1, unofficial]
        if self.albedo_volume is not None:
            return self.albedo_volume.sample(position)
        else:
            s = self.sigma_s_volume.sample(position)
            t = self.sigma_t_volume.sample(position)
            if t == 0:
                return 0.0  # Handle singularity [G]
            return s / t
```

## Subtopics

### [Subsurface Scattering Parameter Conversion](2660-subsurface-scattering-parameter-conversion.md)
Converts artistic subsurface scattering parameters—specifically visual albedo and scattering distance—into physical macroscopic attenuation ($\sigma_t$) and scattering ($\sigma_s$) coefficients for a homogeneous medium. It solves the problem that visual appearance does not map linearly to physical scattering coefficients, which are non-intuitive for artists. It builds on this method by providing the specific numerical conversion required to instantiate the albedo/distance parameterization in a path tracer.

## Operating characteristics
*   **Stability:** Significantly more stable than optimizing $\sigma_s$ and $\sigma_t$ directly, particularly in regions of low extinction where $\sigma_s / \sigma_t$ derivatives become unstable [S1, unofficial].
*   **Performance:** Using `Medium::get_albedo` for direct lookups is cheaper than reconstructing coefficients [S1, unofficial].
*   **Limitations:** Requires the scene to be authored with the albedo parameterization in mind; cannot mix with direct $\sigma_s$ definition [S1, unofficial].

## Background
This parameterization strategy is implemented in the Mitsuba 3 renderer, specifically within a review branch focusing on sample matching for extinction gradients [S1, unofficial]. It follows the implementation details of the Differential Diffusion Theory (DRT) approach, which pairs albedo with $\sigma_t$ to decouple the parameters for stable optimization [S1, unofficial]. The method was introduced to address the instability of gradients in differentiable volume rendering when extinction approaches zero [S1, unofficial].

## Sources
[S1] Sample matching for extinction gradients (review branch), https://github.com/AuroraRyan0301/mitsuba3/pull/1, fetched 2026-10-26 (unofficial)
