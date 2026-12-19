# Radiative Transfer and Integral Equation Solvers


## Overview
This family encompasses deterministic and semi-analytical methods for solving the Radiative Transfer Equation (RTE) to compute light transport in participating media [G]. Unlike stochastic methods (e.g., [Monte Carlo Sampling and Estimation](14519-monte-carlo-sampling-and-estimation.md)) that rely on random sampling, these methods formulate the transport problem as a deterministic system of equations—either integral, differential, or algebraic—and solve them using numerical analysis techniques [G]. They are distinguished from [Single Scattering Approximations](5340-single-scattering-approximations.md) by their ability to explicitly handle multiple scattering events through iterative or global solution strategies, and from [Photon-based Methods](5620-photon-based-methods.md) by their direct computation of the radiance field rather than particle histories [G].

## Shared principles
All methods in this family are derived from the conservation of energy for a differential cylinder of light passing through a medium [G]. They share the following core definitions and mechanisms:

**1. Fundamental Interactions**
Any volumetric effect is composed of three fundamental characteristics [G]:
*   **Absorption:** The loss of radiant energy along a ray due to energy conversion (e.g., to heat). It is described by the absorption coefficient $\sigma_a$ (units: $m^{-1}$) [G].
*   **Emission:** The addition of radiant energy where the medium is luminous (e.g., flames). It is described by the emissive term $L_e(\mathbf{p}, \boldsymbol{\omega})$, representing radiance emitted per unit length [G].
*   **Scattering:** The redirection of light rays upon collision with particles. It is split into:
    *   *In-scattering:* Light from other directions reflected into the view ray [G].
    *   *Out-scattering:* Light from the view ray reflected away [G].
In most lighting calculations, out-scattering is folded into the **extinction** term because its net effect on the view ray is identical to absorption [G].

**2. Notation**
*   $\mathbf{p}$: Position of interaction.
*   $\boldsymbol{\omega}$: Ray direction (unit vector).
*   $L$: Radiance quantity.
*   $L_i$: Incoming radiance.
*   $L_o$: Outgoing radiance.
*   $\sigma_t$: Total extinction coefficient, $\sigma_t = \sigma_a + \sigma_s$ [G].

**3. Differential Forms**
The change in radiance $dL$ over a differential path length $dt$ is governed by the balance of loss and gain terms [G]:
*   **Absorption Model:** $dL = -\sigma_a L_i dt$ [G].
*   **Emission Model:** $dL = \sigma_e dt$ (where $\sigma_e$ is the emission coefficient) [G].
*   **General RTE:** Combines extinction (loss) and source terms (gain from emission and in-scattering) [G].

**4. Transmittance**
The fraction of light surviving transmission through a medium is defined by the Beer-Lambert law [G]:
$$ T = e^{-\tau} $$
where $\tau$ is the optical depth (integrated extinction) [G].

## Subtopics

### [Discrete Ordinates Method](1046-discrete-ordinates-method.md)
The Discrete Ordinates Method (DOM) solves the Radiative Transfer Equation (RTE) by discretizing the continuous solid angle of directions into a finite set of $M$ discrete bins. Unlike the [Principal-Ordinates Propagation](4121-principal-ordinates-propagation.md) which tracks specific rays, or [Spherical Harmonics and Spherical Gaussians for Radiance Transfer](5599-spherical-harmonics-and-spherical-gaussians-for-radiance-tra.md) which uses global basis functions, DOM approximates the angular intensity distribution using local directional bins. It differs from the [Multiple Scattering Model (Integral Equation)](1177-multiple-scattering-model-integral-equation.md) by avoiding the explicit computation of dense form factors between all voxel pairs, instead using iterative flux propagation. A primary drawback is the "ray effect," where energy propagates in narrow beams along discrete directions, missing regions between them.

### [Multiple Scattering Model (Integral Equation)](1177-multiple-scattering-model-integral-equation.md)
The Multiple Scattering Model (Integral Equation) is a physically based illumination model that computes the radiance arriving at a pixel by integrating light contributions along a ray, explicitly accounting for emission, absorption, and multiple scattering events. It solves the problem of determining the intensity $I(X, \omega)$ at every point $X$ and direction $\omega$ within a participating medium. Unlike single-scattering approximations or differential solvers that may neglect angular complexity, this model formulates the radiative transfer as a Fredholm integral equation of the second kind, where the unknown radiance appears on both sides of the equation. This distinguishes it from its siblings, such as the [Differential Form of RTE](4803-differential-form-of-rte.md) which uses local derivatives, and the [Monte Carlo Method for Multiple Scattering](1940-monte-carlo-method-for-multiple-scattering.md) which uses stochastic sampling, by providing a deterministic, global integral formulation that requires iterative or expansion-based solution methods [G].

### [Jacobi Iterative Method for Diffusion](4382-jacobi-iterative-method-for-diffusion.md)
This method solves the discrete diffusion equation and its differential counterpart to compute diffusion radiance ($L_d^0$), its derivative ($\partial_\pi L_d^0$), first-order radiance ($\vec{L}_1^d$), and its derivative ($\partial_\pi \vec{L}_1^d$). It sets itself apart from sibling methods by operating on a grid-based iterative solver for the diffusion approximation rather than discrete angular directions.

### [Sparse Linear System Solver for Wave Propagation](4718-sparse-linear-system-solver-for-wave-propagation.md)
This method solves for forward and backward acoustic wave amplitudes in a layered medium by formulating the coupled wave equations as a sparse linear system $A\mathbf{x} = \mathbf{b}$. It captures multiple internal reflections and transmissions at voxel boundaries defined by acoustic impedance contrasts. Unlike integral equation solvers that approximate scattering over volumes, this approach models wave propagation along straight-line ray paths through discrete interfaces.

### [Differential Form of RTE](4803-differential-form-of-rte.md)
The Differential Form of the Radiative Transfer Equation (RTE) provides an analytical method to compute gradients of radiance with respect to medium parameters by differentiating the continuous integral forms directly. It solves the problem of efficient gradient computation in differentiable rendering by replacing automatic differentiation on discrete ray-marching loops with closed-form expressions for transmittance and single-scattering derivatives.

### [Spherical Harmonics and Spherical Gaussians for Radiance Transfer](5599-spherical-harmonics-and-spherical-gaussians-for-radiance-tra.md)
Spherical Harmonics (SH) and Spherical Gaussians (SG) are approximation methods for radiance transfer used in real-time or long-rendering scenarios to avoid expensive on-the-fly calculations of the light transport equation. They approximate the incident radiance field using Spherical Radial Basis Functions (SRBFs), which are then convolved with the Bidirectional Reflectance Distribution Function (BRDF). SH is preferred for diffuse or rough surfaces, while SG is used for higher-frequency glossy terms or unified frameworks handling all-frequency shadows.

### [Differential Radiative Transfer](7879-differential-radiative-transfer.md)
Differential Radiative Transfer (DRTE) is a framework for computing the total derivative (gradient) of the interior radiance field $L$ with respect to arbitrary scene parameters $\pi$ by differentiating the integral operators in the combined Radiative Transfer Equation (RTE) and Radiance Equation (RE). It solves the problem of obtaining unbiased gradients for volumetric lighting effects, which standard path tracing cannot provide due to discontinuities in visibility and geometry. What sets it apart from its siblings is its rigorous handling of the RTE's transport and collision operators, including boundary integrals arising from geometric discontinuities, whereas methods like [Discrete Ordinates Method](1046-discrete-ordinates-method.md) solve for the radiance itself without differentiation, and [Li et al. 2018a] only considers the RE for reflected/refracted radiance, neglecting the volumetric phenomena governed by the RTE.

### [Ratio Estimator for Volume Scattering](9012-ratio-estimator-for-volume-scattering.md)
The Ratio Estimator is a Monte Carlo integration technique for volumetric light transport that separates the radiance integral into an analytically computed unoccluded term and a numerically estimated ratio of occluded to unoccluded radiance. It solves the problem of accurate shadowing in participating media by allowing existing sampling schemes (such as distance or equidistant sampling) to estimate visibility without bias, asymptotically converging to the correct solution even in multiple scattering scenarios. Unlike approximate moment-based estimators, this method provides an unbiased estimate by explicitly canceling the transmittance component through the ratio of two Monte Carlo estimates.

### [Cloud Radiative Transfer Forward Model Setup](16211-cloud-radiative-transfer-forward-model-setup.md)
This method configures the geometric grid, optical property tables, and solver parameters required to solve the Radiative Transfer Equation (RTE) for cloudy atmospheres. It establishes the spatial discretization and the microphysical scattering models that feed into the numerical solver. It differs from sibling methods by focusing on the setup of the medium and boundary conditions rather than the iterative solution of the transport equation itself [G]. It serves as the prerequisite configuration for [Discrete Ordinates Method](1046-discrete-ordinates-method.md) and other solvers in the family [G].

### [Real Time Single Scattering Effects](20433-real-time-single-scattering-effects.md)
This method provides a real-time algorithm for rendering participating media by computing direct single scattering, indirect single scattering, and volumetric shadows using shadow volumes and spatial coherence. It solves the problem of efficiently rendering light beams and volumetric shadows in dynamic scenes without the high memory cost of voxel-based methods or the sampling artifacts of shadow maps. Unlike its siblings, it integrates all three single-scattering components into a hardware-accelerated pipeline using precomputed 2D lookup tables and stencil buffers.

### [Many-worlds transport](23239-many-worlds-transport.md)
Many-worlds transport is a method for preventing nonsensical scattering and shadowing between multiple potential surfaces along a ray by modeling the interaction with a tenuous volume. It solves the problem of self-shadowing and self-extinction in stochastic surface representations by diluting the density of the interaction volume by a factor of $\varepsilon$. Unlike microflake theory, which uses directionally varying extinction and scattering coefficients from a random distribution of oriented particles, this method adopts a simpler particle model associating a single orientation $\boldsymbol{\beta}(\mathbf{x})$ with every point.

### [Neural Baking with Latent-Space In-Scattering](23398-neural-baking-with-latent-space-in-scattering.md)
Neural Baking with Latent-Space In-Scattering is a rendering method that approximates indirect illumination (high-order scattering) by baking the in-scattering operator $\mathcal{K}$ into a compressed latent space representation of the radiance field. It avoids explicit integration of the Radiative Transfer Equation (RTE) and reduces model complexity compared to direct density-to-radiance mapping. Unlike methods that rely on complex, irregular sampling strategies for general volume mapping, this approach uses implicit baking with a simpler workload to avoid extensive irregular texel access, achieving significant performance gains.

### [Analytic Multiple Scattering PSF Model](23915-analytic-multiple-scattering-psf-model.md)
The Analytic Multiple Scattering PSF Model computes the light field (radiance at any spatial location and direction) resulting from an isotropic point source immersed in a homogeneous, infinite scattering medium. It solves the Radiative Transfer Equation (RTE) for spherically symmetric media to provide an instantaneous, closed-form solution for multiple scattering effects, avoiding the high computational cost of Monte Carlo simulations and the inaccuracies of diffusion approximations in dense or anisotropic media. Unlike diffusion models which assume plane-parallel geometry and linear angular dependence, this model captures concave angular distributions and higher-order scattering terms, achieving less than 3% error against physical experiments and Monte Carlo ground truth.

### [Finite Element Method for Radiative Transfer](24182-finite-element-method-for-radiative-transfer.md)
The Finite Element Method (FEM) for radiative transfer solves the anisotropic radiative transfer equation by discretizing the domain into a mesh, providing fast, approximate solutions to multiple scattering in highly scattering media. Unlike Monte Carlo methods which trace individual photon paths, FEM computes a global solution to the diffusion approximation, making it suitable for scenes with complex geometry and heterogeneous materials where homogeneous assumptions fail. It is distinct from integral equation solvers by operating on the differential form of the transport equation within a spatial mesh rather than integrating over paths [G].

#### Meshless Monte Carlo Radiation Transfer (sMCRT)
- **Definition**: A geometry-based Monte Carlo radiation transfer method that uses signed distance functions to represent model geometry, enabling accurate modeling of smooth curved surfaces without voxels or meshes [S1, abstract only, unofficial].
- **Comparison**: Compared to voxel-based MCRT methods for curved surfaces, sMCRT is up to forty-five times more accurate [S1, abstract only, unofficial]. Compared to voxel models for equivalent scenarios, sMCRT is up to three times faster [S1, abstract only, unofficial].
- **Usage**: Validated for modeling arbitrary complex geometries such as microvascular vessel networks using SDFs [S1, abstract only, unofficial].

#### Analytical trajectory computation
- **Definition**: Closed-form solutions for computing curved photon/ray trajectories in participating media [S2].
- **Parameter**: Applicable only to linear index of refraction profiles along the ray path. Used to validate numerical solvers like RK4 [S2].

#### 2D Radiometric Framework for Participating Media
- **Definition**: A self-contained intrinsic model where light is generated, scattered, and absorbed within a plane, ensuring energy conservation [S3].
- **Step**: When applying Equations (1-3) in 2D: The integration domain $\Omega$ becomes circular instead of spherical; phase functions must be normalized over the circle, not the sphere; $L_o(y_s)$ indicates radiance from the closest curve (2D equivalent of a 3D surface) [S3].
- **Formula**: $L(x, \omega_o) = \int_\Omega f_s(x, \omega_i, \omega_o) L_i(x, \omega_i) d\omega_i$, where $\omega_i$ and $\omega_o$ are directions over the spherical domain $\Omega$ pointing into and out of the point $x$ respectively [S3].
- **Parameter**: $\varepsilon$: A global error tolerance parameter used in the valid radius calculation [S3].
- **Comparison**: In 2D, radiance falls off with inverse distance ($1/r$) instead of inverse squared distance ($1/r^2$) because scattering occurs over angle instead of solid angle [S3].

#### Symplectic Integration for Ray Tracing
- **Definition**: A numerically stable algorithm used to solve Hamilton's equations for ray propagation in heterogeneous refractive media, preferred over Runge-Kutta techniques for longer ray propagation distances due to stability and low error [S4].
- **Formula**: The eikonal equation is rewritten as Hamilton's equations: $\frac{d\mathbf{v}}{ds} = \nabla n(\mathbf{x})$ and $\frac{dx}{ds} = \frac{v}{n(x)}$, where $d\mathbf{s}$ is the infinitesimal arc length, $\mathbf{v}(\mathbf{x}) \equiv \boldsymbol{\omega}(\mathbf{x})/n(\mathbf{x})$ is the vector velocity, $\boldsymbol{\omega}(\mathbf{x})$ is the unit-norm direction vector, and $n(\mathbf{x})$ is the local refractive index [S4].
- **Parameter**: $\varepsilon$: step size for the integration; $nSteps$: number of integration steps [S4].
- **Code**:
  ```python
  # Input: n(x), grad_n(x), ray(x, v), nSteps, ε = step size
  # Output: ray(x, v)
  for s in range(nSteps):
      ray.v += 0.5 * ε * grad_n(ray.x)
      ray.x += ε * ray.v / n(ray.x)
      ray.v += 0.5 * ε * grad_n(ray.x)
  ```
- **Comparison**: Symplectic integrators are compared to Runge-Kutta techniques (used by Ament et al. [2014] and Ihrke et al. [2007]); symplectic integrators remain stable and have low error for longer ray propagation distances [S4].

## Background
Not given in the sources. In computer graphics, the application of deterministic RTE solvers gained prominence as a means to accurately simulate multiple scattering in participating media, which is computationally expensive for pure Monte Carlo methods [G]. The family includes classical methods like Discrete Ordinates (DOM) and Spherical Harmonics, as well as modern differentiable approaches and neural approximations [G].

## Sources
[S1] Enhanced Sphere Tracing | Request PDF - ResearchGate, https://www.researchgate.net/publication/265020476_Enhanced_Sphere_Tracing, fetched 2026-11-03 (abstract only, unofficial)
[S2] Refractive radiative transfer equation, https://doi.org/10.1145/2557605, fetched 2026-10-31
[S3] Second-Order Occlusion-Aware Volumetric Radiance Caching, https://graphics.unizar.es/papers/2018TOG_SecondOrderMediaCaching.pdf, fetched 2026-10-29
[S4] Path tracing estimators for refractive radiative transfer, https://doi.org/10.1145/3414685.3417793, fetched 2026-10-29
