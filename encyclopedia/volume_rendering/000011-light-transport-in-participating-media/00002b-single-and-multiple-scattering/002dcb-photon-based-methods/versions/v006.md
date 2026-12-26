# Photon-based Methods


## Overview
Photon-based methods trace photons from light sources to build a statistical representation of the light field, which is then used to estimate in-scattered radiance at rendering time [S1]. This approach solves the radiative transfer equation in participating media by decoupling light transport simulation from image formation [G]. It sets itself apart from its siblings [Sample Matching for Extinction Gradients](1884-sample-matching-for-extinction-gradients.md) and [Walter's Method](2262-walter-s-method.md) by explicitly storing photon interactions for later density estimation rather than relying on continuous path tracing or gradient-based sampling [G].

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

### [Photon-based Estimation](2521-photon-based-estimation.md)
Photon-based estimation methods solve the radiative transfer equation in participating media by decoupling light transport simulation from image formation [G]. These methods trace photons from light sources to build a statistical representation of the light field, which is then used to estimate in-scattered radiance at rendering time. This approach is distinct from its siblings [Photon Beam Tracing](5401-photon-beam-tracing.md) and [Particle Tracing](23854-particle-tracing.md) because it explicitly stores photon interactions for later density estimation rather than tracing continuous paths or particles directly [G]. Choose when low-variance in-scattering estimation is required.

### [Photon Beam Tracing](5401-photon-beam-tracing.md)
Photon Beam Tracing is a volumetric radiance estimation method where photon paths are stored as beams (segments) rather than points, allowing for density estimation via beam intersection. It differs from standard volumetric photon tracing by storing beam segments up to the point of intersection with solid objects, rather than discarding the photon. Choose when beam-based density estimation is preferred over point-based storage.

### [Grid-based Importance Sampling for Boundary Segments](7643-grid-based-importance-sampling-for-boundary-segments.md)
This method precomputes an importance sampling distribution for boundary path integrals by discretizing the probability density $P(\mathbf{x}_B, \boldsymbol{\omega}_B)$ onto a regular 3D grid. It solves the problem of efficiently sampling the low-dimensional boundary space where the integrand is complex and potentially discontinuous, making uniform sampling inefficient. Unlike [Instant Radiosity / Virtual Point Lights (VPLs)](9319-instant-radiosity-virtual-point-lights-vpls.md) which uses point sources, this method constructs a piecewise constant representation of the importance distribution using photon and importon maps to guide boundary segment sampling. Choose for efficiently sampling low-dimensional boundary spaces with complex integrands.

### [Photon Beam Mapping](7874-photon-beam-mapping.md)
Photon Beam Mapping is a photon-based method for rendering participating media that replaces discrete point photons with continuous photon beams during the lighting pass to create a more compact representation of light transport. This approach solves the problem of high variance and memory consumption associated with traditional point-based photon maps, particularly in media like fog where light is distributed over larger volumes. It sets itself apart from its sibling [Photon-based Estimation](2521-photon-based-estimation.md) by using a beam-to-beam estimator rather than a point-to-point or point-to-beam estimator, resulting in faster convergence for specific media types. Choose for reducing variance and memory consumption in large volumes.

### [Adaptive Beam Tracing for Volume Caustics](8406-adaptive-beam-tracing-for-volume-caustics.md)
Adaptive Beam Tracing is a real-time algorithm for rendering surface and volume caustics in single-scattering participating media. It solves the problem of efficiently capturing high-frequency light transport patterns formed by specular refraction and reflection into volumes, which are typically too expensive for path tracing or photon mapping at interactive frame rates. Unlike [Photon-based Estimation](2521-photon-based-estimation.md) which traces individual rays, this method traces bundles of light (beams) generated from an adaptive grid projected from the light source, allowing for tighter bounding volumes and reduced fill-rate in defocused regions compared to [Photon Beam Mapping](7874-photon-beam-mapping.md). Choose for interactive frame rates capturing high-frequency specular light transport.

### [Instant Radiosity / Virtual Point Lights (VPLs)](9319-instant-radiosity-virtual-point-lights-vpls.md)
Instant Radiosity (IRT), also known as Virtual Point Lights (VPLs), is a method for computing indirect illumination that approximates the global illumination solution by treating stored photons as discrete light sources. Unlike density estimation methods that smooth photon contributions over a neighborhood, IRT performs a gathering pass where each shading point explicitly queries the visibility and radiance of every VPL. This approach significantly reduces the sample count required for indirect illumination compared to density estimation but introduces singularity artifacts due to the point-source approximation. Choose when reducing sample counts for indirect illumination is prioritized over smoothing artifacts.

### [Particle Tracing](23854-particle-tracing.md)
Particle tracing is a global illumination technique that tracks paths of scattered light energy through space starting at the light sources. It solves the illumination transport equation by ignoring local illumination assumptions and incorporating global light visibility, such as shadows and scattering. It is related to instant radiosity, which splats energy around a scene to approximate indirect illumination. Choose for global illumination transport equations requiring explicit path tracking.

### Multiple Scattering with Photon Marching
- **Step**: For a discrete beam $b_0$, choose a random propagation distance $t_s$ for the scattering event location. In homogeneous media, compute $t_s = -\log(1-\xi)/\sigma_t$ [S1]. In heterogeneous media, use inversion method or delta-tracking [S1]. Initiate a new discrete beam $b_1$ with origin $x_{b1} = x_{b0} + t_s \tilde{\omega}_{b0}$, direction $\tilde{\omega}_{b1}$ sampled from $f(\theta)$, and starting power $\Phi_{b1} = (\sigma_s/\sigma_t) \Phi_{b0}$ [S1]. Continue photon marching of the parent beam $b_0$ to the media's boundary [S1].
- **Formula**: $t_s = -\log(1-\xi)/\sigma_t$ with pdf$(t_s) = \sigma_t e^{-\sigma_t t_s}$, used in homogeneous media to determine scattering distance [S1].
- **Parameter**: $\sigma_s/\sigma_t$: The scattering albedo, used for Russian roulette. If accepted, the starting power simplifies to $\Phi_{b1} = \Phi_{b0}$ in grey media [S1].

### Lattice-Boltzmann Diffusion
- **Definition**: New technique based on the lattice-Boltzmann method able to deal with diffusion processes involved in participating medium illumination problems [S2].
- **Step**: Use a simple grid-based photon transport model able to handle complex boundary conditions [S2].
- **Pitfall**: No interaction between light and surfaces is considered [S2].

### Simulation verification via fitting
- **Step**: Simulate scattering using photon tracing with a narrow beam entering perpendicularly. Record photon direction and position when exiting the medium [S3]. Apply the formulation to recorded photons to evaluate the derivative $\frac{\partial \Phi}{\partial \mathbf{r}}$ [S3].
- **Formula**: $\operatorname{argmin}_{\alpha} \left| HG(g, \theta) - \alpha \frac{\partial \Phi}{\partial \mathbf{r}} \right|^2$ where $\alpha$ is the constant of proportionality. $\theta = \tan^{-1}(r/z)$ gives the scattering angle [S3].
- **Number**: Valid for $g \geq 0.7$. For $g \leq 0.5$, the derivative of $\Phi_1$ and the HG function do not match [S3].

## Background
Not given in the sources.

## Sources
[S1] A comprehensive theory of volumetric radiance estimation using photon points and beams, https://doi.org/10.1145/1899404.1899409, fetched 2026-10-26
[S2] A survey on participating media rendering techniques, https://doi.org/10.1007/s00371-005-0287-1, fetched 2026-10-26
[S3] Acquiring non-parametric scattering phase function from a single image, https://doi.org/10.1007/s41095-018-0122-z, fetched 2026-10-26
