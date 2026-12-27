# Optical models

Also called: Volumetric light transport models, Participating media models

## Overview
Optical models define the physical laws governing light transport within participating media, determining how radiance is absorbed, emitted, and scattered as it propagates through a volume [S1, unofficial]. They solve the problem of synthesizing realistic volumetric appearances (such as smoke, fog, or biological tissue) by providing the mathematical framework for the Volume Rendering Equation [S1, unofficial]. What sets this family apart from surface rendering models is the treatment of the scene as a continuous distribution of matter rather than discrete geometry, requiring integration along rays to account for depth-dependent attenuation and source accumulation [S4].

## Shared principles
All methods in this family are derived from the conservation of energy for a differential cylinder of light passing through a medium [G]. They share the following core definitions and mechanisms [G]:

**1. Fundamental Interactions**
Any volumetric effect is composed of three fundamental characteristics [G]:
*   **Absorption:** The loss of radiant energy along a ray due to energy conversion (e.g., to heat) [G]. It is described by the absorption coefficient $\sigma_a$ (units: $m^{-1}$) [G].
*   **Emission:** The addition of radiant energy where the medium is luminous (e.g., flames) [G]. It is described by the emissive term $L_e(\mathbf{p}, \boldsymbol{\omega})$, representing radiance emitted per unit length [G].
*   **Scattering:** The redirection of light rays upon collision with particles [G]. It is split into:
    *   *In-scattering:* Light from other directions reflected into the view ray [G].
    *   *Out-scattering:* Light from the view ray reflected away [G].
In most lighting calculations, out-scattering is folded into the **extinction** term because its net effect on the view ray is identical to absorption [G].

**2. Notation**
*   $\mathbf{p}$: Position of interaction [G].
*   $\boldsymbol{\omega}$: Ray direction (unit vector) [G].
*   $L$: Radiance quantity [G].
*   $L_i$: Incoming radiance [G].
*   $L_o$: Outgoing radiance [G].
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

### [Base Gaseous Illumination Renderer](794-base-gaseous-illumination-renderer.md)
The Base Gaseous Illumination Renderer is the foundational volume rendering method used in volume illustration pipelines to simulate the appearance of translucent, gaseous media. It combines an opacity transfer function with an atmospheric illumination model to accumulate radiance along rays. It is distinguished from its siblings by its reliance on an atmospheric lighting model rather than standard surface shading, though the framework can be replaced by Phong illumination and linear accumulation.

### [Absorption-only model](839-absorption-only-model.md)
The absorption-only model renders a participating medium composed of cold, perfectly black particles that absorb all intercepted light without scattering or emitting. It solves for light intensity attenuation along a ray, producing images that resemble X-ray projections or clouds of black smoke obscuring a background. Unlike the [Emission-only Model](1016-emission-only-model.md) which adds radiance, or the full [Emission-Absorption Volume Rendering](4040-emission-absorption-volume-rendering.md) which includes scattering, this model considers only the loss of energy, making it the simplest optical model for direct volume rendering.

### [Emission-only Model](1016-emission-only-model.md)
The Emission-only Model renders a participating medium as a collection of transparent, self-luminous particles that add intensity to the view ray without attenuating it. It solves the problem of visualizing glowing phenomena, such as hot tenuous gases, fluorescent stains, or neutron clouds, where the primary visual cue is the accumulated brightness of the volume itself rather than its interaction with external light. Unlike the [Emission-Absorption Model](927-emission-absorption-model.md), which accounts for occlusion and depth ordering via attenuation, the Emission-only Model is order-independent because addition is commutative, meaning swapping volume segments along the ray does not change the final result.

### [Homogeneous Medium Transmittance](1022-homogeneous-medium-transmittance.md)
Homogeneous Medium Transmittance computes the fraction of radiance that survives transmission through a participating medium with constant extinction properties, solving the problem of light attenuation along a straight path. It is the direct solution to the first-order homogeneous linear ordinary differential equation governing radiance loss due to absorption and out-scattering in a uniform medium. Unlike [Heterogeneous Medium Transmittance](4793-heterogeneous-medium-transmittance-beer-s-law.md), which requires numerical integration of spatially varying density, this method assumes a constant extinction coefficient, allowing for a closed-form exponential calculation. It serves as the foundational attenuation term for [Exponential Fog (Beer-Lambert)](3968-exponential-fog-beer-lambert.md) and is a core component of the direct transmission term in the [Radiative Transfer Equation Formulation](1194-radiative-transfer-equation-formulation.md).

### [Radiative Transfer Equation Formulation](1194-radiative-transfer-equation-formulation.md)
The Radiative Transfer Equation (RTE) is an integro-differential equation that governs the radiation field in a medium that absorbs, emits, and scatters radiation. It defines the change of radiance along a direction as a ray propagates through a participating medium, accounting for extinction (absorption and out-scattering) and augmentation (in-scattering and emission). Unlike the [Standard volume rendering equation](1165-standard-volume-rendering-equation.md), which often assumes straight-line ray transport and neglects multiple scattering in its basic form, or the [Refractive Radiative Transfer Equation](15236-refractive-radiative-transfer-equation.md), which accounts for bending light paths, the standard RTE formulation assumes straight-line propagation in homogeneous or spatially varying media where the index of refraction is constant. It serves as the foundational physical model for all volume rendering methods, from which the [Volume Rendering Equation](2098-volume-rendering-equation.md) is derived.

### [Emission-Absorption Ray Marching](3171-emission-absorption-ray-marching.md)
Emission-Absorption Ray Marching is a deterministic volume rendering technique that computes the final radiance along a viewing ray by integrating both the attenuation of background light (absorption/extinction) and the addition of self-illuminated light (emission) from the participating medium. Unlike the [Absorption-only model](839-absorption-only-model.md), which only occludes background light, or the [Emission-only Model](1016-emission-only-model.md), which adds unbounded glow, this method combines both effects to produce physically plausible results where glowing particles are also occluded by those in front of them. It differs from [Single Scattering Models](15290-single-scattering-models.md) by neglecting in-scattering from other directions, assuming the medium's color comes solely from its own emission and the transmitted background.

### [Emission-Absorption Volume Rendering](4040-emission-absorption-volume-rendering.md)
Emission-Absorption Volume Rendering visualizes participating media (such as smoke or fire) by solving the Radiative Transfer Equation (RTE) while neglecting the in-scattering integral term. It combines absorption and out-scattering into a total extinction coefficient, modeling the medium as discrete segments that attenuate background light and emit their own radiance. Unlike full scattering models, it is computationally efficient enough for real-time applications by leveraging hardware-accelerated plane blending or recursive front-to-back accumulation. It differs from tracer particles or 2D contours by providing photorealistic opacity and depth cues.

### [Kubelka-Munk Theory](5247-kubelka-munk-theory.md)
Kubelka-Munk Theory is a spectral optical model for light transport in scattering media that computes reflectance and transmittance by accounting for both absorption and scattering. It solves the problem of rendering homogeneous and inhomogeneous layers where simple extinction (Lambert-Bouguer law) is insufficient because it ignores the redirection of light. Unlike the [Emission-Absorption Volume Rendering](4040-emission-absorption-volume-rendering.md) model which folds scattering into extinction, Kubelka-Munk restricts light transport to two opposing fluxes (incident and reflected) along a single axis, making it suitable for spectral volume rendering of layered materials.

### [Volume Rendering Integral](8682-volume-rendering-integral.md)
The Volume Rendering Integral (VRI) is the fundamental mathematical formulation for computing the radiance received at a sensor from a volumetric medium, simulating light transport via emission, absorption, and scattering. It solves the problem of synthesizing 2D images from 3D volumetric data by integrating light contributions along rays, weighted by the probability of light surviving transmission through the medium. Unlike surface rendering which projects discrete geometry, the VRI treats the scene as a continuous distribution of participating media, where the final pixel color is a weighted sum of emitted and scattered light attenuated by the medium's density. It serves as the theoretical foundation for raycasting, splatting, and neural rendering methods like NeRF.

### [Volume Shader](10695-volume-shader.md)
A Volume Shader is a material definition for participating media that specifies how light interacts with the medium at every point inside a volume, combining scattering, absorption, and emission. It solves the problem of rendering space-filling effects like smoke, fire, clouds, and fog, which cannot be represented by surface geometry alone. It differs from its siblings by combining scattering, absorption, and emission into a single material structure driven by simulation data. It builds on [Optical models](33-optical-models.md) by implementing the three core ingredients—Scattering, Absorption, and Emission—into a single material structure.

### [ShadedVolumeStyle](10856-shadedvolumestyle.md)
ShadedVolumeStyle is a rendering style node that calculates and applies lighting effects to the visual output of a volume. It builds on [Optical models](33-optical-models.md) and operates within an emission-absorption model using a single scattering approximation. It is distinct from its siblings in that it applies a traditional local illumination model to volume data, ignoring source voxel values except to determine if a voxel represents a surface needing shading and to obtain the normal at that surface. It is implemented as a composable style node, allowing it to be combined with other styles such as `OpacityMapVolumeStyle` or `BoundaryEnhancementVolumeStyle` in a single rendering pass.

### [Empirical and Hybrid Models](12688-empirical-and-hybrid-models.md)
Empirical and Hybrid Models provide non-physical or semi-physical approximations for volumetric light transport, prioritizing visual fidelity and performance over strict adherence to the Radiative Transfer Equation (RTE) [G]. Unlike physically accurate methods that solve for multiple scattering, these models use heuristic shading terms, blurred indirect light, or hybrid surface-volume compositing to simulate translucency and atmospheric effects at interactive rates [G]. They set themselves apart from [Absorption-only model](839-absorption-only-model.md) by including scattering-like effects, and from [Single Scattering Models](15290-single-scattering-models.md) by avoiding the computational cost of exact integration, often relying on precomputed gradients or empirical blur operations [G].

### [Surface Rendering Equation](14578-surface-rendering-equation.md)
The Surface Rendering Equation is an integral equation that defines the outgoing radiance $L_o$ at a point on a surface as the sum of emitted radiance and reflected incoming radiance. It serves as the fundamental boundary condition for the Volume Rendering Equation, specifying the radiation field at surface boundaries. Unlike the Volume Rendering Equation which models light transport within a participating medium, the Surface Rendering Equation models light interaction at the interface of a surface, assuming vacuum conditions (no absorption, emission, or scattering in the volume immediately adjacent to the surface).

### [Single Scattering Models](15290-single-scattering-models.md)
Single Scattering Models are optical models for light transport in participating media that assume photons undergo at most one scattering event before reaching the viewer . They solve the Radiative Transfer Equation (RTE) by decomposing outgoing radiance into reduced incident radiance (direct transmission) and single-scattering radiance . This family is distinguished from the [Analytic Single Scattering Model](23350-analytic-single-scattering-model.md) by its general numerical integration approach rather than closed-form solutions for specific geometries .

### [Simulated Fluorescence Process (SFP) Renderer](15427-simulated-fluorescence-process-sfp-renderer.md)
The Simulated Fluorescence Process (SFP) Renderer is a volume rendering algorithm that interprets image intensity as a distribution of fluorescent dye, modeling physical light-matter interaction to render scenes as they would appear under real fluorescence microscopy conditions. Unlike standard isosurface rendering or methods requiring surface detection and segmentation, SFP operates directly on 3D data by simulating two distinct light transport stages: excitation by a distant light source and subsequent emission propagation to the viewer. This approach allows for the visualization of internal structures with realistic shadowing and absorption effects without preprocessing.

### [Direct Diffuse Illumination for Semi-Transparent Volumes](16167-direct-diffuse-illumination-for-semi-transparent-volumes.md)
A method to enable direct diffuse illumination for semi-transparent volume rendering. It requires multiple passes through the rasterization hardware, which leads to a significant loss in rendering performance.

### Stochastic Gaseous Rendering
Stochastic rendering of gaseous phenomena modeled as density fields, where the random element is transformed from the model to the rendering component. The statistics of the intensity field are related to the statistics of the phenomenon through the illumination equation [S2]. Instead of perturbing the model, the intensity is perturbed in a way that is consistent with both the model and the illumination equation [S2]. The transmittance $\tau(x_0, x)$ is computed using the properties of the density field, and for the average source radiance $\bar{J}_{ss}(x_0, x)$ the algorithm of [95] is used [S2]. The radiance is calculated as $L(x) = \tau(x_0, x) L(x_0) + (1 - \tau(x_0, x)) \bar{J}_{ss}(x_0, x)$ [S2].

### Multi-Material Radiative Transfer Model
A model introduced in 2025 that enhances direct volume rendering (DVR) for realistic visualization of complex materials by unifying light transport across multiple interfaces [S3, unofficial]. It supports intricate transfer functions and produces high-fidelity results for heterogeneous volumes, such as biological tissues, with reduced artifacts at material boundaries [S3, unofficial].

### Volume Disappearance via Emissive Rendering
A technique to hide volumes in emissive rendering systems by setting both color and opacity to zero [S4]. To make a volume disappear, the color must be set to black (RGB of [0, 0, 0]) and the Opacity to 0.0 [S4]. For non-volume objects, an Opacity of 0.0 makes the object disappear completely, but for volumes, color must also be black [S4].

### Volume Density Optical Model
A model that differs from standard ray marching by explicitly separating base density $n(t)$ and modulation $m_0 n(t)$, allowing independent control of scattering and absorption profiles [S5, unofficial]. Parameters include $p$ (taking values 1.0, 0.4, 0.2, or computed as $5 - 3s$) and $k$ (taking values 1.7, or computed as $10 - 4s$ or $-1.8 + 7s$) [S5, unofficial].

## Background
The foundational concepts of volume rendering were established in the early 1980s, with significant contributions from researchers such as Williams [S5, unofficial] and others who formalized the volume rendering integral [S2][S3, unofficial]. The Radiative Transfer Equation (RTE), originally developed in astrophysics and nuclear engineering, was adapted for computer graphics to provide a physically accurate description of light transport in participating media [S1, unofficial][S2][S3, unofficial][S4][S5, unofficial]. Early implementations focused on absorption-only or emission-absorption models for scientific visualization [S1, unofficial][S2][S3, unofficial][S4][S5, unofficial]. Over time, the field has expanded to include single scattering approximations [S15290-single-scattering-models.md], stochastic methods [S2], and empirical hybrid models for real-time applications [S12688-empirical-and-hybrid-models.md]. Recent advancements include the Multi-Material Radiative Transfer Model (MM-RTM) introduced in 2025 for complex material visualization [S3, unofficial].

## Sources
[S1] Production Volume Rendering, https://cg.informatik.uni-freiburg.de/intern/seminar/volumeRenderingProductionFundamentals2011.pdf, fetched 2026-10-27 (unofficial)
[S2] A survey on participating media rendering techniques, https://doi.org/10.1007/s00371-005-0287-1, fetched 2026-10-26
[S3] volume rendering, https://grokipedia.com/page/Volume_rendering, fetched 2026-10-26 (unofficial)
[S4] User's Guide - Visualization Techniques, https://theochem.mercer.edu/dxdocs/pages/usrgu063.htm, fetched 2026-10-28
[S5] A Volume Density Optical Model Peter L. Williams† and ..., https://www.sci.utah.edu/~jmk/papers/williams92volume.pdf, fetched 2026-10-28 (unofficial)
