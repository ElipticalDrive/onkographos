# Light transport in participating media


## Overview
Light transport in participating media models the propagation of light through semi-transparent volumes such as fog, smoke, or biological tissue, where light interacts with distributed matter rather than discrete surfaces [G]. This family solves the problem of synthesizing realistic volumetric appearances by providing the mathematical and algorithmic framework for handling absorption, emission, and scattering along ray paths [G]. What sets this family apart from surface rendering models and its siblings like [Volume data and representation](2-volume-data-and-representation.md) is the treatment of the scene as a continuous distribution of matter, requiring integration along rays to account for depth-dependent attenuation and source accumulation [G].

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

### [Optical models](33-optical-models.md)
Define the physical laws governing light transport, determining how radiance is absorbed, emitted, and scattered. They provide the mathematical framework for the Volume Rendering Equation [G].

### [Local illumination, shadows and ambient occlusion](34-local-illumination-shadows-and-ambient-occlusion.md)
Compute lighting based on the immediate neighborhood, ignoring global inter-reflections. This reduces complexity from $O(n^2)$ to $O(n)$ by eliminating the need to consider other parts of the scene for indirect lighting [G].

### [Single and multiple scattering](35-single-and-multiple-scattering.md)
Determine how light interacts with particles, governing the transition from direct illumination to complex, indirect volumetric effects. This family distinguishes itself by explicitly modeling the redirection of light via phase functions [G].

### [Real-time approximations](36-real-time-approximations.md)
Designed to compute light transport at interactive frame rates by exploiting spatial discretization, precomputation, or geometric simplifications. They focus on algorithmic acceleration strategies to achieve real-time performance [G].

## Background
The theoretical foundation of light transport in participating media is rooted in the Radiative Transfer Equation (RTE), which describes the propagation of radiation through a participating medium [G]. The specific application of these principles to computer graphics for synthesizing volumetric effects has evolved alongside advancements in rendering algorithms, moving from simple single-scattering approximations to complex multiple-scattering solutions [G].

## Sources
