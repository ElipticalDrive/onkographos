# Physically Based Differentiable Rendering

Also called: Physics-Based Differentiable Rendering

## Overview
Physically Based Differentiable Rendering (PBDR) is a family of techniques that propagate derivatives of image pixels back to scene parameters (geometries, materials, lights, cameras) by simulating light transport consistent with physical laws [S1][S2, unofficial]. It solves the problem of inverse rendering, where the goal is to reconstruct latent 3D scene parameters from input photographs by minimizing a reconstruction loss [S1][S2, unofficial]. PBDR is distinguished from local illumination-based techniques by its ability to handle high-order discontinuities inherent in the path integral integrand, such as those caused by geometric edges and visibility changes, whereas local methods ignore these complexities [S1].

## Shared principles
PBDR methods differentiate through physically based integrators (such as path tracing) to preserve derivatives, enabling gradient-based optimization for inverse rendering tasks [S2, unofficial]. The core mathematical foundation is the rendering equation, which expresses the outgoing radiance $L_o$ at a surface point $x$ in direction $\omega_o$ as [S2, unofficial]:

$$
L_o(x, \omega_o) = L_e(x, \omega_o) + \int_{S^2} f_s(x, \omega_i, \omega_o) L_i(x, \omega_i) \cos \theta_i d\omega_i
$$

where $L_e$ is emitted radiance, $L_i$ is incident radiance, $f_s$ is the BSDF, and $\theta_i$ is the angle between the incident direction and the surface normal [S2, unofficial].

The inverse rendering problem is formulated as minimizing a reconstruction loss $\mathcal{L}$ between the rendered image $f(\pi)$ and the observed image $y$ [S2, unofficial]:

$$
\pi^* = \arg \min_{\pi} \mathcal{L}(f(\pi), y)
$$

where $\pi$ represents the scene parameters [S2, unofficial].

A critical challenge in PBDR is that directly applying automatic differentiation to global illumination algorithms yields physically incorrect gradients [S1]. This is because the derivative of the path integral contains an additional boundary term due to the movement of discontinuities when geometric parameters change, analogous to the Leibniz integral rule in calculus [S1]. PBDR handles these geometric discontinuities via two main approaches [S1]:

1.  **Boundary sampling methods:** These explicitly calculate the boundary term by importance sampling paths in the boundary sample space [S1].
2.  **Reparameterization methods:** These avoid explicitly sampling boundary paths by reparameterizing the integral domain via auxiliary rays. This keeps geometric discontinuities static when scene parameters change, allowing automatic differentiation to yield correct gradients [S1].

The derivative of the image with respect to scene parameters $\pi$ includes contributions from BRDF parameters, geometric changes affecting positions and normals, derivatives of incident radiance, and visibility terms [S2, unofficial]. Visibility terms introduce discontinuities that must be handled via techniques such as soft visibility, edge sampling, or regularization [S2, unofficial].

PBDR is more complex and slower than local illumination-based techniques because it must handle these high-order discontinuities [S1]. The main drawbacks are the long time required to obtain low-variance gradient estimates and the significantly more complex theory [S1].

## Subtopics

### [Metamers Rendered Differentiably (MRD)](14966-metamers-rendered-differentiably-mrd.md)
A method for probing the implicit 3D scene understanding of vision models by searching for physically distinct 3D scene parameters that produce identical neural network activations. It builds on PBDR to enable gradient-based optimization through physically based rendering integrators. Choose this when the goal is to analyze or interpret the physical grounding of a frozen neural network's latent representations rather than reconstructing a physical scene for visualization.

## Background
PBDR is more complex and slower than local illumination-based techniques because it must handle high-order discontinuities in the path integral integrand, whereas local illumination methods ignore these complexities [S1]. The field has evolved from early differentiable renderers to third-generation systems such as Mitsuba3, PyTorch3D, nvdiffrast, and psdr, which can differentiate through physically based integrators while preserving derivatives [S2, unofficial]. Mitigating discontinuities and making PBDR computationally tractable remain active research areas [S2, unofficial].

## Sources
[S1] A Brief Review on Differentiable Rendering: Recent Advances and Challenges, https://doi.org/10.3390/electronics13173546, fetched 2026-10-26
[S2] MRD: Using Physically Based Differentiable Rendering to Probe Vision Models for 3D Scene Understanding, https://doi.org/10.48550/arXiv.2512.12307, fetched 2026-10-29 (unofficial)
