# Bidirectional Reflectance Distribution Function (BRDF)
Also called: Reflectance equation
## Overview
The Bidirectional Reflectance Distribution Function (BRDF) defines the ratio of reflected radiance in a given outgoing direction per unit of differential irradiance incident from a specific incoming direction [S1, unofficial]. It serves as the optical model for surface rendering, providing the boundary condition for the Volume Rendering Equation via the [Surface Rendering Equation](14578-surface-rendering-equation.md).
## Shared principles
The BRDF, denoted as $f(\vec{\omega}_i \rightarrow \vec{\omega}_r)$, is defined as the ratio of the reflected radiance $L_r(\vec{\omega}_r)$ to the differential incident irradiance $E(\vec{\omega}_i)$ [S1, unofficial]:
$$f(\vec{\omega}_i \rightarrow \vec{\omega}_r) = \frac{L_r(\vec{\omega}_r)}{E(\vec{\omega}_i)} = \frac{L_r(\vec{\omega}_r)}{L_i(\vec{\omega}_i) \cos \theta d\omega_i}$$
Where:
*   $\vec{\omega}_i$ is the incident direction [S1, unofficial].
*   $\vec{\omega}_r$ is the reflected direction [S1, unofficial].
*   $L_r$ is the reflected radiance [S1, unofficial].
*   $E$ is the irradiance [S1, unofficial].
*   $L_i$ is the incident radiance [S1, unofficial].
*   $\theta$ is the angle between the incident direction and the surface normal [S1, unofficial].
*   $d\omega_i$ is the differential solid angle [S1, unofficial].
The total reflected radiance $L_r(\vec{\omega}_r)$ in a specified direction is computed by integrating the BRDF-weighted incident radiance over the hemisphere of incident directions $\Omega_i$ [S1, unofficial]:
$$L_r(\vec{\omega}_r) = \int_{\Omega_i} f(\vec{\omega}_i \rightarrow \vec{\omega}_r) L_i(\vec{\omega}_i) \cos \theta_i d\omega_i$$
This integral equation is also known as the reflectance equation [S1, unofficial].
## Subtopics

### [Phong BRDF Model](21654-phong-brdf-model.md)
An empirical parametric surface reflectance model used in differentiable rendering to optimize material properties via gradient computation. It is distinguished from physically based microfacet models by its empirical parameterization, which prioritizes computational efficiency and gradient-based optimization over strict physical plausibility. Choose this model when differentiable material optimization is required and physical plausibility is secondary to convergence speed.

## Background
The BRDF formulation and its integration into the reflectance equation are detailed in the context of real-time global illumination techniques, specifically within implementations involving OpenGL and voxel cone tracing [S1, unofficial]. Not given in the sources.
## Sources
[S1] Real-Time Global Illumination Using OpenGL And Voxel Cone Tracing, https://doi.org/10.48550/arxiv.2104.00618, fetched 2026-10-26 (unofficial)
