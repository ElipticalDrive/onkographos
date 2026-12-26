# Path Integral and Path-Space Differentiation


## Overview
Path Integral and Path-Space Differentiation computes gradients of light transport measurements with respect to scene parameters by differentiating the path integral formulation directly . It solves the problem of high-variance or biased gradients in complex scenes by explicitly accounting for visibility discontinuities (silhouettes and shadow edges) alongside interior path contributions . It sets itself apart from standard Reverse-Mode AD by providing unbiased estimators that handle domain deformation and discontinuities analytically, and from Adjoint Methods by operating directly in the path space measure rather than reversing the rendering algorithm's control flow [G].

## Shared principles
The core mechanism relies on the Reynolds Transport Theorem applied to path integrals . The derivative of a radiometric measurement $I$ with respect to a scene parameter $\pi$ is decomposed into two terms:

$$
\frac{dI}{d\pi} = \int_{\hat{\Omega}} \frac{\partial \hat{f}(\bar{\mathbf{p}})}{\partial \pi} d\mu(\bar{\mathbf{p}}) + \int_{\partial\hat{\Omega}} \hat{f}(\bar{\mathbf{p}}) V_{\partial}(\mathbf{p}_K) d\mu_{\partial}
$$

1. **Interior Term:** The integral over the fixed path space $\hat{\Omega}$ (often material space) of the derivative of the integrand $\hat{f}$ with respect to $\pi$ . This accounts for changes in scattering, transmittance, and geometry mapping within the volume or surface [G].
2. **Boundary Term:** The integral over the boundary path space $\partial\hat{\Omega}$, which consists of paths containing at least one vertex $\mathbf{p}_K$ on a visibility discontinuity (e.g., silhouette or shadow edge) . This term is weighted by the velocity $V_{\partial}$ of the discontinuity boundary with respect to $\pi$ .

The method requires mapping spatial paths to a reference domain (material space) to handle domain deformation, or sampling discontinuities explicitly in spatial space .

## Subtopics

### [Boundary Path Integral Formulation](3389-boundary-path-integral-formulation.md)
Estimates shape derivatives by converting interior volume integrals into boundary area integrals using the divergence theorem. It avoids tetrahedralizations by assuming no refractive/reflective boundaries. Choose for translucent object shape optimization.

### [Material-Form Differential Path Integral](8831-material-form-differential-path-integral.md)
Transforms the integration domain from deforming spatial path space to a fixed material space. It reduces boundary terms to visibility-related discontinuities (silhouettes) only. Choose for subsurface scattering and implicit surfaces with significant domain deformation.

### [Parameter-space ReSTIR](8853-parameter-space-restir.md)
Computes gradients in parameter space using reservoirs to store derivative estimates per texel. It solves the memory bottleneck of standard reservoir-based differentiable rendering by reducing storage complexity to $O(\text{parameters})$. Choose for optimizing texture maps or density fields with efficient sample reuse.

### [Monte Carlo Estimation of Differentiable Path Integrals](10814-monte-carlo-estimation-of-differentiable-path-integrals.md)
Provides unbiased Monte Carlo estimators for the interior and boundary terms derived from the Reynolds Transport Theorem. It explicitly samples silhouettes and shadow edges. Choose for general inverse rendering where unbiased gradients are critical.

### [Differentiable Transient Rendering with Implicit Geometry](14640-differentiable-transient-rendering-with-implicit-geometry.md)
Computes time-resolved illumination for NLOS scenarios using implicit geometry. It bypasses binary visibility checks by using volumetric intensities as a visibility estimator and discretizes time via Gaussian smoothing. Choose for transient light transport and non-line-of-sight imaging.

## Background
The formulation is based on the path integral framework for light transport [G]. The specific origin and development history of applying the Reynolds Transport Theorem to path integrals for differentiable rendering are Not given in the sources. It addresses limitations of standard automatic differentiation in handling discontinuities and domain-dependent integrals . It is used for differentiable volume rendering, inverse rendering, and non-line-of-sight transient imaging .

