# Photon-based Estimation
## Overview
Photon-based estimation methods solve the radiative transfer equation in participating media by decoupling light transport simulation from image formation [G]. Instead of tracing camera rays directly, these methods trace photons from light sources to build a statistical representation of the light field, which is then used to estimate in-scattered radiance at rendering time [S1]. This approach is distinct from its siblings [Photon Beam Tracing](5401-photon-beam-tracing.md) and [Particle Tracing](23854-particle-tracing.md) because it explicitly stores photon interactions for later density estimation rather than tracing continuous paths or particles directly [G].
## Shared principles
All methods in this family share the core mechanism of photon-based density estimation [G]. The process consists of two phases:
1. **Photon Tracing:** Photons are emitted from light sources and transported through the medium using a random walk (Markov chain) [G].
2. **Radiance Estimation:** During rendering, for a point $\mathbf{x}$ on a camera ray, the in-scattered radiance $L_{ms}(\mathbf{x})$ is estimated by gathering contributions from stored photon samples [G]. The general estimator form is:
$$ L_{ms}(\mathbf{x}) \approx \frac{1}{V} \sum_{i=1}^{N} P_i K\left(\frac{\|\mathbf{x} - \mathbf{p}_i\|}{r}\right) $$
where $P_i$ is the power of photon $i$, $K$ is a kernel function, $r$ is a search radius, and $V$ is the volume of the kernel support [G]. The specific implementation of storage (grid, BVH, point cloud) and the kernel function $K$ define the variant [G].
## Subtopics

### [Compute Shader Photon Integration](2111-compute-shader-photon-integration.md)
A GPU-accelerated Monte Carlo photon integration method that simulates light transport through participating media by processing photons in parallel using global invocation IDs. It differs from CPU-based photon mapping by leveraging compute shaders to perform random walk steps, handling absorption, scattering, and null collisions via probability checks, while accumulating radiance in a feedback buffer. Unlike traditional photon mapping which stores photons in a spatial data structure for later density estimation, this method directly updates radiance buffers per-frame, making it suitable for dynamic scenes or real-time feedback.

### [Volumetric Photon Mapping](2190-volumetric-photon-mapping.md)
A photon-based estimation method for light transport in participating media that simulates global illumination by storing volumetric photon interactions and estimating in-scattered radiance via density estimation. It solves the problem of estimating multiple scattering in participating media by decoupling photon tracing from rendering, avoiding the noise and computational cost of dense ray marching. Unlike Compute Shader Photon Integration which integrates light directly during rendering, or Photon Beam Storage in BVH which uses beam representations for compactness, VPM relies on a point-to-point estimator using a 3D kernel to gather contributions from discrete volumetric photons. Its primary trade-off is high memory consumption due to the requirement of a huge volumetric photon map, balanced against the ability to produce realistic multiple-scattering effects.

### [Photon Beam Storage in BVH](2275-photon-beam-storage-in-bvh.md)
Accelerates the gathering phase of photon-based radiance estimation by organizing photon beams into a Bounding Volume Hierarchy (BVH). Unlike KD-Trees or grid-based storage, which struggle with the high overlap of volumetric photon paths, this method uses a BVH constructed with the Surface Area Heuristic (SAH) to efficiently cull non-interacting beams during camera ray intersection. It sets itself apart from sibling methods like Volumetric Photon Mapping by explicitly handling beam geometry and overlap through sub-beam splitting, enabling rapid retrieval of all beams intersected by an eye ray.

### [Point-Based Light Transport in Participating Media](3763-point-based-light-transport-in-participating-media.md)
A global illumination method for homogeneous translucent materials with refractive boundaries that decorrelates scene complexity from illumination computation by replacing the scene with a shaded point cloud (volume samples) for indirect illumination, while keeping polygonal representation for direct visibility. It computes single, double, and multiple scattering contributions separately, handling refraction at boundaries which breaks screen-space coherence. It sets itself apart from its siblings Compute Shader Photon Integration and Volumetric Photon Mapping by using a precomputed multiple scattering table and a specific tree-cut traversal for double scattering, rather than density estimation or beam-based storage.

### Generalized Photon Surface Estimation
A method by Deng et al. that generalizes photon planes to photon surfaces, introducing estimators like photon cone, cylinder, and sphere, combined with MIS for robustness [S1]. It reduces variance significantly compared to prior work and handles any scattering event, including single scattering [S1]. However, it is unable to handle medium interactions immediately following scattering from a surface, e.g., volumetric caustics [S1].

### Escape Probability Calculation
Calculation of escape probability $\beta$ for a photon to escape a cloud without interaction, computed on a direction-by-direction basis along HEALPix rays [S2, unofficial]. The formula is:
$$ \beta(p) = \frac{1}{N_{\text{rays}}} \sum_{q=0}^{N_{\text{rays}}} \left[ \frac{1 - e^{-\tau(q)}}{\tau(q)} \right] $$
where $N_{\text{rays}}$ is the number of rays and $\tau(q)$ is the optical depth along ray $q$ [S2, unofficial]. This formulation preserves the intrinsic anisotropy of the 3D geometry [S2, unofficial].

## Background
Photon-based methods for participating media originated from the adaptation of photon mapping for volumetric effects [G]. Density estimation based approaches are the most commonly used solutions for participating media rendering, since they support all types of scattering [S1]. Qin et al. introduced an unbiased photon gathering method for participating media by combining each photon’s path with camera path into one path, considering all factors in the Monte Carlo methods such as visibility and probability to remove the bias [S1].
## Sources
[S1] A survey on rendering homogeneous participating media, https://doi.org/10.1007/s41095-021-0249-1, fetched 2026-10-26
[S2] RAYTHEIA: A high-performance ray-tracing algorithm for three-dimensional direction-dependent equations in astronomical simulations, https://arxiv.org/pdf/2605.09882, fetched 2026-10-24 (unofficial)
