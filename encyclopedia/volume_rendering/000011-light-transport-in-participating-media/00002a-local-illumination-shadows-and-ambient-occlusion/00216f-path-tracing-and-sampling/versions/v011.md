# Path Tracing and Sampling

Also called: パストレーシング

## Overview
Path Tracing is a Monte Carlo method that traces sequences of connected rays (paths) from the camera into the scene, stochastically sampling surface scattering interactions and accumulating emitted or reflected light at each bounce [S1, unofficial]. It provides a unified, physically correct framework for all light transport phenomena, yielding the most realistic and consistent images [S1, unofficial]. It sets itself apart from direct illumination-only methods by handling indirect bounces via Russian Roulette termination, and from bidirectional methods by constructing paths solely from the camera [G].

## Shared principles
All methods in this family share the core mechanism of evaluating visibility or illumination at a specific point $\mathbf{p}$ within or on the boundary of a volume, based on a light source direction $\mathbf{l}$ or environment [G].

1.  **Visibility/Transmittance Evaluation:** The fundamental operation is determining how much light reaches $\mathbf{p}$ from a source [G]. This involves integrating the extinction coefficient $\sigma_t(\mathbf{x})$ along a path from the source to $\mathbf{p}$ (or vice versa) [G]. The transmittance $T$ is calculated as:
    $$ T = \exp\left(-\int_{\mathbf{p}_{source}}^{\mathbf{p}} \sigma_t(\mathbf{x}) \, d\mathbf{x}\right) $$
    In discrete implementations, this integral is approximated by summing $\sigma_t \cdot \Delta s$ over samples along the ray [G].

2.  **Local Shading Models:** For surface-like appearance in volumes, normals are approximated from the volume gradient $\mathbf{g} = \nabla V$ [G]. Usually, a simple absorption and emission model is used because it is relatively cheap to evaluate and gives good enough results [G].

3.  **Shadowing Approximation:** Shadows are computed by testing occlusion along the direction to the light source [G].

4.  **Ambient Occlusion:** Indirect illumination is approximated by integrating over the hemisphere or using simplified models (e.g., upward ray for sky light) [G]. The ambient contribution $L_{ambient}$ is often modulated by a shadowing factor based on local density:
    $$ L_{ambient} = L_{sky} \cdot \exp(-D_{up}) \cdot AO_{factor} $$
    where $D_{up}$ is the integrated density along an upward ray [G].

## Subtopics

### [Single Scattering Volume Rendering with Ray Marching](1532-single-scattering-volume-rendering-with-ray-marching.md)
Single scattering volume rendering with ray marching computes the radiance along a camera ray by numerically integrating the in-scattering contribution from participating media (fog, clouds, smoke) assuming light scatters only once before reaching the camera. It solves the problem of rendering realistic light shafts and volumetric density by combining Beer-Lambert attenuation with directional scattering, ignoring the computational cost of multiple scattering effects. It sets itself apart from basic absorption-only rendering by introducing phase functions to model how light direction changes upon scattering, and from screen-space god-ray techniques by handling multiple light sources, varying density, and physically correct behavior from any viewing angle.

### [Sphere Light Sampling with Multiple Strategies](2207-sphere-light-sampling-with-multiple-strategies.md)
Calculates direct lighting from a spherical light source using Monte Carlo integration with various sampling strategies, including Importance Solid Angle, Importance Surface Area, Uniform Solid Angle, and others. It estimates direct illumination by sampling directions relative to the light's geometric extent or the surface normal, handling shadow checks and BRDF evaluation for diffuse and specular materials. Unlike [Sphere Light Shading with Importance Solid Angle Sampling](2236-sphere-light-shading-with-importance-solid-angle-sampling.md) which focuses solely on solid angle sampling, this method provides a framework to switch between multiple sampling densities and geometric corrections.

### [Explicit Path Tracing with Russian Roulette](2209-explicit-path-tracing-with-russian-roulette.md)
Explicit Path Tracing with Russian Roulette is a forward light transport algorithm that simulates indirect illumination by recursively tracing rays from the camera, accumulating color contributions from surface interactions until a maximum bounce count is reached or a probabilistic termination condition is met. Unlike [Single Scattering Volume Rendering with Ray Marching](1532-single-scattering-volume-rendering-with-ray-marching.md), which approximates light transport via discrete ray-marching steps in participating media, this method handles surface interactions with explicit material sampling and probabilistic termination based on surface albedo, while also enforcing a fixed maximum bounce count to guarantee termination. It differs from [Unidirectional Path Tracing](2558-unidirectional-path-tracing.md) by explicitly managing recursion depth and termination probability per bounce rather than relying solely on fixed depth limits or complex MIS strategies.

### [Unidirectional Path Tracing](2558-unidirectional-path-tracing.md)
Unidirectional Path Tracing is a Monte Carlo method that traces sequences of connected rays (paths) from the camera into the scene. It estimates light transport by stochastically sampling surface scattering interactions and accumulating emitted or reflected light at each bounce. It sets itself apart from bidirectional methods by constructing paths solely from the camera, and from direct illumination-only methods by handling indirect bounces via Russian Roulette termination.

### [Path Tracing Extension with MIS](3291-path-tracing-extension-with-mis.md)
This method extends existing rays in a path tracing kernel by marching them through sparse voxel data, shading intersections using albedo and surface normals, and generating new ray directions via Multiple Importance Sampling (MIS) between sun disk and cosine-weighted hemisphere sampling. It differs from standard path tracing by decoupling the accumulation buffer from the pixel grid (via wavefront processing) and specifically handling sparse voxel geometry with axis-aligned bounding box intersection logic. It builds on [Path Tracing and Sampling](2526-path-tracing-and-sampling.md).

### [Path Tracing with Volume Interaction](3320-path-tracing-with-volume-interaction.md)
Path Tracing with Volume Interaction is a global illumination algorithm that handles light transport in participating media by treating volume intersections as potential scattering events within the path tracing loop, rather than relying solely on pre-integrated ray marching for direct lighting. It distinguishes itself from [Single Scattering Volume Rendering with Ray Marching](1532-single-scattering-volume-rendering-with-ray-marching.md) by supporting multiple scattering through recursive path extension, and from [Unidirectional Path Tracing](2558-unidirectional-path-tracing.md) by explicitly integrating volume interaction logic (surface vs. isotropic scattering decisions) directly into the primary and secondary ray generation steps.

### [Motion Blur](6441-motion-blur.md)
Motion Blur simulates the integration of light over a finite shutter interval $[t_0, t_1]$, resulting in the blurring of moving objects or camera motion during exposure. In path tracing, this is achieved by sampling a random time $t$ within the shutter interval for each ray, evaluating object transforms at that specific time, and accumulating the result.

### [Differentiable Shadow Kernel Sampling via Normal Distribution](8431-differentiable-shadow-kernel-sampling-via-normal-distributio.md)
This method provides an importance sampling technique for shadow offsets in differentiable path tracing by modeling the offset distribution as a Normal distribution kernel in parameter space. It solves the problem of generating differentiable shadow samples by deriving a closed-form Inverse Cumulative Distribution Function (ICDF) that maps uniform random variables to offset values. It is distinguished from standard shadow sampling by its explicit construction of a continuous, monotonic CDF over halfspaces to enable gradient-based optimization of scene parameters.

### [IADDF Path Tracing](9294-iaddf-path-tracing.md)
IADDF Path Tracing is a Monte Carlo rendering method that solves the classical rendering equation using Intrinsic Appearance Models driven by Probabilistic Directed Distance Fields (PDDF). It traces rays backwards from the camera to light sources, utilizing the DDF for geometry intersection and normals, a BRDF field for material appearance, and illumination fields for lighting. It is distinguished from forward path tracing by its eye-centric ray generation and from standard ray marching by its reliance on differentiable distance fields for implicit geometry representation.

### [Transmitted Caustic Estimation via Local Space Path Tracing](14540-transmitted-caustic-estimation-via-local-space-path-tracing.md)
An unbiased estimator for transmitted caustics through glass panels with surface perturbations, bubbles, and heterogeneous refractive index (RIF). It solves the difficulty of sampling Specular-Diffuse-Specular (SDS) paths in complex, non-planar glass geometries where standard bidirectional path tracers fail to converge efficiently. Unlike bidirectional methods, this approach effectively samples SDS paths by transforming the problem into a local panel space.

### Tree-based Edge Sampling for Secondary Visibility
A method for sampling edges for secondary visibility (shadow, reflection, global illumination) where the viewpoint is a shading point, analogous to many-lights sampling [S2]. It builds a tree data structure over the set of geometric edges [S2]. For each node in the tree, it collects summary statistics of the edges (e.g., total emission power, spatial bounding box, orientation ranges) to determine node importance [S2]. It traverses the tree to select edges, rejecting nodes that contain only non-silhouette edges relative to the current shading point [S2].

### Light Transport via Path Reversibility and Density Sampling
A method to calculate shading values for points in a scene by computing the probability of light rays from a source reaching the point and the probability of camera rays intersecting that point, leveraging light path reversibility [S3]. It selects $n_p$ points from the scene with high density [S3]. For a point light source at $x_l$ and a point $x$, it samples $n_s$ points $x_1 \dots x_{n_s}$ along the path between $x_l$ and $x$, where $x_{n_s} = x$ [S3]. It computes $q_{n_s}$ by applying the same sampling procedure from the camera origin to $x$ as used for the light source path [S3]. It utilizes $n_c$ viewpoints with the lowest rate of missing values to obtain the shading vector in specific order [S3]. It obtains $n_s$ sampling points by projecting pixels from these viewpoints along camera rays, determining projection depth using formula 8 [S3]. It applies post-processing to address holes in the shading map caused by occlusions and residual geometry details [S3]. The brightness is calculated as $b = p_{n_s} \cdot \frac{I}{\|x - x_l\|^2}$, where $b$ is brightness, $p_{n_s}$ is the probability of ray propagation to $x_{n_s}$, $I$ is light intensity, and $\|x - x_l\|$ is the distance [S3]. The shading value is $s = q_{n_s} \cdot b$, where $s$ is the shading value, $q_{n_s}$ is the probability of a camera ray intersecting the point, and $b$ is the brightness calculated previously [S3].

## Background
Path tracing originated in 1986 when James Kajiya introduced the "Rendering Equation," proposing a framework to uniformly describe natural light transport [S1, unofficial]. Kajiya treated light reflection as Monte Carlo integration based on probability distributions, comprehensively solving complex indirect light, soft shadows, and color bleeding [S1, unofficial]. It was improved in the 1990s by Eric Veach and others, increasing its practicality [S1, unofficial]. From the late 2000s, it became the standard method in major renderers such as Pixar's RenderMan, Blender Cycles, and Arnold [S1, unofficial]. Recently, NVIDIA's AI denoising techniques have made real-time applications realistic [S1, unofficial]. It is a pillar of physically based rendering (PBR) [S1, unofficial].

## Sources
[S1] 3Dレンダリング方式についてchatGPTに聞いてみた｜ほねぷー, https://note.com/honepoo/n/nc610518091f7, fetched 2026-10-30 (unofficial)
[S2] Physics-based differentiable rendering, https://doi.org/10.1145/3388769.3407454, fetched 2026-10-29
[S3] NeRF Synthesis with Shading Guidance, https://link.springer.com/chapter/10.1007/978-981-99-9666-7_16, fetched 2026-10-26
