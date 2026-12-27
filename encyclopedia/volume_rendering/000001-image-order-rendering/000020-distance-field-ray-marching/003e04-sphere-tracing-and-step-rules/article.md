# Sphere Tracing and Step Rules


## Overview
Sphere Tracing is a ray marching algorithm for rendering implicit surfaces defined by Signed Distance Functions (SDFs) [G]. It iteratively advances a ray along its direction by a step size equal to the SDF value at the current position [G]. It solves the problem of rendering complex, procedurally defined geometry without explicit mesh topology, relying on the Lipschitz continuity of the SDF to guarantee that the ray never skips over the surface [G]. It is distinct from [Fixed Step Ray Marching](3136-fixed-step-ray-marching.md) which uses constant steps, and from [Relaxed Sphere Tracing](9463-relaxed-sphere-tracing.md) which scales the step size for acceleration, by using the conservative SDF lower bound as the sole step determinant [G].

## Shared principles
The algorithm operates on a ray $r(t) = \mathbf{o} + t\mathbf{d}$, where $\mathbf{o}$ is the origin and $\mathbf{d}$ is the normalized direction vector [G]. The scene is defined by a Signed Distance Function $f: \mathbb{R}^3 \to \mathbb{R}$ that satisfies the 1-Lipschitz condition: $|f(\mathbf{p}_1) - f(\mathbf{p}_2)| \le \|\mathbf{p}_1 - \mathbf{p}_2\|$ [G]. This property ensures that $f(\mathbf{p})$ is a safe lower bound on the Euclidean distance from point $\mathbf{p}$ to the zero-level set (surface) of $f$ [G].

The core loop initializes the accumulated distance $t = 0$ [G]. In each iteration:
1. The current point is computed as $\mathbf{p} = \mathbf{o} + t\mathbf{d}$ [G].
2. The SDF is evaluated: $d = f(\mathbf{p})$ [G].
3. If $d < \epsilon$ (where $\epsilon$ is a small convergence threshold), the surface is considered hit, and the loop terminates [G].
4. If $t > t_{max}$ (maximum ray distance), the ray has escaped, and the loop terminates [G].
5. The ray is advanced: $t \leftarrow t + d$ [G].

Scene composition is achieved by combining primitive SDFs using set operations: union is $\min(f, g)$, intersection is $\max(f, g)$, and difference is $\max(f, -g)$ [G]. Transformations are applied to the query point $\mathbf{p}$ before evaluation [G].

## Subtopics

### [Quadric Tracing](1866-quadric-tracing.md)
Accelerates sphere tracing by precomputing an augmented distance field using quadric surfaces to bound scene geometry, reducing SDF evaluations. Chosen when scene complexity or proximity to surfaces slows standard tracing. See [Quadric Tracing](1866-quadric-tracing.md).

### [Volumetric Raymarching with SDF Density](4484-volumetric-raymarching-with-sdf-density.md)
Adapts sphere tracing to render volumetric objects by treating the SDF as a density field rather than a surface boundary, marching with constant steps to accumulate color and alpha. Chosen for compact procedural representation of volumes like clouds or smoke. See [Volumetric Raymarching with SDF Density](4484-volumetric-raymarching-with-sdf-density.md).

### [Bidirectional Sphere Tracing](7433-bidirectional-sphere-tracing.md)
Mitigates convergence failures when rays miss surface edges or intersect non-orthogonally by using forward and backward tracing to narrow the candidate range, then refining with solvers. Chosen for robust surface extraction where standard tracing fails. See [Bidirectional Sphere Tracing](7433-bidirectional-sphere-tracing.md).

### [Relaxed Sphere Tracing](9463-relaxed-sphere-tracing.md)
Accelerates traversal by scaling the conservative step size by $1 + \omega$, reverting to standard steps if unbounding spheres become disjoint. Chosen for performance on smooth or distant surfaces. See [Relaxed Sphere Tracing](9463-relaxed-sphere-tracing.md).

### [Cloud Tracing with Pseudo-Spheroids](13376-cloud-tracing-with-pseudo-spheroids.md)
Renders volumetric clouds by tracing rays through randomized bounded-surface volumes (pseudo-spheroids) and sampling noise only inside them. Chosen for optimizing cloud rendering by discarding empty space. See [Cloud Tracing with Pseudo-Spheroids](13376-cloud-tracing-with-pseudo-spheroids.md).

### [Ray Marching with Spherical Harmonics (SH) Basis](15339-ray-marching-with-spherical-harmonics-sh-basis.md)
Performs differentiable volume rendering by parameterizing radiance and density with SH basis functions, enabling end-to-end training of neural radiance fields. Chosen for smooth view-dependent effects and gradient propagation. See [Ray Marching with Spherical Harmonics (SH) Basis](15339-ray-marching-with-spherical-harmonics-sh-basis.md).

### [Adaptive Step Size and Termination](22464-adaptive-step-size-and-termination.md)
Defines control logic for dynamic step size adjustment and termination conditions to balance efficiency and fidelity. Chosen when strict SDF lower-bounding is too slow or when volumetric early termination is needed. See [Adaptive Step Size and Termination](22464-adaptive-step-size-and-termination.md).

### [PhaseTree](23065-phasetree.md)
Extends sphere tracing to handle multiphase configurations by encoding the signed distance to phase interfaces and local phase IDs. Chosen for modeling complex topologies and material interfaces. See [PhaseTree](23065-phasetree.md).

### [Multiscale Sphere Tracing](24491-multiscale-sphere-tracing.md)
Optimizes rendering of neural SDFs by using coarse approximations to reach a surface neighborhood before refining with finer models. Chosen to minimize iteration overhead for complex neural implicit surfaces. See [Multiscale Sphere Tracing](24491-multiscale-sphere-tracing.md).

### [Boundary-aware warping for SDFs](24512-boundary-aware-warping-for-sdfs.md)
Computes correct gradients for SDF rendering with respect to geometric parameters by reparameterizing the rendering integral to handle visibility discontinuities. Chosen for differentiable rendering and optimization. See [Boundary-aware warping for SDFs](24512-boundary-aware-warping-for-sdfs.md).

### Chunked Sphere Tracing
Chunked Sphere Tracing processes rays in batches to manage memory or parallelism constraints. It splits the total number of rays $N$ into chunks of size `chunk_size`, slices the ray bundle for each chunk, calls the parent forward method to compute colors, and concatenates the results along dimension 0 [S2, unofficial].

## Background
Sphere Tracing was introduced as a variation of standard Ray Tracing, specifically designed for execution on graphics processing units (GPUs) [S1, unofficial]. The algorithm was assessed for performance on conventional 3D graphics cards, which are optimized for polygon-based rendering, revealing that Sphere Tracing could be slow on such hardware due to its iterative nature and lack of geometric primitives [S1, unofficial].

## Sources
[S1] Sphere Tracing GPU An evaluation of the Sphere Tracing algorithm and a GPU designed to run it, https://openalex.org/W2752312465, fetched 2026-10-26 (unofficial)
[S2] Fhz2346/Neural-Volume-Rendering-and-Surface-Rendering, https://github.com/Fhz2346/Neural-Volume-Rendering-and-Surface-Rendering, fetched 2026-10-27 (unofficial)
