# Surface Point Sampling for SDFs

Also called: Forplane Rendering Procedure, Sphere Tracing Surface Sampling

## Overview
Surface Point Sampling for SDFs is a method for generating geometric samples and rendering implicit surfaces defined by Signed Distance Functions (SDFs) [S1, S2]. It solves the problem of efficiently locating surface intersections and extracting features for rendering or training by combining uniform ray casting with SDF-based filtering [S1, S2]. Unlike standard sphere tracing which terminates at the first hit, this method often generates a distribution of points around the surface to support neural field training or advanced rendering pipelines [S1, S2]. It sets itself apart from [Fixed Step Ray Marching](3136-fixed-step-ray-marching.md) by using the SDF value to guide the density of samples, and from [SDF Normal Estimation via Finite Differences](4619-sdf-normal-estimation-via-finite-differences.md) by focusing on the spatial distribution of query points rather than just gradient computation [G].

## How it works
The method operates by casting rays into the scene, evaluating the SDF along these rays, and filtering or processing the resulting points to form a surface representation or render a frame [S1, S2].

### Inputs and Outputs
*   **Inputs**:
    *   Ray definition $r(t) = \mathbf{o} + t\mathbf{d}$, where $\mathbf{o}$ is the origin and $\mathbf{d}$ is the normalized direction [S1, S2].
    *   SDF function $f(\mathbf{p})$ [S1, S2].
    *   Optional: Indicator grid $G_o$ for filtering [S2].
    *   Optional: Neural network $\theta$ for feature prediction [S2].
*   **Outputs**:
    *   Set of surface points $P$ [S1, S2].
    *   Rendered color $\hat{C}$ and depth $\hat{D}$ [S2].

### Data Structures
*   **Point Set $P_u$**: Uniformly sampled points along the ray or in the bounding volume [S1, S2].
*   **Point Set $P$**: Filtered points distributed around the surface, obtained via $G_o(P_u)$ [S2].
*   **Feature Vector $v(x, y, z, \tau)$**: Initialized to 1, updated via interpolation [S2].
*   **Encoding $b(x, y, z, \tau)$**: Positional encoding of coordinates [S2].

### Steps
1.  **Uniform Sampling**:
    *   Sample points uniformly in the bounding volume $B = [-1, 1]^3$ or uniformly along the ray $r(t)$ to form $P_u$ [S1, S2].
    *   Alternatively, choose random points on a sphere to form ray directions [S1].

2.  **Surface Hit Testing (Sphere Tracing)**:
    *   For each ray, test if it hits the surface using sphere tracing [S1].
    *   Evaluate $d = f(\mathbf{p})$ at current position $\mathbf{p} = \mathbf{o} + t\mathbf{d}$ [S1, S2].
    *   If $d < \epsilon$ (convergence threshold), record the hit [S1].
    *   Continue sampling rays until enough hits are found [S1].

3.  **Filtering via Indicator Grid (Optional)**:
    *   Pass $P_u$ through an indicator grid $G_o$ to obtain sample points $P$ distributed around the surface [S2].

4.  **Feature Extraction and Rendering (Neural SDF Variant)**:
    *   For each point $P(x, y, z, \tau)$ in $P$:
        *   Initialize feature vector $v(x, y, z, \tau) \leftarrow 1$ [S2].
        *   Iterate over 4 levels of static and dynamic fields $\{V^s_{3d}, V^d_{3d}\}_4$ and dimension pairs $(xy, xz, x\tau, yz, y\tau, z\tau)$ [S2].
        *   For each grid $G$ and pair $ij$, perform bi-linear interpolation $B(G, i, j)$ and update $v$ via element-wise multiplication: $v \leftarrow v \odot B(G, i, j)$ [S2].
        *   Concatenate coordinate-time encoding $b(x, y, z, \tau)$ with interpolated features $v(x, y, z, \tau)$ [S2].
        *   Pass features through a tiny MLP $\theta$ to predict color $c_i$ and density $\sigma_i$ [S2].
    *   Render expected color $\hat{C}$ and depth $\hat{D}$ by integrating radiance and density along the ray:
        $$ \hat{C} = \int_{t_n}^{t_f} w(t) \cdot c(r(t), d) \, dt, \quad \hat{D} = \int_{t_n}^{t_f} w(t) \cdot t \, dt $$
        where $w(t) = \exp\left(-\int_{t_n}^{t} \sigma(r(s)) \, ds\right) \sigma(r(t))$ [S2].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def surface_point_sampling_sdf(ray_o, ray_d, sdf_func, indicator_grid=None, mlp=None, max_steps=64, epsilon=1e-4, max_dist=10.0):
    """
    Samples points along a ray using SDF sphere tracing and optionally renders them.
    
    Args:
        ray_o: Camera origin (3,)
        ray_d: Ray direction (3,)
        sdf_func: Function f(p) returning signed distance
        indicator_grid: Optional grid for filtering points
        mlp: Optional neural network for color/density prediction
        max_steps: Maximum sphere tracing iterations
        epsilon: Convergence threshold and minimum step size
        max_dist: Maximum ray distance for escape
        
    Returns:
        points: List of surface points
        color: Rendered color (3,) or None
        depth: Rendered depth (float) or None
    """
    # Sphere Tracing
    t = 0.0
    hit_point = None
    for _ in range(max_steps):
        p = ray_o + t * ray_d
        d = sdf_func(p)
        if d < epsilon:
            hit_point = p
            break
        if t > max_dist:
            break
        # Clamp step to epsilon to prevent zero-step infinite loops and precision drift
        step = max(d, epsilon)
        t += step

    if hit_point is None:
        return [], None, None

    points = [hit_point]
    if indicator_grid is not None:
        points = indicator_grid.filter(points)

    if mlp is not None:
        # Discrete volume rendering integration matching w(t) formula [S2]
        color_acc = [0.0, 0.0, 0.0]
        depth_acc = 0.0
        transmittance = 1.0
        t = 0.0
        for _ in range(max_steps):
            p = ray_o + t * ray_d
            d = sdf_func(p)
            step = max(d, epsilon)
            t += step

            # One-blob positional encoding for 4D coordinates (x, y, z, tau) [S2]
            b = []
            for coord in p:
                for k in range(4):
                    b.append(math.sin(2**k * math.pi * coord))
                    b.append(math.cos(2**k * math.pi * coord))
            
            # Feature vector initialization and interpolation placeholder
            v = [1.0]
            # In practice, v is updated via element-wise multiplication with interpolated grid values [S2]
            
            features = b + v
            c, sigma = mlp(features)

            alpha = 1.0 - math.exp(-sigma * step)
            weight = transmittance * alpha
            color_acc = [color_acc[i] + weight * c[i] for i in range(3)]
            depth_acc += weight * t
            transmittance *= (1.0 - alpha)

            if alpha > 0.999:
                break

        return points, color_acc, depth_acc
    return points, None, None
```

### Parameters
*   $\epsilon$: Convergence threshold. Not given in the sources.
*   $t_{max}$: Maximum ray distance. Not given in the sources.
*   $B$: Bounding volume, e.g., $[-1, 1]^3$ [S1].

### Edge Cases and Pitfalls
*   **Precision**: SDF evaluation must be accurate to avoid penetration or gaps [S1].
*   **Boundaries**: Not given in the sources.
*   **Degenerate Input**: If the SDF is not Lipschitz continuous with constant 1, sphere tracing may overshoot the surface [G].

## Subtopics

### [Near-Surface Point Sampling](2910-near-surface-point-sampling.md)
Near-Surface Point Sampling generates a non-uniform distribution of query points for training implicit surface representations, specifically Signed Distance Fields (SDFs). It samples points non-uniformly near the surface, where most points are close to the surface and some are sampled uniformly. It is chosen when training data requires high density near the zero-level set to improve surface accuracy. Link: [Near-Surface Point Sampling](2910-near-surface-point-sampling.md).

### [Surfel Parameterization from Mesh Sampling](4501-surfel-parameterization-from-mesh-sampling.md)
Surfel parameterization from mesh sampling is a method to estimate surfel parameters (tangent vectors and scales) for a point cloud sampled from a triangle mesh, where point positions and face normals are obtained directly from sampling, and remaining parameters are estimated from the local neighborhood structure. It builds on [Surface Point Sampling for SDFs](2708-surface-point-sampling-for-sdfs.md) by providing the geometric primitives (tangents and scales) necessary for splatting or kernel-based rendering [G]. It differs from [Near-Surface Point Sampling](2910-near-surface-point-sampling.md) and [SDF-guided Sampling](7324-sdf-guided-sampling.md) by focusing on the parameterization of existing samples rather than the generation of new samples, and from [Bidirectional Projective Sampling](8824-bidirectional-projective-sampling.md) by relying on local neighborhood statistics rather than ray-casting geometry [G]. Link: [Surfel Parameterization from Mesh Sampling](4501-surfel-parameterization-from-mesh-sampling.md).

### [SDF-guided Sampling](7324-sdf-guided-sampling.md)
SDF-guided sampling is a ray sampling strategy that uses a surface field to estimate ray-surface intersections, followed by fine-grained sampling around the intersection point to accelerate rendering and emphasize the relationship between surface and radiance fields. Unlike standard uniform or stratified sampling, this method leverages the geometric prior of the field to localize the surface, reducing the number of sampling points required for integration. It builds on [Surface Point Sampling for SDFs](2708-surface-point-sampling-for-sdfs.md) by explicitly using the field threshold crossing to define the sampling interval for the radiance field. Link: [SDF-guided Sampling](7324-sdf-guided-sampling.md).

### [Bidirectional Projective Sampling](8824-bidirectional-projective-sampling.md)
Bidirectional Projective Sampling is a boundary sampling method for physics-based differentiable rendering that generates seed rays from both sensors and emitters to initialize a guiding structure, addressing inefficiencies when scenes contain small-area lights at a distance. It improves upon Zhang et al.'s projective sampling by incorporating rays emitted directly from small-area emitters into the seed ray set during the projection operation, ensuring all successfully projected rays contribute to the guiding structure regardless of emitter size. Unlike previous methods that rely solely on sensor-spawned rays, which have a near-zero probability of intersecting small-area emitters, this method guarantees intersection by explicitly sampling from the emitter, thereby maximizing contribution to the boundary integral. Link: [Bidirectional Projective Sampling](8824-bidirectional-projective-sampling.md).

### [Explicit Sampling for Point Cloud Extraction](9293-explicit-sampling-for-point-cloud-extraction.md)
Explicit Sampling is a method to extract a point cloud (PC) from a Probabilistic Directed Distance Field (PDDF) or Directed Distance Field (DDF) by projecting uniformly sampled points from a bounding box onto the shape surface $S$. It solves the problem of converting implicit field representations into explicit geometric primitives for evaluation metrics like Chamfer distance. Unlike its siblings, it relies on a simple shoot-and-cast strategy using weighted direction composition to find valid surface intersections, without guaranteeing uniform sampling density over the shape. Link: [Explicit Sampling for Point Cloud Extraction](9293-explicit-sampling-for-point-cloud-extraction.md).

### [Multi-view Feature Consistency via Linear Interpolation](10227-multi-view-feature-consistency-via-linear-interpolation.md)
This method extracts a differentiable surface point from volume rendering samples by linearly interpolating SDF zero-crossings, enabling the enforcement of multi-view feature consistency constraints. It differs from sibling methods by relying on the hierarchical sampling density near the surface to approximate the zero-crossing with a single secant step, rather than recursive root-finding or mesh-based parameterization. Link: [Multi-view Feature Consistency via Linear Interpolation](10227-multi-view-feature-consistency-via-linear-interpolation.md).

### [NeuS Sampler](18461-neus-sampler.md)
The NeuS Sampler is an iterative importance sampling method for Neural Surface Signed Distance Functions (SDFs) that refines sample distributions along rays by merging new high-probability points with existing ones. It distinguishes itself from static sampling strategies by dynamically adjusting the "softness" of the SDF-to-alpha conversion via a fixed variance parameter that scales exponentially with iteration count, ensuring robust convergence near the surface. Link: [NeuS Sampler](18461-neus-sampler.md).

### [Relaxed Boundary Integral Method](20917-relaxed-boundary-integral-method.md)
The Relaxed Boundary Integral Method computes the gradient of rendered images with respect to scene parameters by approximating the boundary integral term in the differentiable rendering equation. It solves the problem of accurately estimating derivatives for rays that graze the surface (silhouette rays), where standard ray marching fails due to discontinuous visibility changes. It sets itself apart from sibling methods by relaxing the strict surface intersection condition ($\text{SDF}=0$) to a band ($0 < \text{SDF} < \epsilon$), yielding more uniform samples around the silhouette compared to relaxing the directional derivative condition, which produces tangential intersections sensitive to curvature. Link: [Relaxed Boundary Integral Method](20917-relaxed-boundary-integral-method.md).

### Projection Point Integration
Projection Point Integration incorporates projection points derived from gradient information into the power diagram computation to accurately capture the underlying surface, particularly in regions with complex topology or fine details [S3]. Projection points are especially valuable for reconstructing thin structures, sharp edges, and regions with high curvature variation that might otherwise be inadequately captured by discrete SDF sampling points alone [S3]. The baseline method using only sampling points without projections exhibits substantial topological defects and missing features, whereas the projection-enhanced approach preserves topological integrity [S3].

### SDF Warp Field Sampling
SDF Warp Field Sampling samples a warp field for moving geometries defined by a Signed Distance Function (SDF) by tracing an auxiliary ray in a direction sampled from a von Mises-Fisher distribution and computing convolution weights based on the SDF boundary intersection [S4, unofficial]. The auxiliary ray direction is detached (`dr.detach(ray.d)`) when creating the frame to prevent gradients from flowing through the primary ray direction during the warp field sampling [S4, unofficial].

### SDF Sample Merging
SDF Sample Merging merges two sets of ray samples (existing and new importance samples) into a single sorted set of bins, returning the merged RaySamples object and the indices used to reorder the SDF values from the previous step [S5, unofficial].

## Operating characteristics
*   **Time Complexity**: Depends on the number of sphere tracing steps, which is logarithmic in the inverse of the precision for smooth SDFs [G]. Neural evaluation adds MLP inference cost [S2].
*   **Memory Complexity**: Not given in the sources.
*   **Strengths**: Not given in the sources.
*   **Limitations**: Not given in the sources.
*   **When to use**: When implicit representations are preferred or when mesh extraction is not available [S1].
*   **When not to use**: Not given in the sources.

## Background
Surface Point Sampling for SDFs is a general technique used in neural implicit representations and differentiable rendering [S1, S2][S4, S5, unofficial]. It builds on the foundational sphere tracing algorithm by Williams [S1]. The method is widely used in neural implicit representations and differentiable rendering [S1][S4, S5, unofficial].

## Sources
[S1] Neural Geometric Level of Detail: Real-time Rendering with Implicit 3D Shapes, https://doi.org/10.1109/cvpr46437.2021.01120, fetched 2026-10-26
[S2] Efficient Deformable Tissue Reconstruction via Orthogonal Neural Plane, https://doi.org/10.1109/tmi.2024.3388559, fetched 2026-10-26
[S3] Power Diagram Enhanced Adaptive Isosurface Extraction From Signed Distance Fields., https://doi.org/10.1109/tvcg.2026.3685989, fetched 2026-10-26
[S4] Differentiable Signed Distance Function Rendering, https://github.com/rgl-epfl/differentiable-sdf-rendering, fetched 2026-10-26 (unofficial)
[S5] nerfstudio-project/nerfstudio, https://github.com/nerfstudio-project/nerfstudio, fetched 2026-10-26 (unofficial)
