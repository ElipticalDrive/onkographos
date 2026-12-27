# Condor

Also called: Condor et al

## Overview
Condor is a custom ray tracing solution designed for the physically accurate volumetric integration of 3D Gaussians, potentially including scattering effects [S1]. It distinguishes itself from standard rasterization-based splatting by computing true volume densities and alpha blending through ray marching, enabling differentiable analysis-by-synthesis [S1]. Unlike axis-aligned bounding box approaches, Condor uses icosahedrons to bound Gaussians and proposes an alternative kernel function to increase compactness [S1].

## How it works
Condor replaces the standard rasterization pipeline with a ray tracing approach to achieve physical accuracy in volumetric rendering of 3D Gaussians [S1].

**Inputs and Outputs:**
*   **Input:** Pretrained 3D Gaussian parameters (position, covariance, color, opacity) and camera ray origins/directions.
*   **Output:** Physically accurate pixel colors with volumetric integration.

**Data Structures:**
*   **Bounding Volumes:** Icosahedrons are used to bound the 3D Gaussians [S1]. The specific geometric construction of these icosahedrons relative to the Gaussian covariance is not detailed in the sources.
*   **Kernel Function:** An alternative kernel function is proposed to increase compactness [S1]. The exact mathematical form is not provided in the sources; the text notes that other works (like 3DGRT) use a modified kernel, but Condor's specific alternative is not defined [S1].

**Steps:**
1.  **Bounding:** Construct icosahedral bounding volumes for the 3D Gaussians [S1].
2.  **Ray Tracing:** Perform ray tracing against these icosahedral bounds to identify intersecting Gaussians [S1].
3.  **Volumetric Integration:** Compute physically accurate volumetric integration for the intersecting Gaussians, potentially including scattering effects [S1].
4.  **Alpha Blending:** Accumulate densities and alpha values through ray marching to produce the final pixel color [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Condor rendering pipeline
# Note: Specific implementation details for bounding volume construction and kernel function are not provided in sources [S1].

def condor_render(gaussians, rays):
    # 1. Construct icosahedral bounding volumes for Gaussians [S1]
    # Implementation detail missing in sources
    bounds = construct_icosahedral_bounds(gaussians)
    
    # 2. Ray trace against bounds to find candidates [S1]
    # Implementation detail missing in sources
    candidates = ray_trace_icosahedrons(bounds, rays)
    
    # 3. Perform volumetric integration with alternative kernel [S1]
    # The alternative kernel function is not defined in sources
    colors = []
    for ray, candidates_for_ray in candidates:
        density = 0.0
        accumulated_color = 0.0
        transmittance = 1.0
        
        # Sort candidates by distance along ray (order not specified in sources)
        sorted_candidates = sort_by_distance(candidates_for_ray, ray)
        
        for gaussian in sorted_candidates:
            # Compute intersection and density using alternative kernel [S1]
            # Specific kernel formula not provided in sources
            density_contribution = compute_density_with_alternative_kernel(gaussian, ray)
            
            # Volumetric integration step
            # Standard volume rendering equation: C = int(T(t) * c(t) * sigma(t) dt)
            # Implementation detail missing in sources
            transmittance *= exp(-density_contribution)
            accumulated_color += transmittance * gaussian.color * (1 - exp(-density_contribution))
            
        colors.append(accumulated_color)
        
    return colors
```

**Edge Cases and Pitfalls:**
*   **No Backward Pass:** The method does not offer a backward pass, limiting its use for gradient-based optimization [S1].
*   **Performance:** It reaches frame rates about 3× below standard 3DGS [S1].

## Subtopics

### [VoGE Ray Tracing (Fine Stage)](25235-voge-ray-tracing-fine-stage.md)
The VoGE Ray Tracing (Fine Stage) is the second phase of the VoGE rendering pipeline, performing exact ray-ellipsoid intersection tests and density accumulation for candidates identified by a preceding coarse rasterization stage.

## Operating characteristics
*   **Performance:** Frame rates are approximately 3× lower than standard 3DGS [S1].
*   **Accuracy:** Provides physically accurate volumetric integration, potentially including scattering [S1].
*   **Optimization:** Does not support backward pass for training [S1].
*   **Bounding:** Uses icosahedrons for bounding, which may offer tighter bounds than AABBs but at higher computational cost for construction/traversal [S1].

## Background
Condor was proposed by Condor et al. in 2025 [S1]. It is part of a broader trend of custom ray tracing solutions for 3D Gaussians, alongside works like 3DGRT, EVER, and REdiSplats [S1]. The work aims to address the lack of physical accuracy in standard rasterization-based splatting by enabling true volumetric integration [S1].

## Sources
[S1] GRay: Ray Tracing 3D Gaussians Near the Speed of Splats, https://doi.org/10.1145/3804496, fetched 2026-10-29
