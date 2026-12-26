# Volume Scattering Refactoring

Also called: volume scattering path tracer refactoring

## Overview
Volume Scattering Refactoring is a structural optimization for volumetric path tracing that treats volume scattering identically to surface scattering by delegating distance sampling to visitors and wrapping phase functions in a BSDF interface [S1, unofficial]. It sets itself apart from standard volumetric path tracers by eliminating dedicated marching functions and integrating direct lighting via a single distance sample per bounce, which allows for higher ray throughput with negligible quality loss compared to methods that integrate lighting over multiple samples [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A ray and a parent shading point (which may or may not have hit a volume) [S1, unofficial].
*   **Output:** The computed radiance contribution at the next shading point [G].

**Data Structures:**
*   **Shading Point:** Contains a boolean flag `hit_volume` indicating if the point lies within participating media [S1, unofficial].
*   **BSDF Wrapper:** A generic interface that wraps volume phase functions, allowing them to be treated like surface BSDFs for direct lighting integration and bounces [S1, unofficial].
*   **Visitor Pattern:** Used to determine the next shading point. The specific logic for distance sampling is encapsulated in visitors, allowing importance sampling to depend on scene lights (backward tracing) or camera (forward tracing) [S1, unofficial].

**Steps:**
1.  **Entry Detection:** When a volume is entered, the general `PathTracer::trace` function is called instead of a dedicated volume marching function [S1, unofficial].
2.  **Distance Sampling:** The system samples the distance to the next scattering event. This step is delegated to visitors to allow importance sampling strategies [S1, unofficial].
3.  **Shading Point Creation:** A volumetric shading point is created at the sampled distance. This point includes information about the phase function at that location [S1, unofficial].
4.  **BSDF Wrapping:** The phase function at the shading point is wrapped in a BSDF wrapper. This enables the use of general direct lighting integration and bounce logic, identical to surface scattering [S1, unofficial].
5.  **Intersection Tracing:** The intersector traces the ray to find the next intersection. If the parent shading point hit a volume, the `parent_shading_point` is set to `nullptr` before checking assembly tree intersections [S1, unofficial].
6.  **Self-Intersection Handling:** Self-intersections are only reported if `m_report_self_intersections` is true AND the parent shading point did NOT hit a volume [S1, unofficial].
7.  **Lighting Integration:** Direct lighting is integrated using the single distance sample obtained in Step 2. This sample is used for both determining the bounce and integrating direct lighting [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def trace_volume_scattering(ray, parent_shading_point, scene, m_report_self_intersections):
    # Step 1: Entry is handled by the general PathTracer::trace function
    
    # Step 2: Delegate distance sampling to visitors
    distance = visitor_sample_distance(ray, scene)
    
    # Step 3: Create volumetric shading point at sampled distance
    position = ray.origin + ray.direction * distance
    phase_function = scene.get_phase_function(position)
    shading_point = ShadingPoint(position, phase_function, hit_volume=True)
    
    # Step 4: Wrap phase function in BSDF wrapper
    bsdf = BSDFWrapper(phase_function)
    
    # Step 5: Intersection tracing with parent nullification if volume hit
    effective_parent = None
    if parent_shading_point is not None and parent_shading_point.hit_volume():
        effective_parent = None
    else:
        effective_parent = parent_shading_point
        
    next_hit = intersector_trace_ray(ray, effective_parent, scene)
    
    # Step 6: Self-intersection handling
    if m_report_self_intersections and effective_parent is not None and not effective_parent.hit_volume():
        report_self_intersection(next_hit, effective_parent)
        
    # Step 7: Integrate direct lighting using the single distance sample
    direct_light = integrate_direct_lighting(shading_point, bsdf, scene.lights, distance)
    
    # Compute bounce using the wrapped BSDF
    bounce = compute_bounce(shading_point, bsdf, next_hit)
    
    return direct_light + bounce

# Helper definitions (standard operations)
def visitor_sample_distance(ray, scene):
    # Standard distance sampling delegated to visitors
    return scene.sample_distance(ray)

def BSDFWrapper(phase_function):
    # Wraps phase function to behave like a surface BSDF
    return {"phase_function": phase_function, "type": "bsdf"}

def intersector_trace_ray(ray, parent, scene):
    # Standard ray intersection with assembly tree
    return scene.trace_assembly_tree(ray, parent)

def report_self_intersection(hit, parent):
    # Standard self-intersection reporting
    pass

def integrate_direct_lighting(shading_point, bsdf, lights, distance):
    # Standard direct lighting integration using the sampled distance
    return sum(light.eval(shading_point, bsdf) for light in lights)

def compute_bounce(shading_point, bsdf, next_hit):
    # Standard bounce computation using wrapped BSDF
    return bsdf.sample_phase(shading_point, next_hit)
```

**Parameters:**
*   `m_report_self_intersections`: Boolean flag controlling self-intersection reporting. Typically `true` for surface rendering, but logic is modified for volumes [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Non-homogeneous Volumes:** Integrating direct lighting over the entire ray via several distance samples does not fit well with the path tracing architecture and is not applicable to non-homogeneous volumes [S1, unofficial].
*   **Variance vs Performance:** Using one distance sample for both determining the bounce and direct lighting integration allows tracing more rays per second with overall result quality not much worse than the original method [S1, unofficial].

## Operating characteristics
*   **Measured Performance:** Traces more rays per second with overall result quality not much worse than the original method that integrates lighting over multiple samples [S1, unofficial].
*   **Strengths:** Simplifies the path tracing architecture by unifying volume and surface scattering; improves performance by reducing the number of distance samples needed for lighting integration [S1, unofficial].
*   **Limitations:** May increase variance in non-homogeneous volumes due to the use of a single distance sample for lighting integration [S1, unofficial].
*   **When to Use:** When performance is critical and the scene contains homogeneous or mildly heterogeneous volumes [S1, unofficial].
*   **When Not to Use:** When high accuracy in complex, non-homogeneous volumes is required, or when variance reduction through multiple lighting samples is necessary [S1, unofficial].

## Background
Volume Scattering Refactoring was introduced in the Appleseed renderer as part of a pull request to refactor distance sampling for volumes [S1, unofficial]. The goal was to integrate volume scattering into the existing path tracing structure more seamlessly, treating it similarly to surface scattering to simplify the codebase and improve performance [S1, unofficial].

## Sources
[S1] Refactor volume scattering so it fits to the PathTracer structure Refactor volume scattering so it fits to the PathTracer structure, https://github.com/appleseedhq/appleseed/pull/1705/commits/88b5213ca2b64ae6189c272a7fdf57b3ad0a6af1, fetched 2026-11-08 (unofficial)
