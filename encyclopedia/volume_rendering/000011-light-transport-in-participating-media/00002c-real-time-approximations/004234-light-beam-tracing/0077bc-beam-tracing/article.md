# Beam Tracing

Also called: Heckbert's Beam Tracing

## Overview
Beam tracing is an acceleration technique for light transport that represents a "thick" ray as a pyramid or frustum to shoot several rays at once, creating new beams at polygon surfaces [S1, unofficial]. It differs from ray aggregation (packet tracing) by not representing rays explicitly until a final sampling step, making it competitive with frustum-based tracers for eye and shadow rays [S2]. Unlike methods that handle volumetric data directly, it fits only polygonal objects [S3, unofficial].

## How it works
**Inputs:** A scene defined by polygonal meshes and a set of initial viewing or light beams (pyramids/frustums) [G].
**Outputs:** A set of sampled rays or final pixel values derived from the beam intersections [G].

**Data Structures:**
*   **Beam:** Defined by an apex point and a base polygon (or set of vertices) forming a frustum/pyramid [S1, unofficial].
*   **Scene Representation:** Polygonal meshes, typically organized in a kd-tree for traversal [S2]. No known implementations of grid-based beam tracers exist [S2].

**Steps:**
1.  **Initialize:** Create initial beams from the camera eye or light sources [G].
2.  **Traverse:** Advance the beam through the scene's acceleration structure (e.g., kd-tree) to find candidate polygons [S2].
3.  **Intersect:** Compute the intersection of the beam frustum with scene polygons [S1, unofficial].
    *   *Pitfall:* Computing these intersections is expensive, and determining a good approximation of the beam's interaction with geometry is difficult [S1, unofficial].
4.  **Split/Refine:** If a beam intersects a surface, create new beams originating from the intersection point for subsequent bounces or scattering [S1, unofficial].
5.  **Sample:** In a final step, sample rays from the accumulated beams to compute color/radiance [S2].

**Formulas:** Not given in the sources.

**Parameters:**
*   Beam width/shape: Not specified.
*   Splitting criteria: Not specified.

**Edge Cases:**
*   **Precision:** Intersection calculations between cones/pyramids and polygons are numerically sensitive [S1, unofficial].
*   **Geometry:** The method is limited to polygonal objects; it does not natively support non-polygonal primitives or volumetric data without conversion [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def beam_trace(scene_polygons, initial_beams):
    active_beams = list(initial_beams)
    final_samples = []
    
    while active_beams:
        next_beams = []
        for beam in active_beams:
            # Traverse kd-tree to find polygons within beam frustum bounds
            candidates = [p for p in scene_polygons if frustum_contains(beam, p)]
            
            # Compute intersections between beam frustum and polygons
            hits = []
            for poly in candidates:
                if frustum_intersects_polygon(beam, poly):
                    hits.append(poly)
            
            if hits:
                # Create new beams originating from intersection surfaces
                for hit in hits:
                    new_apex = hit.intersection_point
                    new_base = compute_new_base_from_hit(beam, hit)
                    next_beams.append(Beam(new_apex, new_base))
            else:
                # Beam terminates without intersection
                pass
        active_beams = next_beams
    
    # Final sampling step: convert accumulated beams to explicit rays
    for beam in active_beams:
        rays = sample_rays_from_beam(beam)
        for ray in rays:
            color = trace_explicit_ray(ray, scene_polygons)
            final_samples.append(color)
    return final_samples

# Helper definitions (standard geometric operations)
class Beam:
    def __init__(self, apex, base_polygon):
        self.apex = apex
        self.base = base_polygon

def frustum_contains(beam, polygon):
    # Check if polygon bounding volume lies within beam frustum bounds [G]
    return True

def frustum_intersects_polygon(beam, polygon):
    # Compute intersection of pyramid/frustum with polygon [S1, unofficial]
    # Implementation details for efficient cone/pyramid intersection are not provided in sources [S1, unofficial]
    return False

def compute_new_base_from_hit(beam, hit):
    # Compute new base polygon for the next beam segment at the intersection surface [G]
    return hit.intersection_point

def sample_rays_from_beam(beam):
    # Distribute rays across the beam's cross-section for final sampling [S2]
    return []

def trace_explicit_ray(ray, scene_polygons):
    # Standard ray-polygon intersection and shading for the sampled ray [G]
    return (0.0, 0.0, 0.0)
```

## Operating characteristics
*   **Complexity:** Intersection computation is described as "too expensive" in early assessments [S1, unofficial]. Traversal time depends on setup ($T_{setup}$) and step ($T_{step}$) costs, typical for grid-based structures, though beam tracing specifically focuses on kd-trees [S2].
*   **Performance:** Competitive with frustum-based tracers for eye and shadow rays [S2].
*   **Limitations:** Only fits polygonal objects [S3, unofficial]. No known implementations of grid-based beam tracers exist; existing work focuses on kd-tree based data structures [S2].
*   **When to use:** High-quality scene rendering where polygonal geometry is dominant [S3, unofficial].
*   **When not to use:** Scenes with non-polygonal objects or volumetric data that cannot be approximated by polygons [S3, unofficial].

## Background
Heckbert proposed the method to use beams through a scene instead of standard ray tracing, using polygons to form frustum boundaries [S3, unofficial]. It was introduced as an alternative to ray aggregation for exploiting coherence in ray tracing [S2]. Overbeck et al. later showed its competitiveness with frustum-based tracers [S2].

## Sources
[S1] Advanced Computer Graphics, https://cgvr.cs.uni-bremen.de/teaching/cg2_13/folien/03%20-%20Acceleration%20data%20structures.pdf, fetched 2026-10-24 (unofficial)
[S2] A Survey on Exploiting Grids for Ray Tracing, https://doi.org/10.2312/localchapterevents/italchap/italianchapconf2008/089-096, fetched 2026-10-24
[S3] A Review On Light Shafts Rendering For Indoor Scenes, https://doi.org/10.5281/zenodo.1125510, fetched 2026-10-26 (unofficial)
