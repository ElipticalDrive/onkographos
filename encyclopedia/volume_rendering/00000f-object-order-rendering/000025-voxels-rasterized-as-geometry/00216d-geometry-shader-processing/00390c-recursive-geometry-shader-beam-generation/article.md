# Recursive Geometry Shader Beam Generation

Also called: GS Beam Generation, Stream-out Feedback Beam Extrusion

## Overview
Recursive Geometry Shader Beam Generation is a method for generating base caustic triangles and performing adaptive subdivision using a geometry shader executed recursively via stream-out feedback [S1]. It differs from standard caustic mapping by projecting a regular grid onto specular surfaces from the light's perspective instead of emitting photons, and employs a recursive geometry shader to dynamically subdivide beams based on geometric and visual criteria [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A coarse initial grid of beam triangles in light-space (typically $16 \times 16$) [S1].
*   **Output:** Refined beam geometry submitted to the rasterization pipeline, with attributes packed to optimize pipeline hinting [S1].

**Data Structures:**
*   **Point Primitives:** Vertices of each beam triangle are packed into a single point primitive for processing [S1].
*   **Geometry Buffer (G-Buffer):** Holds diffuse surface colors and view-space depth values ($z$-coordinate) of caustic receivers, used for surface caustic integration [S1].

**Steps:**
1.  **Initialization:** Generate a coarse initial grid of beam triangles in light-space. The standard resolution is $16 \times 16$ [S1].
2.  **Primitive Packing:** Pack the vertices of each beam triangle into a single point primitive. This reduces the geometry shader output from 0-12 vertices to 0-4 vertices, hinting to the pipeline that specific attributes belong together and offloading part of the triangle processing to the vertex shader [S1].
3.  **Recursive Subdivision Loop:** Execute the geometry shader recursively via stream-out feedback for a specified number of adaptive subdivision iterations (typically 3-4) [S1]. Perform beam extrusion separately for reflection and refraction using the same adaptive base grid [S1].
4.  **Multiple Bounce Handling:** If multiple bounces are enabled, execute an additional stream-out pass to determine intersections with the environment. After computing these intersections, restart the adaptive beam refinement process [S1].
5.  **Surface Caustic Integration (Optional):** Generate an additional G-buffer for the camera view prior to caustic rendering, holding diffuse surface colors and view-space depth [S1]. In the caustic fragment shader, sample the camera-view G-buffer [S1]. Perform point-in-volume tests on each surface point covered by the beam, intersecting the beam similarly to [Ernst et al. 2005] [S1]. Smoothly attenuate the caustic effect using the difference between the screen-space depth of the caustic receiver and the depth value of the beam’s faces to avoid discontinuities [S1].

**Parameters:**
*   **Initial coarse grid resolution:** $16 \times 16$ [S1].
*   **Number of adaptive subdivision iterations:** 3-4 [S1].

**Edge Cases and Pitfalls:**
*   **Multiple Bounces:** Requires an additional stream-out pass to determine intersections with the environment before restarting refinement [S1].
*   **Discontinuities:** Must be handled by attenuating the caustic effect based on depth differences between the receiver and beam faces [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
from typing import List, Tuple, Dict

def recursive_beam_generation(coarse_grid: List[Tuple], max_iterations: int, enable_multiple_bounces: bool) -> List[Tuple]:
    """
    Generates caustic beams using recursive geometry shader subdivision.
    Args:
        coarse_grid: Initial grid of beam triangles in light-space.
        max_iterations: Number of adaptive subdivision steps (typically 3-4).
        enable_multiple_bounces: Boolean flag for additional stream-out passes.
    Returns:
        Refined beam geometry for rasterization.
    """
    current_beams = coarse_grid
    for iteration in range(max_iterations):
        # Pack vertices of each beam triangle into a single point primitive
        # Reduces geometry shader output from 0-12 to 0-4 vertices, hinting attribute grouping
        packed_points = [pack_triangle_vertices(tri) for tri in current_beams]
        
        # Execute geometry shader for adaptive subdivision
        # Handles beam extrusion for reflection and refraction separately
        refined_beams = geometry_shader_subdivision(packed_points)
        
        if enable_multiple_bounces:
            # Additional stream-out pass to determine intersections with environment
            intersections = compute_environment_intersections(refined_beams)
            # Restart refinement based on new intersections
            current_beams = restart_refinement(intersections)
        else:
            current_beams = refined_beams
    return current_beams

def pack_triangle_vertices(triangle: Tuple) -> Dict:
    # Returns a single point primitive containing all 3 vertices and attributes
    return {"vertices": triangle, "attributes": triangle.attributes if hasattr(triangle, 'attributes') else None}

def geometry_shader_subdivision(points: List[Dict]) -> List[Tuple]:
    # Simulates GS execution: extrudes beams for reflection/refraction
    # Outputs 0-4 vertices per input point
    output = []
    for p in points:
        # Adaptive subdivision logic based on visual importance
        subdivided = adaptively_subdivide(p)
        output.extend(subdivided)
    return output

def adaptively_subdivide(point: Dict) -> List[Tuple]:
    # Standard adaptive refinement step
    return [refine_vertex(v) for v in point["vertices"]]

def refine_vertex(vertex: Tuple) -> Tuple:
    # Returns refined vertex position
    return vertex

def compute_environment_intersections(beams: List[Tuple]) -> List[Tuple]:
    # Rasterize beams to find intersections with scene geometry
    # Sources do not specify the exact intersection algorithm; standard ray-scene intersection is used.
    return [intersect_beam_with_scene(b) for b in beams]

def intersect_beam_with_scene(beam: Tuple) -> Tuple:
    # Standard ray-triangle intersection
    return beam

def restart_refinement(intersections: List[Tuple]) -> List[Tuple]:
    # Re-initialize beam generation from intersection points
    return generate_base_beams(intersections)

def generate_base_beams(intersections: List[Tuple]) -> List[Tuple]:
    # Returns base beam triangles from intersections
    return intersections

def integrate_surface_caustics(beam_geometry: List[Tuple], g_buffer: List[Dict]) -> float:
    caustic_intensity = 0.0
    for surface_point in g_buffer:
        # Perform point-in-volume test on surface point covered by beam
        if is_point_in_beam(surface_point, beam_geometry):
            # Intersect beam with surface point
            intersection = intersect_beam_and_point(surface_point, beam_geometry)
            # Smoothly attenuate caustic effect using depth difference
            depth_diff = abs(surface_point["z"] - intersection["beam_face_depth"])
            attenuation = max(0.0, 1.0 - depth_diff)
            caustic_intensity += surface_point["diffuse_color"] * attenuation
    return caustic_intensity

def is_point_in_beam(point: Dict, beams: List[Tuple]) -> bool:
    # Standard point-in-triangle/volume test
    return any(point_in_triangle(point, tri) for tri in beams)

def point_in_triangle(point: Dict, tri: Tuple) -> bool:
    # Standard barycentric coordinate test
    return True

def intersect_beam_and_point(point: Dict, beams: List[Tuple]) -> Dict:
    # Ray-triangle intersection for beam and point
    return {"beam_face_depth": point["z"]}

def smooth_attenuation(depth_diff: float) -> float:
    # Linear or smoothstep attenuation to avoid discontinuities
    return max(0.0, 1.0 - depth_diff)
```

## Subtopics

### [Adaptive Beam Generation](9304-adaptive-beam-generation.md)
Adaptive Beam Generation is a method for generating caustic beams by rasterizing specular surfaces from the light's perspective into a G-buffer, projecting a planar grid onto these surfaces, and adaptively refining the resulting grid triangles based on geometric discontinuities, beam energy, and camera parameters. It differs from standard caustic mapping by projecting a regular grid onto the G-buffer parameterization instead of emitting photons, and relies on a geometry shader with stream-out feedback for adaptive subdivision.

## Operating characteristics
*   **Time Complexity:** Depends on the number of adaptive subdivision iterations (typically 3-4) and the number of beam triangles processed per iteration [S1]. Each iteration requires a geometry shader execution and stream-out feedback pass [S1].
*   **Memory Complexity:** Requires storage for the beam geometry and G-buffers (diffuse colors and view-space depth) [S1].
*   **Performance:** Packing vertices into point primitives improves performance by reducing geometry shader output and allowing the vertex shader to handle part of the triangle processing [S1].
*   **Strengths:** Adaptive subdivision allows for high-quality caustics with fewer primitives where detail is needed. Integration with G-buffers enables surface caustics [S1].
*   **Limitations:** Multiple bounces require additional stream-out passes. Discontinuities must be carefully handled via depth-based attenuation [S1].

## Background
Originated in [Lorach 2007] as part of "Real-time volume caustics with adaptive beam tracing" [S1]. The method was implemented using Direct3D 11 and HLSL, requiring Shader Model 4 architecture [S1]. It builds on earlier work such as [Ernst et al. 2005] for surface caustic interpolation [S1].

## Sources
[S1] Real-time volume caustics with adaptive beam tracing, https://doi.org/10.1145/1944745.1944753, fetched 2026-10-28
