# Light Initialization

Also called: Per-Vertex Lighting Initialization, Vertex Shader Lighting Setup

## Overview
Light Initialization prepares the lighting state for a scene by defining light sources, their parameters, and the initial geometric context (normals, directions) required for subsequent shading calculations [S1][S2, unofficial]. It establishes a consistent baseline illumination before iterative refinement or real-time rendering begins [S1][S2, unofficial]. It is distinguished from sibling methods like [Direct Illumination with Shadow Rays](2011-direct-illumination-with-shadow-rays.md) by focusing on the setup phase—generating light entities and vertex attributes—rather than the per-pixel evaluation of light transport [S1][S2, unofficial].

## How it works
The method operates in two distinct contexts: differentiable offline scene setup and real-time vertex shader preparation [S1][S2, unofficial].

### Inputs and Outputs
*   **Inputs:** Scene geometry (mesh or voxel grid), camera parameters (frustum, position), initial light candidates (ceiling grid, emissive objects), and optionally a target luminance image for differentiable optimization [S1].
*   **Outputs:** A list of active light sources with defined positions, colors, intensities, and ranges; vertex buffers containing transformed normals and light/view directions [S1][S2, unofficial].

### Data Structures
*   **Light Uniforms:** Passed to the shader via a struct containing `ambient_colors` (`vec4`), `diffuse_colors` (`vec4`), `specular_colors` (`vec4`), and `coords` (`vec4` for light position/direction) [S2, unofficial].
*   **Vertex Attributes:** Stored in the vertex buffer with explicit locations: `terrain_coordinates` (`vec4`, location 0), `terrain_color` (`vec4`, location 1), `terrain_normal` (`vec3`, location 2), and `terrain_shininess` (`float`, location 3) [S2, unofficial].

### Steps
#### Phase 1: Scene Light Setup (Differentiable Context)
Based on [S1], this phase initializes lights for a room-scale scene:
1.  **Grid Generation:** Split the room ceiling into a grid of area lights and scale them down by a ratio of 0.8 [S1].
2.  **Frustum Culling:** Remove the lights that intersect the camera frustum, or are completely behind the camera [S1].
3.  **Ambient Simulation:** Add one large area light behind the camera and one per invisible wall, simulating an invisible window [S1].
4.  **Emissive Conversion:** Turn visible windows and lamps into emissive objects. For windows, add a simple frame. For lamps, make the largest visible rendered part into emissive [S1].
5.  **Radiance Initialization:** Try a number of uniform light radiance values as initialization and pick the one with the minimum down-sampled L1 loss on luminance images as the initial light radiance. A single rendering with unit radiance is needed for this step, leveraging the linearity of light transport in light intensity [S1].

#### Phase 2: Vertex Shader Lighting Setup (Real-time Context)
Based on [S2, unofficial], this phase prepares per-vertex data:
1.  **Normal Transformation:** Transform and normalize the vertex normal using the normal matrix: `normal = normalize(normal_matrix * terrain_normal)` [S2, unofficial].
2.  **Light Direction Computation:** Compute normalized light direction from uniform coordinates: `light_direction = normalize(vec3(light0.coords))` [S2, unofficial].
3.  **View Direction Computation:** Compute the view direction from the camera position and vertex position, then normalize it [G].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def normalize(v):
    mag = math.sqrt(sum(x*x for x in v))
    return [x/mag for x in v] if mag > 0 else [0.0, 0.0, 0.0]

def dot(a, b):
    return sum(x*y for x, y in zip(a, b))

def initialize_lighting_differentiable(scene_geometry, camera_frustum, camera_position, target_luminance, uniform_radiance_candidates):
    active_lights = []
    # 1. Grid Generation: Split the room ceiling into a grid of area lights and scale them down by a ratio of 0.8 [S1].
    ceiling_lights = []
    for pos in grid_positions(scene_geometry.ceiling):
        ceiling_lights.append({'position': pos, 'scale': 0.8})
    # 2. Frustum Culling: Remove the lights that intersect the camera frustum, or are completely behind the camera [S1].
    for light in ceiling_lights:
        if not intersects_frustum(light, camera_frustum) and dot(light['position'] - camera_position, camera_position) < 0:
            active_lights.append(light)
    # 3. Ambient Simulation: Add one large area light behind the camera and one per invisible wall, simulating an invisible window [S1].
    active_lights.append({'position': camera_position - [0, 0, 10], 'size': 50.0})
    for wall in scene_geometry.walls:
        if not wall.is_rendered:
            active_lights.append({'position': wall.center, 'direction': wall.normal, 'size': wall.area})
    # 4. Emissive Conversion: Turn visible windows and lamps into emissive objects. For windows, add a simple frame. For lamps, make the largest visible rendered part into emissive [S1].
    for obj in scene_geometry.objects:
        if obj.type == 'window' and obj.is_visible:
            obj.make_emissive(add_frame=True)
        elif obj.type == 'lamp' and obj.is_visible:
            largest_part = max(obj.parts, key=lambda p: p.area)
            largest_part.make_emissive()
    # 5. Radiance Initialization: Try a number of uniform light radiance values as initialization and pick the one with the minimum down-sampled L1 loss on luminance images as the initial light radiance. A single rendering with unit radiance is needed for this step, leveraging the linearity of light transport in light intensity [S1].
    best_radiance = None
    min_loss = float('inf')
    for radiance_candidate in uniform_radiance_candidates:
        rendered_image = render_scene(scene_geometry, active_lights, radiance_candidate) # [G] Standard differentiable renderer call
        loss = sum(abs(downsample(rendered_image.luminance()) - downsample(target_luminance))) / len(rendered_image.luminance())
        if loss < min_loss:
            min_loss = loss
            best_radiance = radiance_candidate
    return active_lights, best_radiance

def initialize_lighting_vertex_shader(terrain_normal, normal_matrix, light_coords, vertex_position, camera_position):
    # Normal Transformation: Transform and normalize the vertex normal using the normal matrix: normal = normalize(normal_matrix * terrain_normal) [S2, unofficial].
    world_normal = normalize(mat_vec_mul(normal_matrix, terrain_normal))
    # Light Direction Computation: Compute normalized light direction from uniform coordinates: light_direction = normalize(vec3(light0.coords)) [S2, unofficial].
    light_direction = normalize([light_coords[0], light_coords[1], light_coords[2]])
    # View Direction Computation: Compute the view direction from the camera position and vertex position, then normalize it [G].
    view_direction = normalize([camera_position[i] - vertex_position[i] for i in range(3)])
    return world_normal, light_direction, view_direction

def grid_positions(ceiling):
    return [(ceiling.min[0] + i * ceiling.step[0], ceiling.min[1] + j * ceiling.step[1]) for i in range(ceiling.cols) for j in range(ceiling.rows)]

def intersects_frustum(light, frustum):
    # [G] Standard frustum intersection test
    return False

def render_scene(geometry, lights, radiance):
    # [G] Standard differentiable rendering pass
    return {'luminance': [0.0] * 100}

def downsample(image):
    # [G] Standard image downsampling
    return image

def mat_vec_mul(matrix, vec):
    return [sum(matrix[i][j] * vec[j] for j in range(3)) for i in range(3)]
```

### Parameters
*   **Scale Ratio:** 0.8 (for ceiling grid lights) [S1].
*   **Unit Radiance:** 1.0 (assumed scaling factor for linear light transport) [S1].

### Edge Cases and Pitfalls
*   **Linearity Assumption:** The differentiable method assumes light transport is linear in light intensity, requiring only a single rendering with unit radiance to scale results correctly [S1].
*   **Frustum Intersection:** Lights intersecting the camera frustum or completely behind the camera must be explicitly removed to prevent incorrect visibility or rendering artifacts [S1].
*   **Normal Transformation:** Incorrect normal matrix transformation breaks lighting directionality and requires explicit normalization [S2, unofficial].

## Subtopics

### [Static Light Parameter Derivation](19316-static-light-parameter-derivation.md)
A variant specific to voxel-based games that calculates render parameters for static light emitters based on block definitions and a flicker factor. It differs from dynamic updates by deriving values once per frame or flicker cycle for consistent shadow casting. Not given in the sources.

## Operating characteristics
*   **Time Complexity:** Not given in the sources [G].
*   **Memory Complexity:** Not given in the sources [G].
*   **Strengths:** Establishes baseline illumination efficiently; differentiable setup enables automatic radiance optimization from a single image [S1]; vertex setup prepares geometric context for real-time shading [S2, unofficial].
*   **Limitations:** Differentiable setup requires a target image and assumes linear light transport [S1]; vertex setup depends on correct normal matrix transformation [S2, unofficial].

## Background
Light Initialization is a standard step in computer graphics pipelines for setting up light sources and vertex attributes [S2, unofficial]. The differentiable approach for optimizing light radiance from a single photo was introduced in room reconstruction contexts [S1].

## Sources
[S1] PSDR-Room: Single Photo to Scene using Differentiable Rendering, https://doi.org/10.1145/3610548.3618165, fetched 2026-11-08
[S2] vittoboa/procedural-terrain-generation, https://github.com/vittoboa/procedural-terrain-generation, fetched 2026-10-27 (unofficial)
