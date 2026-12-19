# Streamtube Rendering

Also called: CUDA Streamtube Visualization, Stream tubes

## Overview
Streamtube Rendering visualizes 3D vector fields by integrating trajectories from seed points and generating tube geometry around the path, colored by vector magnitude [S1, unofficial]. It constructs explicit geometric primitives to provide a continuous surface representation of flow, distinguishing it from implicit or blobby surface extraction methods [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D vector field stored as a 3D texture to enable hardware-accelerated trilinear interpolation [S1, unofficial]; an array of seed points `seeds`; parameters `maxSteps` (integration length), `geometrySampling` (frequency of tube generation), and `radius` (tube cross-section radius) [S1, unofficial].
*   **Output:** A linear vertex buffer containing positions and colors, and a linear index buffer defining the triangular mesh [S1, unofficial].

**Data Structures:**
*   **Vector Field:** 3D texture, accessed via hardware trilinear interpolation [S1, unofficial].
*   **Vertex Buffer:** Linear array of floats. Each pentagonal cross-section consists of 5 vertices. Each vertex stores 3 position components and 1 color component representing vector magnitude [S1, unofficial].
*   **Index Buffer:** Linear array of integers. Each tube segment connecting two pentagonal cross-sections generates indices for 10 triangles (30 indices) connecting the previous 5 vertices to the current 5 vertices [S1, unofficial].

**Parameters:**
*   `radius`: The radius of the streamtube cross-section [S1, unofficial].
*   `maxSteps`: Maximum number of integration steps per streamline [S1, unofficial].
*   `geometrySampling`: Number of integration steps between each generated cross-section [S1, unofficial].

**Algorithm:**
The method is implemented in CUDA, assigning one thread per seed point [S1, unofficial].

1.  **Initialization:**
    *   Calculate thread ID `id`. If `id >= seedsCount`, terminate [S1, unofficial].
    *   Calculate the starting position in the output vertex buffer: `outputPos = id * (maxSteps // geometrySampling + 1) * 5` [S1, unofficial].
    *   Initialize `position` from `seeds[id]` [S1, unofficial].
    *   Lookup the vector `v` and its magnitude `c` at `position` using trilinear interpolation [S1, unofficial].
    *   Call `createTubeBaseVertices(position, v, radius)` to generate 5 vertices for the first pentagonal cross-section at `outputPos` [S1, unofficial].
    *   Increment `outputPos` by 5 [S1, unofficial].
    *   Initialize `geometryStep = geometrySampling` [G].

2.  **Integration Loop:**
    *   Iterate `step` from 1 to `maxSteps` [S1, unofficial].
    *   Check boundary conditions; if out of bounds, terminate the streamline [S1, unofficial].
    *   Integrate `position` using the Runge-Kutta 4th order (RK4) method or Euler integration [S1, unofficial].
    *   Update `position` [S1, unofficial].
    *   Decrement `geometryStep` [G].
    *   If `geometryStep == 0`:
        *   Reset `geometryStep = geometrySampling` [G].
        *   Lookup the new vector `v` and magnitude `c` at `position` [S1, unofficial].
        *   Call `createTubeBaseVertices(position, v, radius)` to generate 5 vertices for the current cross-section at `outputPos` [S1, unofficial].
        *   Increment `outputPos` by 5 [G].
        *   Call `createTubeIndices(previousVertices, currentVertices)` to generate 10 triangle indices connecting the previous 5 vertices to the current 5 vertices [S1, unofficial].
        *   Store the current vertices as `previousVertices` for the next iteration [G].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def streamtube_render(seeds, vector_field, max_steps, geometry_sampling, radius):
    vertices = []
    indices = []
    
    for id in range(len(seeds)):
        # Pre-calculate output position offset based on evidence formula
        output_pos = id * (max_steps // geometry_sampling + 1) * 5
        position = seeds[id]
        v, c = lookup_vector_and_color(vector_field, position)
        
        # Generate first cross-section
        base_verts = create_tube_base_vertices(position, v, radius)
        for vert in base_verts:
            vertices.append(vert)
        output_pos += 5
        
        prev_verts = base_verts
        geometry_step = geometry_sampling
        
        for step in range(1, max_steps + 1):
            # Boundary check
            if not is_inside_domain(position):
                break
                
            # Integration (RK4 or Euler)
            position = integrate(position, vector_field)
            
            geometry_step -= 1
            if geometry_step == 0:
                geometry_step = geometry_sampling
                v, c = lookup_vector_and_color(vector_field, position)
                
                curr_verts = create_tube_base_vertices(position, v, radius)
                
                # Generate indices for the segment (10 triangles = 30 indices)
                indices.extend(create_tube_indices(prev_verts, curr_verts))
                
                for vert in curr_verts:
                    vertices.append(vert)
                output_pos += 5
                prev_verts = curr_verts
                
    return vertices, indices

def lookup_vector_and_color(field, pos):
    # Standard trilinear texture lookup for vector field
    v = field.sample_trilinear(pos)
    c = magnitude(v)
    return v, c

def is_inside_domain(pos):
    # Check if position is within the vector field bounds
    return 0.0 <= pos.x <= 1.0 and 0.0 <= pos.y <= 1.0 and 0.0 <= pos.z <= 1.0

def integrate(pos, field):
    # Simple Euler integration step; RK4 is used in the source implementation
    v = field.sample_trilinear(pos)
    return pos + v

def create_tube_base_vertices(position, vector, radius):
    # Generate 5 vertices for a pentagonal cross-section
    perp = find_perpendicular(vector)
    verts = []
    for i in range(5):
        angle = 2.0 * 3.141592653589793 * i / 5.0
        rotated_perp = rotate_vector(perp, vector, angle)
        vertex = position + rotated_perp * radius
        verts.append(vertex)
    return verts

def find_perpendicular(vector):
    # Returns (-v.y, v.x, 0.0)
    # Pitfall: Assumes vector is not parallel to Z-axis in a degenerate way
    return (-vector.y, vector.x, 0.0)

def create_tube_indices(prev_verts, curr_verts):
    # Generate indices for 10 triangles connecting 5 prev verts to 5 curr verts
    idx = []
    for i in range(5):
        next_i = (i + 1) % 5
        # Triangle 1
        idx.append(prev_verts[i])
        idx.append(curr_verts[i])
        idx.append(curr_verts[next_i])
        # Triangle 2
        idx.append(prev_verts[i])
        idx.append(curr_verts[next_i])
        idx.append(prev_verts[next_i])
    return idx

def magnitude(v):
    return (v.x**2 + v.y**2 + v.z**2)**0.5

def rotate_vector(v, axis, angle):
    # Rodrigues' rotation formula for vector v around axis
    cos_a = cos(angle)
    sin_a = sin(angle)
    return v * cos_a + cross(axis, v) * sin_a + axis * dot(axis, v) * (1.0 - cos_a)

def cross(a, b):
    return (a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x)

def dot(a, b):
    return a.x*b.x + a.y*b.y + a.z*b.z
```

**Edge Cases and Pitfalls:**
*   **Perpendicular Vector Degeneracy:** The `findPerpendicular` function returns `(-v.y, v.x, 0.0)` [S1, unofficial]. This assumes the vector is not parallel to the Z-axis in a way that makes this perpendicular vector degenerate or collinear with other basis vectors [S1, unofficial]. A more robust check was considered but not used in the source implementation [S1, unofficial].
*   **Boundary Conditions:** Integration must check for domain boundaries to prevent invalid memory access or infinite loops [S1, unofficial].

## Subtopics

### Vortex Tube Visualization
Indicates vortices, which are main objects of interest in drag or turbulence studies, using vortex tubes [S2, unofficial].

### Streamline Tube Visualization
Maps scalar data from the volume onto streamlines and then creates tubes, or creates tubes first and then maps scalar data onto the cylinder surfaces [S3].
*   **Order 1 (Map then Tube):** Scalar data is mapped onto the streamlines, which are then thickened into tubes [S3]. Result: Distinct circumferential bands of color on the Tube surfaces, illustrating data values precisely as they occur along the Streamlines [S3].
*   **Order 2 (Tube then Map):** Streamlines are created and thickened into uncolored tubes, then scalar data from the volume is mapped onto the cylinder surfaces [S3]. Result: Patches of color on the cylinders, sampling the data volume at a specified radius away from the Streamline [S3].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of seed points and the number of integration steps [G].
*   **Memory Complexity:** Linear with respect to the number of generated vertices and indices [G].
*   **Performance:** Real-time visualization is achievable on GPU hardware (CUDA) due to parallel thread execution per seed point and hardware-accelerated texture lookups [S1, unofficial].
*   **Strengths:** Provides a solid, continuous surface representation of flow; real-time performance on GPU; simple geometry generation [S1, unofficial].
*   **Limitations:** Pentagonal cross-sections may appear less smooth than circular tubes; potential degeneracy in perpendicular vector calculation [S1, unofficial].
*   **When to use:** When a solid surface representation of vector field flow is needed, and real-time performance is required [S1, unofficial].
*   **When not to use:** When high geometric smoothness is critical (circular tubes might be preferred); when the vector field has regions parallel to the Z-axis that cause perpendicular vector degeneracy [S1, unofficial].

## Background
The technique was demonstrated in a CUDA project by Marek Fiser, which includes real-time visualization of 3D vector fields using glyphs, stream lines, stream tubes, and stream surfaces [S1, unofficial]. The project utilizes RK4 integration and 3D texture lookups for vector field access [S1, unofficial]. Vortex tubes are discussed in the context of indicating vortices in drag or turbulence studies [S2, unofficial]. The ordering of scalar mapping and tube generation is discussed in visualization guides, highlighting the difference between illustrating data along the streamline versus sampling the volume around it [S3].

## Sources
[S1] NightElfik/Vector-field-visualization-using-cuda NightElfik/Vector-field-visualization-using-cuda on GitHub, https://github.com/NightElfik/Vector-field-visualization-using-cuda, fetched 2026-10-29 (unofficial)
[S2] Progress in Scientific Visualization, https://digital.library.unt.edu/ark:/67531/metadc874140/?q=vector field volume rendering, fetched 2026-10-28 (unofficial)
[S3] User's Guide - Visualization Techniques, https://theochem.mercer.edu/dxdocs/pages/usrgu063.htm, fetched 2026-10-28
