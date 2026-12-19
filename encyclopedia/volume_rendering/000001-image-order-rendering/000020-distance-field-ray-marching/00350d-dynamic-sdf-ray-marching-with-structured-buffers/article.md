# Dynamic SDF Ray Marching with Structured Buffers

Also called: Procedural Geometry Ray Marching, SDF Ray Marching with Dynamic Object Buffers, SDF Ray Marching with GPU Buffers

## Overview
This method enables the rendering of dynamic, complex scenes using Signed Distance Fields (SDFs) by streaming object data from the CPU to the GPU in structured buffers, allowing for per-pixel evaluation of multiple objects without hardcoding the scene geometry in the shader [S1, unofficial][S2, unofficial]. It differs from static SDF implementations where the scene is hardcoded in GLSL by replacing CPU-side ray termination with a GPU-side buffer of object structs, returning a composite type (distance, color, ID) from the distance function [S2, unofficial]. Unlike [Naive SDF Raymarching with Brute-Force Sphere SDF](19072-naive-sdf-raymarching-with-brute-force-sphere-sdf.md), which skips spatial acceleration and performs a linear scan over all sphere definitions in the fragment shader, this method utilizes structured buffers to manage dynamic object subsets, though it still relies on per-step buffer searches [S1, unofficial].

## How it works
The method extends standard sphere tracing by introducing a dynamic object list. Instead of evaluating a fixed set of primitive functions, the shader iterates through a GPU-accessible buffer of object definitions at each ray-marching step to find the closest surface.

### Inputs and Outputs
*   **Input**: A ray $r(t) = \mathbf{o} + t\mathbf{d}$ (origin $\mathbf{o}$, direction $\mathbf{d}$), a maximum march distance $t_{max}$, a convergence threshold $\epsilon$, and a structured buffer of active objects.
*   **Output**: A final pixel color, derived from the hit point's surface properties and lighting.

### Data Structures
The core data structure is a structured buffer (e.g., `StructuredBuffer` in HLSL or `buffer` in GLSL) containing object definitions. Each element in the buffer is a struct containing:
*   `id`: Integer identifier for the object.
*   `position`: 3D vector ($\mathbf{p}_{obj}$) representing the object's world-space position.
*   `rotation`: Quaternion or rotation matrix defining the object's orientation.
*   `scale`: 3D vector ($\mathbf{s}$) defining non-uniform scaling.
*   `color`: 3D vector (RGB) representing the object's average or base color.
*   `type`: Integer or enum indicating the primitive type (e.g., sphere, box) if multiple primitive types are supported in the same buffer [S1, unofficial][S2, unofficial].

The distance function returns a composite struct:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```cpp
struct SDFResult {
    float distance;
    float3 color;
    int id;
};
```
This struct allows the shader to return not just the distance, but also the color and the ID of the object that produced that distance, linking the hit back to the input buffer element [S1, unofficial][S2, unofficial].

### Algorithm Steps
1.  **Scene Culling**: The CPU culls the scene into a manageable subset of objects visible in the current frame. This includes frustum culling and occlusion culling, though the ray-marching algorithm itself performs automatic partial occlusion culling [S1, unofficial][S2, unofficial].
2.  **Buffer Upload**: The subset of objects is packed into the structured buffer and uploaded to the GPU if not already present [S1, unofficial][S2, unofficial].
3.  **Ray Marching Loop**: For each pixel, initialize $t = 0$. Loop while $t < t_{max}$:
    *   **Per-Step Search**: Iterate through all objects in the structured buffer. For each object $i$:
        *   Transform the query point $\mathbf{p} = \mathbf{o} + t\mathbf{d}$ into the object's local space. This can be done by either:
            *   Transforming the rays (inverting figure rotations on the CPU before upload) [S1, unofficial][S2, unofficial].
            *   Transforming the distance functions (moving the function origin for position, adjusting side lengths for scale, applying rotation to the query point) [S1, unofficial][S2, unofficial].
        *   Evaluate the local SDF $d_i = f_i(\mathbf{p}_{local})$.
        *   Store the result as a candidate: $\{ \text{distance}: d_i, \text{color}: \text{obj}_i.\text{color}, \text{id}: i \}$.
    *   **Minimization**: Find the candidate with the minimum distance $d_{min}$. Let its ID be $id_{hit}$ and color be $c_{hit}$.
    *   **Termination Check**: If $d_{min} < \epsilon$, the ray has hit the surface associated with $id_{hit}$. Terminate the loop.
    *   **Step**: Advance the ray: $t \leftarrow t + d_{min}$.
4.  **Shading**: If a hit occurred, use the hit point, the normal (estimated via finite differences or analytic derivatives), and the color $c_{hit}$ to compute lighting. If no hit occurred, return the background color [S2, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Struct definitions
struct ObjectDef:
    id: int
    position: vec3
    rotation: mat3 # Or quaternion
    scale: vec3
    color: vec3
    type: int

struct SDFResult:
    distance: float
    color: vec3
    id: int

# Core SDF for a sphere (example primitive)
def sdf_sphere(p: vec3, center: vec3, radius: float) -> float:
    return length(p - center) - radius

# Transform point to object local space
def transform_to_local(p: vec3, obj: ObjectDef) -> vec3:
    # Apply inverse rotation and translation, then inverse scale
    # Assuming obj.rotation is the world-to-local rotation matrix
    p_local = obj.rotation * (p - obj.position)
    p_local = p_local / obj.scale
    return p_local

# Main ray marching function
def ray_march(ray_origin: vec3, ray_direction: vec3, objects: list[ObjectDef], t_max: float, epsilon: float) -> vec3:
    t = 0.0
    hit_color = vec3(0.0)
    hit_id = -1
    
    for step in range(MAX_STEPS):
        if t > t_max:
            break
            
        min_dist = t_max
        current_hit_color = vec3(0.0)
        current_hit_id = -1
        
        # Per-step search through the buffer
        for i, obj in enumerate(objects):
            # Transform ray point to object local space
            p_local = transform_to_local(ray_origin + t * ray_direction, obj)
            
            # Evaluate SDF (assuming sphere for simplicity, or switch based on obj.type)
            # Note: In a real implementation, obj.type would determine the SDF function
            d = sdf_sphere(p_local, vec3(0.0), 1.0) # Assuming unit sphere scaled by obj.scale
            
            if d < min_dist:
                min_dist = d
                current_hit_color = obj.color
                current_hit_id = obj.id
        
        # Check for hit
        if min_dist < epsilon:
            hit_color = current_hit_color
            hit_id = current_hit_id
            break
        
        # Advance ray
        t += min_dist
        
    return hit_color
```

### Parameters
*   **Transform Strategy**: Either transform rays (requires inverting rotations on CPU) or transform distance functions (adjust origin for position, side lengths for scale) [S1, unofficial].
*   **Color Generation**: Colors are either defined from the average color of the appropriate element in the figure buffer or through a procedural color weighted towards the stored average (e.g., using iteration count to index a palette) [S1, unofficial].

### Edge Cases and Pitfalls
*   **Performance**: The method requires a per-step search through the input buffer for every ray iteration, which can be computationally expensive compared to static scenes [S1, unofficial].
*   **Precision**: Transforming points to local space for every object at every step introduces floating-point precision overhead.
*   **Buffer Size**: The number of objects in the buffer is limited by GPU memory and the per-step computational cost.

## Subtopics

### [Naive SDF Raymarching with Brute-Force Sphere SDF](19072-naive-sdf-raymarching-with-brute-force-sphere-sdf.md)
Renders a scene of spheres by evaluating the SDF for every sphere in a flat GPU buffer per fragment and returning the minimum distance. It differs by skipping spatial acceleration structures and structured buffer optimizations, instead performing a linear scan over all sphere definitions in the fragment shader.

## Operating characteristics
*   **Time Complexity**: $O(N \cdot S)$ per pixel, where $N$ is the number of objects in the buffer and $S$ is the number of ray-marching steps. This is significantly slower than static SDF rendering where $N$ is fixed and small, or acceleration structures are used.
*   **Memory Complexity**: $O(N)$ for the structured buffer, where $N$ is the number of active objects.
*   **Strengths**: Allows for dynamic worlds with many moving characters and objects without recompiling shaders [S1, unofficial]. Supports procedural generation and dynamic object streaming [S2, unofficial].
*   **Limitations**: High computational cost due to per-step buffer iteration. Not suitable for scenes with very large numbers of objects without additional acceleration structures (e.g., BVH, which is not covered in this specific method).
*   **When to Use**: Real-time SDF rendering with a moderate number of dynamic objects, procedural geometry engines (e.g., Claybook) [S2, unofficial].
*   **When Not to Use**: Static scenes with many objects, or scenes requiring high performance with thousands of objects.

## Background
This technique is used in procedural geometry engines and real-time SDF rendering, such as Claybook [S2, unofficial]. It addresses the limitation of early SDF implementations where the scene was hardcoded in GLSL, making it difficult to stream dynamic objects from the CPU [S1, unofficial]. The approach leverages GPU structured buffers to pass complex types (distance, color, ID) from the distance function, enabling dynamic coloring and object identification [S1, unofficial][S2, unofficial].

## Sources
[S1] How is Signed Distance Field Ray Marching implemented for a dynamic world?, https://gamedev.stackexchange.com/questions/111913/how-is-signed-distance-field-ray-marching-implemented-for-a-dynamic-world, fetched 2026-10-26 (unofficial)
[S2] How is Signed Distance Field Ray Marching implemented for a dynamic world?, https://gamedev.stackexchange.com/questions/111913, fetched 2026-10-30 (unofficial)
