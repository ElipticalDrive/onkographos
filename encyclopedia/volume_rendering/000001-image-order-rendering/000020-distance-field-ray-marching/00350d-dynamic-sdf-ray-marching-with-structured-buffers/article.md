# Dynamic SDF Ray Marching with Structured Buffers

Also called: Procedural Geometry Ray Marching, SDF Ray Marching with Dynamic Object Buffers, SDF Ray Marching with GPU Buffers

## Overview
This method enables the rendering of dynamic, complex scenes using Signed Distance Fields (SDFs) by streaming object data from the CPU to the GPU in structured buffers, allowing for per-pixel evaluation of multiple objects without hardcoding the scene geometry in the shader [S1, unofficial][S2, unofficial]. It differs from static SDF implementations where the scene is hardcoded in GLSL by replacing CPU-side ray termination with a GPU-side buffer of object structs, returning a composite type (distance, color, ID) from the distance function [S2, unofficial]. Unlike [Naive SDF Raymarching with Brute-Force Sphere SDF](19072-naive-sdf-raymarching-with-brute-force-sphere-sdf.md), which skips spatial acceleration and performs a linear scan over all sphere definitions in the fragment shader, this method utilizes structured buffers to manage dynamic object subsets, though it still relies on per-step buffer searches [S1, unofficial].

## How it works
The method extends standard sphere tracing by introducing a dynamic object list [G]. Instead of evaluating a fixed set of primitive functions, the shader iterates through a GPU-accessible buffer of object definitions at each ray-marching step to find the closest surface [S1, unofficial][S2, unofficial].

### Inputs and Outputs
*   **Input**: A ray $r(t) = \mathbf{o} + t\mathbf{d}$ (origin $\mathbf{o}$, direction $\mathbf{d}$), a maximum march distance $t_{\text{max}}$, a convergence threshold $\epsilon$, and a structured buffer of active objects [S1, unofficial][S2, unofficial].
*   **Output**: A final pixel color, derived from the hit point's surface properties and lighting [S1, unofficial][S2, unofficial].

### Data Structures
The core data structure is a structured buffer (e.g., `StructuredBuffer` in HLSL or `buffer` in GLSL) containing object definitions [S1, unofficial][S2, unofficial]. Each element in the buffer is a struct containing:
*   `id`: Integer identifier for the object.
*   `position`: 3D vector ($\mathbf{p}_{\text{obj}}$) representing the object's world-space position.
*   `rotation`: 3×3 matrix defining the object's orientation.
*   `scale`: 3D vector ($\mathbf{s}$) defining non-uniform scaling.
*   `color`: 3D vector (RGB) representing the object's average color.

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
1.  **Scene Culling**: The CPU culls the scene into a manageable subset of objects visible in the current frame, noting that frustum and occlusion culling are partially automatic [S1, unofficial][S2, unofficial].
2.  **Buffer Upload**: The subset of objects is packed into the structured buffer and uploaded to the GPU if not already present [S1, unofficial][S2, unofficial].
3.  **Ray Marching Loop**: For each pixel, initialize $t = 0$ [G]. Loop while $t < t_{\text{max}}$ and step count $< \text{MAX\_STEPS}$ [G]:
    *   **Per-Step Search**: Iterate through all objects in the structured buffer [S1, unofficial][S2, unofficial]. For each object $i$:
        *   Transform the query point $\mathbf{p} = \mathbf{o} + t\mathbf{d}$ into the object's local space by either transforming the rays (inverting figure rotations on the CPU before upload) or transforming the distance functions (moving the function origin for position changes, adjusting side lengths for scale changes) [S1, unofficial][S2, unofficial].
        *   Evaluate the local SDF $d_i = f_i(\mathbf{p}_{\text{local}})$ [S1, unofficial][S2, unofficial].
        *   Store the result as a candidate: $\{ \text{distance}: d_i, \text{color}: \text{obj}_i.\text{color}, \text{id}: i \}$ [S1, unofficial][S2, unofficial].
    *   **Minimization**: Find the candidate with the minimum distance $d_{\text{min}}$ [S1, unofficial][S2, unofficial]. Let its ID be $id_{\text{hit}}$ and color be $c_{\text{hit}}$ [S1, unofficial][S2, unofficial].
    *   **Termination Check**: If $d_{\text{min}} < \epsilon$, the ray has hit the surface associated with $id_{\text{hit}}$ [G]. Terminate the loop [G].
    *   **Step**: Advance the ray: $t \leftarrow t + d_{\text{min}}$ [G].
4.  **Shading**: If a hit occurred, use the hit point, the normal, and the color $c_{\text{hit}}$ to compute lighting [S1, unofficial][S2, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class Vec3:
    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z
    def __sub__(self, other):
        return Vec3(self.x - other.x, self.y - other.y, self.z - other.z)
    def __mul__(self, scalar):
        return Vec3(self.x * scalar, self.y * scalar, self.z * scalar)
    def length(self):
        return math.sqrt(self.x**2 + self.y**2 + self.z**2)

class ObjectDef:
    def __init__(self, id, position, rotation, scale, color):
        self.id = id
        self.position = position
        self.rotation = rotation # 3x3 matrix: list of 3 lists, each row is a vector
        self.scale = scale
        self.color = color

def sdf_sphere(p, center, radius):
    return (p - center).length() - radius

def transform_to_local(p, obj):
    # Apply inverse rotation (transpose) and translation, then inverse scale
    dx, dy, dz = p.x - obj.position.x, p.y - obj.position.y, p.z - obj.position.z
    p_local_x = obj.rotation[0][0]*dx + obj.rotation[0][1]*dy + obj.rotation[0][2]*dz
    p_local_y = obj.rotation[1][0]*dx + obj.rotation[1][1]*dy + obj.rotation[1][2]*dz
    p_local_z = obj.rotation[2][0]*dx + obj.rotation[2][1]*dy + obj.rotation[2][2]*dz
    # Guard against zero/negative scale [G]
    sx, sy, sz = max(obj.scale.x, 1e-6), max(obj.scale.y, 1e-6), max(obj.scale.z, 1e-6)
    return Vec3(p_local_x / sx, p_local_y / sy, p_local_z / sz)

def ray_march(ray_origin, ray_direction, objects, t_max, epsilon, max_steps=64):
    """
    Performs dynamic SDF ray marching using a structured buffer of objects.
    objects: list of ObjectDef instances
    """
    t = 0.0
    hit_color = None
    hit_id = -1

    for _ in range(max_steps):
        if t > t_max:
            break

        min_dist = t_max
        current_hit_color = None
        current_hit_id = -1

        for obj in objects:
            p = Vec3(ray_origin.x + t * ray_direction.x,
                     ray_origin.y + t * ray_direction.y,
                     ray_origin.z + t * ray_direction.z)
            p_local = transform_to_local(p, obj)
            d = sdf_sphere(p_local, Vec3(0, 0, 0), 1.0)

            if d < min_dist:
                min_dist = d
                current_hit_color = obj.color
                current_hit_id = obj.id

        if min_dist < epsilon:
            hit_color = current_hit_color
            hit_id = current_hit_id
            break

        t += min_dist

    return hit_color
```

### Parameters
*   **Transform Strategy**: Either transform rays (requires inverting rotations on CPU) or transform distance functions (adjust origin for position, side lengths for scale) [S1, unofficial].
*   **Color Generation**: Colors are either defined from the average color of the appropriate element in the figure buffer or through a procedural color weighted towards the stored average (e.g., using iteration count to index a palette) [S1, unofficial].

### Edge Cases and Pitfalls
*   **Performance**: The method requires a per-step search through the input buffer for every ray iteration, which can be computationally expensive compared to static scenes [S1, unofficial].

## Subtopics

### [Naive SDF Raymarching with Brute-Force Sphere SDF](19072-naive-sdf-raymarching-with-brute-force-sphere-sdf.md)
Renders a scene of spheres by evaluating the Signed Distance Field (SDF) for every sphere in a flat GPU buffer per fragment and returning the minimum distance to find the closest surface. It differs from its parent [Dynamic SDF Ray Marching with Structured Buffers](7434-dynamic-sdf-ray-marching-with-structured-buffers.md) by skipping spatial acceleration structures and structured buffer optimizations, instead performing a linear scan over all sphere definitions in the fragment shader.

## Operating characteristics
*   **Time Complexity**: Not given in the sources.
*   **Memory Complexity**: Not given in the sources.
*   **Strengths**: Allows for dynamic worlds with many moving characters and objects without recompiling shaders [S1, unofficial]. Used in procedural geometry engines and real-time SDF rendering (e.g., Claybook) [S2, unofficial].
*   **Limitations**: High computational cost due to per-step buffer iteration.
*   **When to Use**: Real-time SDF rendering with a moderate number of dynamic objects, procedural geometry engines (e.g., Claybook) [S2, unofficial].
*   **When Not to Use**: Not given in the sources.

## Background
This technique is used in procedural geometry engines and real-time SDF rendering, such as Claybook [S2, unofficial]. It addresses the limitation of early SDF implementations where the scene was hardcoded in GLSL, making it difficult to stream dynamic objects from the CPU [S1, unofficial]. The approach leverages GPU structured buffers to pass complex types (distance, color, ID) from the distance function, enabling dynamic coloring and object identification [S1, unofficial][S2, unofficial].

## Sources
[S1] How is Signed Distance Field Ray Marching implemented for a dynamic world?, https://gamedev.stackexchange.com/questions/111913/how-is-signed-distance-field-ray-marching-implemented-for-a-dynamic-world, fetched 2026-10-26 (unofficial)
[S2] How is Signed Distance Field Ray Marching implemented for a dynamic world?, https://gamedev.stackexchange.com/questions/111913, fetched 2026-10-30 (unofficial)
