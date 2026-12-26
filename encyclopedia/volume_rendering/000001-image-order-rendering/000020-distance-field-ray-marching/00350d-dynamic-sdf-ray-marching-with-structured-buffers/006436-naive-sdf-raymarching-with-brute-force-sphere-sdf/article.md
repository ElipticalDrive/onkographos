# Naive SDF Raymarching with Brute-Force Sphere SDF

Also called: Flat Array SDF Evaluation, Unoptimized Sphere SDF Raymarching

## Overview
This method renders a scene of spheres by evaluating the Signed Distance Field (SDF) for every sphere in a flat GPU buffer per fragment and returning the minimum distance to find the closest surface [S1, unofficial]. It differs from its parent [Dynamic SDF Ray Marching with Structured Buffers](7434-dynamic-sdf-ray-marching-with-structured-buffers.md) by skipping spatial acceleration structures and structured buffer optimizations, instead performing a linear scan over all sphere definitions in the fragment shader [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A flat buffer containing `num_sdf_spheres` sphere definitions [S1, unofficial].
*   **Input:** Ray origin (camera position) and ray direction (computed in vertex shader) [S1, unofficial].
*   **Output:** Fragment color (sphere color modulated by diffuse lighting) [S1, unofficial].

**Data Structures:**
The sphere data is stored in a flat array `SdfBuffer` [S1, unofficial].
1.  `num_sdf_spheres`: `u32`, the count of spheres [S1, unofficial].
2.  `sdfs`: `Vec<SdfSphere>`, an array of sphere structs [S1, unofficial].
    *   `SdfSphere` layout:
        *   `color`: `Vec4` (RGBA) [S1, unofficial].
        *   `center`: `Vec3` (XYZ) [S1, unofficial].
        *   `radius`: `f32` [S1, unofficial].

**Algorithm Steps:**
1.  **Ray Setup:** In the vertex shader, compute the initial ray direction: `Initial_Ray_Direction = normalize(world_position.xyz - Position.xyz)`, where `world_position = Model * vec4(Vertex_Position, 1.0)` and `Position` is the camera position [S1, unofficial].
2.  **SDF Evaluation Loop:** In the fragment shader, iterate through all spheres to find the minimum distance [S1, unofficial]. Initialize `min_dist` to $10000.0$ [S1, unofficial]. Loop over all spheres $i$ from $0$ to $\text{num\_sdf\_spheres} - 1$ [S1, unofficial]. Compute `cur_dist = length(point - sphere.center) - sphere.radius` [S1, unofficial]. If `cur_dist < min_dist`, update `min_dist = cur_dist` and store `closest = i` [S1, unofficial]. Return `min_dist` [S1, unofficial].
3.  **Normal Calculation:** Compute the surface normal at the ray origin using central finite differences with step $h = 0.0001$ and kernel $k = \text{vec2}(1, -1)$ [S1, unofficial]. The gradient is approximated as:
    $$ \mathbf{n} = \text{normalize}\left( k_{xyy} \cdot \text{sdSphere}(\mathbf{p} + k_{xyy} \cdot h \cdot \mathbf{e}_x, \mathbf{c}_{\text{closest}}, r_{\text{closest}}) + k_{yyx} \cdot \text{sdSphere}(\mathbf{p} + k_{yyx} \cdot h \cdot \mathbf{e}_y, \mathbf{c}_{\text{closest}}, r_{\text{closest}}) + k_{yxy} \cdot \text{sdSphere}(\mathbf{p} + k_{yxy} \cdot h \cdot \mathbf{e}_z, \mathbf{c}_{\text{closest}}, r_{\text{closest}}) + k_{xxx} \cdot \text{sdSphere}(\mathbf{p} + k_{xxx} \cdot h \cdot \mathbf{e}_x, \mathbf{c}_{\text{closest}}, r_{\text{closest}}) \right) $$
    where $k_{xxx}=1.0$, $k_{xyy}=k_{yyx}=k_{yxy}=-1.0$, $\mathbf{p}$ is the ray origin, and $\mathbf{e}_x, \mathbf{e}_y, \mathbf{e}_z$ are axis unit vectors [S1, unofficial].
4.  **Lighting:** Calculate diffuse intensity as $\max(0, \text{dot}(\text{normalize}(-\text{ray\_origin}), \mathbf{n}))$ [S1, unofficial].
5.  **Output:** Return the closest sphere's color multiplied by the intensity [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Constants from source
H = 0.0001
K_POS = 1.0
K_NEG = -1.0
INF_DIST = 10000.0

def sd_sphere(p, center, radius):
    return length(p - center) - radius

def get_normal(p, center, radius):
    # Central finite differences using kernel k = vec2(1, -1)
    # Perturb along X, Y, Z axes with signs from k
    grad = (K_NEG * sd_sphere(p + vec3(K_NEG * H, 0.0, 0.0), center, radius) +
            K_NEG * sd_sphere(p + vec3(0.0, K_NEG * H, 0.0), center, radius) +
            K_NEG * sd_sphere(p + vec3(0.0, 0.0, K_NEG * H), center, radius) +
            K_POS * sd_sphere(p + vec3(K_POS * H, 0.0, 0.0), center, radius))
    return normalize(grad)

def render_fragment(ray_origin, spheres, num_spheres):
    min_dist = INF_DIST
    closest_idx = -1
    
    # Brute-force loop over all spheres
    for i in range(num_spheres):
        sphere = spheres[i]
        cur_dist = sd_sphere(ray_origin, sphere.center, sphere.radius)
        
        if cur_dist < min_dist:
            min_dist = cur_dist
            closest_idx = i
            
    if closest_idx == -1:
        return vec4(0.0, 0.0, 0.0, 1.0)
        
    closest_sphere = spheres[closest_idx]
    
    # Normal calculation at the ray origin
    normal = get_normal(ray_origin, closest_sphere.center, closest_sphere.radius)
    
    # Diffuse lighting
    light_dir = normalize(-ray_origin)
    intensity = max(0.0, dot(light_dir, normal))
    
    return closest_sphere.color * intensity
```

**Edge Cases and Pitfalls:**
*   **Floating Point Instability:** Direct comparison of floats can be unstable. The source mitigates this in Rust with a custom `CmpFloat` wrapper that implements `Ord` via `partial_cmp` with `unwrap_or(Ordering::Equal)`, accepting approximate equality [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Performance:** Not given in the sources [S1, unofficial].
*   **Strengths:** Not given in the sources [S1, unofficial].
*   **Limitations:** Not given in the sources [S1, unofficial].
*   **When to Use:** Not given in the sources [S1, unofficial].
*   **When Not to Use:** Not given in the sources [S1, unofficial].

## Background
This technique is part of an attempt to create a game-ready SDF and raymarching-based graphics engine built on a traditional rasterization pipeline [S1, unofficial]. It leverages the work of Inigo Quilez on performant SDFs [S1, unofficial]. The specific implementation originates from the unofficial GitHub repository `holger-kibur/sdf` [S1, unofficial].

## Sources
[S1] holger-kibur/sdf, https://github.com/holger-kibur/sdf, fetched 2026-10-27 (unofficial)
