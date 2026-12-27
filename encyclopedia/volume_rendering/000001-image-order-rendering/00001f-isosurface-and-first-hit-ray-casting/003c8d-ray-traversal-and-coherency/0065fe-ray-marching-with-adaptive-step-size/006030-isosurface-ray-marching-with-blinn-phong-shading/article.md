# Isosurface Ray Marching with Blinn-Phong Shading

Also called: Ray Marching with Slab Intersection and Blinn-Phong Shading, isosurface rendering via ray marching

## Overview
Isosurface Ray Marching with Blinn-Phong Shading is a volume rendering technique that casts rays from the camera through each pixel, intersects them with an axis-aligned bounding box of the volume, and marches along the ray to find the first voxel exceeding a threshold, then computes shading using a Blinn-Phong model [S1, unofficial]. It uses a fixed step length parameter and slab-based ray-box intersection for traversal bounds [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Volume texture (scalar field), camera parameters (origin, viewport size, aspect ratio, focal length, view matrix), light position, material color, background color, gamma, threshold value, and fixed step length [S1, unofficial].
*   **Output:** Final pixel color [S1, unofficial].

**Data Structures:**
*   **Volume Texture:** 3D texture sampled at `position` [S1, unofficial].
*   **Volume Bounds:** `box_bottom` and `box_top` vectors used in slab intersection calculations [S1, unofficial].
*   **Ray Parameters:** `ray_origin`, `ray_direction`, `t_0` (entry distance), `t_1` (exit distance) [S1, unofficial].

**Numbered Steps:**

1.  **Ray Generation:** Compute the ray direction from fragment coordinates [S1, unofficial].
    $$ \mathbf{d}_{ndc} = \left( 2.0 \frac{x}{w} - 1.0, \, 2.0 \frac{y}{h} - 1.0, \, -f \right) $$
    $$ \mathbf{d}_{ndc}.x \leftarrow \mathbf{d}_{ndc}.x \cdot \text{aspect\_ratio} $$
    $$ \mathbf{d} = \text{normalize}\left( \mathbf{M}_{view} \cdot (\mathbf{d}_{ndc}, 1) \right) $$
    Where $x, y$ are fragment coordinates, $w, h$ are viewport dimensions, $f$ is focal length, and $\mathbf{M}_{view}$ is the view matrix [S1, unofficial].

2.  **Slab Intersection:** Compute entry ($t_0$) and exit ($t_1$) distances of the ray with the volume bounds [S1, unofficial].
    $$ \mathbf{d}_{inv} = \frac{1}{\mathbf{d}} $$
    $$ \mathbf{t}_{top} = \mathbf{d}_{inv} \cdot (\text{box\_top} - \mathbf{o}) $$
    $$ \mathbf{t}_{bottom} = \mathbf{d}_{inv} \cdot (\text{box\_bottom} - \mathbf{o}) $$
    $$ \mathbf{t}_{min} = \min(\mathbf{t}_{top}, \mathbf{t}_{bottom}) $$
    $$ t_0 = \max(0.0, \max(\mathbf{t}_{min}.x, \mathbf{t}_{min}.y, \mathbf{t}_{min}.z)) $$
    $$ \mathbf{t}_{max} = \max(\mathbf{t}_{top}, \mathbf{t}_{bottom}) $$
    $$ t_1 = \min(\mathbf{t}_{max}.x, \mathbf{t}_{max}.y, \mathbf{t}_{max}.z) $$
    If $t_0 > t_1$, the ray misses the volume [S1, unofficial].

3.  **Coordinate Transformation:** Transform the entry and exit points into volume texture coordinates [S1, unofficial].
    $$ \mathbf{p}_{start} = \frac{(\mathbf{o} + t_0 \mathbf{d}) - \text{box\_bottom}}{\text{box\_top} - \text{box\_bottom}} $$
    $$ \mathbf{p}_{stop} = \frac{(\mathbf{o} + t_1 \mathbf{d}) - \text{box\_bottom}}{\text{box\_top} - \text{box\_bottom}} $$
    $$ \mathbf{r} = \mathbf{p}_{stop} - \mathbf{p}_{start} $$
    $$ L = \|\mathbf{r}\| $$
    $$ \mathbf{s} = \text{step\_length} \cdot \frac{\mathbf{r}}{L} $$
    Where `step_length` is a fixed scalar parameter [S1, unofficial].

4.  **Initialization:**
    $$ \mathbf{p} = \mathbf{p}_{start} + \mathbf{s} $$
    $$ \mathbf{C} = \text{background\_colour}^\gamma $$
    $$ L_{rem} = L $$
    [S1, unofficial].

5.  **Marching Loop:** While $L_{rem} > 0$:
    a. **Sample:** $I = \text{texture}(\text{volume}, \mathbf{p}).r$ [S1, unofficial].
    b. **Threshold Check:** If $I > \tau$ (threshold):
        i. **Refinement:**
           $$ \mathbf{p} \leftarrow \mathbf{p} - \mathbf{s} \cdot 0.5 $$
           $$ I = \text{texture}(\text{volume}, \mathbf{p}).r $$
           $$ \mathbf{p} \leftarrow \mathbf{p} - \mathbf{s} \cdot (I > \tau ? 0.25 : -0.25) $$
           $$ I = \text{texture}(\text{volume}, \mathbf{p}).r $$
        ii. **Shading:**
            $$ \mathbf{L} = \text{normalize}(\mathbf{l}_{pos} - \mathbf{p}) $$
            $$ \mathbf{V} = -\text{normalize}(\mathbf{d}) $$
            $$ \mathbf{N} = \text{normal}(\mathbf{p}, I) $$
            $$ \mathbf{H} = \text{normalize}(\mathbf{L} + \mathbf{V}) $$
            $$ I_a = 0.1 $$
            $$ I_d = 1.0 \cdot \max(0, \mathbf{N} \cdot \mathbf{L}) $$
            $$ I_s = 8.0 \cdot \max(0, \mathbf{N} \cdot \mathbf{H})^{600} $$
            $$ \mathbf{C} = (I_a + I_d) \cdot \mathbf{c}_{mat} + I_s \cdot (1, 1, 1) $$
            The loop terminates when the surface is found or the ray exits the volume [S1, unofficial].
    c. **Advance:**
        $$ L_{rem} \leftarrow L_{rem} - \text{step\_length} $$
        $$ \mathbf{p} \leftarrow \mathbf{p} + \mathbf{s} $$
    [S1, unofficial].

6.  **Final Output:**
    $$ \mathbf{C}_{out} = \mathbf{C}^{1/\gamma} $$
    [S1, unofficial].

**Parameters:**
*   `step_length`: Fixed step size scalar [S1, unofficial].
*   `threshold` ($\tau$): Scalar value compared against sampled intensity to detect the surface [S1, unofficial].
*   `gamma`: Color space gamma exponent [S1, unofficial].
*   Blinn-Phong constants: Ambient $I_a=0.1$, Diffuse $I_d=1.0$, Specular power $600$, Specular scale $8.0$ [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** The refinement step uses fixed fractions of `step_vector` (0.5 and 0.25) [S1, unofficial].
*   **Boundaries:** The slab intersection handles ray-box clipping; rays with $t_0 > t_1$ are discarded [S1, unofficial].
*   **Normal Calculation:** The `normal` function computes $\nabla f$ via central finite differences [G].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def isosurface_ray_marching_blinn_phong(ray_origin, x, y, w, h, focal, aspect, view_mat,
                                        box_bottom, box_top, volume_texture, light_position, 
                                        material_color, background_color, gamma, threshold, step_length):
    # 1. Ray Generation
    d_ndc = (2.0 * x / w - 1.0, 2.0 * y / h - 1.0, -focal)
    d_ndc = (d_ndc[0] * aspect, d_ndc[1], d_ndc[2])
    ray_direction = normalize(view_mat @ (d_ndc[0], d_ndc[1], d_ndc[2], 1))[:3]
    
    # 2. Slab Intersection
    direction_inv = tuple(1.0 / c for c in ray_direction)
    t_top = tuple(direction_inv[i] * (box_top[i] - ray_origin[i]) for i in range(3))
    t_bottom = tuple(direction_inv[i] * (box_bottom[i] - ray_origin[i]) for i in range(3))
    t_min = tuple(min(t_top[i], t_bottom[i]) for i in range(3))
    t0 = max(0.0, max(t_min[0], t_min[1], t_min[2]))
    t_max = tuple(max(t_top[i], t_bottom[i]) for i in range(3))
    t1 = min(t_max[0], t_max[1], t_max[2])
    
    if t0 > t1:
        return background_color # Ray misses volume

    # 3. Coordinate Transformation
    ray_start = tuple((ray_origin[i] + ray_direction[i] * t0 - box_bottom[i]) / (box_top[i] - box_bottom[i]) for i in range(3))
    ray_stop = tuple((ray_origin[i] + ray_direction[i] * t1 - box_bottom[i]) / (box_top[i] - box_bottom[i]) for i in range(3))
    ray_vec = tuple(ray_stop[i] - ray_start[i] for i in range(3))
    ray_length = length(ray_vec)
    step_vector = tuple(step_length * ray_vec[i] / ray_length for i in range(3))
    
    # 4. Initialization
    position = tuple(ray_start[i] + step_vector[i] for i in range(3))
    colour = tuple(background_color[i] ** gamma for i in range(3))
    remaining_length = ray_length
    
    # 5. Marching Loop
    while remaining_length > 0:
        # [G] Standard texture lookup (e.g., trilinear interpolation)
        intensity = texture(volume_texture, position)[0]
        
        if intensity > threshold:
            # Refine position
            position = tuple(position[i] - step_vector[i] * 0.5 for i in range(3))
            intensity = texture(volume_texture, position)[0]
            if intensity > threshold:
                position = tuple(position[i] - step_vector[i] * 0.25 for i in range(3))
            else:
                position = tuple(position[i] + step_vector[i] * 0.25 for i in range(3))
            intensity = texture(volume_texture, position)[0]
            
            # Compute Blinn-Phong shading
            L = normalize(tuple(light_position[i] - position[i] for i in range(3)))
            V = normalize(tuple(-ray_direction[i] for i in range(3)))
            N = compute_normal(position, volume_texture)
            H = normalize(tuple(L[i] + V[i] for i in range(3)))
            
            Ia = 0.1
            Id = 1.0 * max(0.0, dot(N, L))
            Is = 8.0 * max(0.0, dot(N, H)) ** 600.0
            
            colour = tuple((Ia + Id) * material_color[i] + Is for i in range(3))
            break # Surface found, stop marching
            
        # Advance ray
        remaining_length -= step_length
        position = tuple(position[i] + step_vector[i] for i in range(3))
        
    # 6. Final Output
    final_colour = tuple(colour[i] ** (1.0 / gamma) for i in range(3))
    return final_colour

def compute_normal(position, volume_texture):
    # [G] Standard central difference for gradient approximation
    eps = 1e-5
    dx = texture(volume_texture, tuple(position[i] + (eps if i == 0 else 0) for i in range(3)))[0] - \
         texture(volume_texture, tuple(position[i] - (eps if i == 0 else 0) for i in range(3)))[0]
    dy = texture(volume_texture, tuple(position[i] + (eps if i == 1 else 0) for i in range(3)))[0] - \
         texture(volume_texture, tuple(position[i] - (eps if i == 1 else 0) for i in range(3)))[0]
    dz = texture(volume_texture, tuple(position[i] + (eps if i == 2 else 0) for i in range(3)))[0] - \
         texture(volume_texture, tuple(position[i] - (eps if i == 2 else 0) for i in range(3)))[0]
    return normalize((dx, dy, dz))

# Helper functions for valid Python execution
def normalize(v):
    l = length(v)
    return tuple(c / l for c in v) if l > 0 else v
def dot(a, b):
    return sum(a[i] * b[i] for i in range(len(a)))
def length(v):
    return sum(c * c for c in v) ** 0.5
def texture(tex, pos):
    # [G] Standard texture lookup (e.g., trilinear interpolation)
    return (0.5,)
```

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of steps along the ray [G]. The number of steps is determined by the ray length divided by `step_length` [S1, unofficial].
*   **Memory Complexity:** $O(1)$ per ray, excluding the volume texture storage [G].
*   **Measured Performance:** Not given in the sources.
*   **Strengths:** Simple implementation; Blinn-Phong shading provides basic specular highlights; slab intersection efficiently culls rays missing the volume [G].
*   **Limitations:** Fixed step size may lead to aliasing or missed details if `step_length` is not chosen carefully; refinement is heuristic and may not converge to the exact isosurface; no accumulation of transmittance/opacity, only first-hit shading [G].
*   **When to use:** Real-time rendering of isosurfaces where performance is critical and high-fidelity volume integration is not required [G].
*   **When not:** When accurate density integration or soft shadows are needed [G].

## Background
The method is described in the `subvol` project [S1, unofficial]. It combines standard ray-box intersection techniques with a fixed-step marching algorithm and Blinn-Phong shading for isosurface visualization [S1, unofficial].

## Sources
[S1] jimpelton/subvol, https://github.com/jimpelton/subvol, fetched 2026-10-26 (unofficial)
