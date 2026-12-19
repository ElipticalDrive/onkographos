# Isosurface Ray Marching with Blinn-Phong Shading

Also called: Ray Marching with Slab Intersection and Blinn-Phong Shading, isosurface rendering via ray marching

## Overview
Isosurface Ray Marching with Blinn-Phong Shading is a volume rendering technique that casts rays from the camera through each pixel, intersects them with an axis-aligned bounding box (AABB) of the volume, and marches along the ray to find the first voxel exceeding a threshold, then computes shading using a Blinn-Phong model [S1, unofficial]. It uses a fixed step length parameter and slab-based ray-box intersection for traversal bounds [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Volume texture (scalar field), camera parameters (origin, direction, viewport size, aspect ratio, focal length, view matrix), light position, material color, background color, gamma, threshold value, and fixed step length [S1, unofficial].
*   **Output:** Final pixel color [S1, unofficial].

**Data Structures:**
*   **Volume Texture:** 3D texture sampled at `position` [S1, unofficial].
*   **Block Bounds:** Defined by `bottom` and `top` vectors representing the AABB of the volume in world space [S1, unofficial].
*   **Ray Parameters:** `ray_origin`, `ray_direction`, `t_0` (entry distance), `t_1` (exit distance) [S1, unofficial].

**Numbered Steps:**

1.  **Ray Generation:** Compute the ray direction from fragment coordinates [S1, unofficial].
    $$ \mathbf{d}_{ndc} = \left( 2.0 \frac{x}{w} - 1.0, \, 2.0 \frac{y}{h} - 1.0, \, -f \right) $$
    $$ \mathbf{d}_{ndc}.x \leftarrow \mathbf{d}_{ndc}.x \cdot \text{aspect\_ratio} $$
    $$ \mathbf{d} = \text{normalize}\left( (\mathbf{d}_{ndc}, 0) \cdot \mathbf{M}_{view} \right) $$
    Where $x, y$ are fragment coordinates, $w, h$ are viewport dimensions, $f$ is focal length, and $\mathbf{M}_{view}$ is the view matrix [S1, unofficial].

2.  **Slab Intersection:** Compute entry ($t_0$) and exit ($t_1$) distances of the ray with the volume AABB defined by `box.bottom` and `box.top` [S1, unofficial].
    $$ \mathbf{d}_{inv} = \frac{1}{\mathbf{d}} $$
    $$ \mathbf{t}_{top} = \mathbf{d}_{inv} \cdot (\text{box.top} - \mathbf{o}) $$
    $$ \mathbf{t}_{bottom} = \mathbf{d}_{inv} \cdot (\text{box.bottom} - \mathbf{o}) $$
    $$ \mathbf{t}_{min} = \min(\mathbf{t}_{top}, \mathbf{t}_{bottom}) $$
    $$ t_0 = \max(0.0, \max(\mathbf{t}_{min}.x, \mathbf{t}_{min}.y)) $$
    $$ \mathbf{t}_{max} = \max(\mathbf{t}_{top}, \mathbf{t}_{bottom}) $$
    $$ t_1 = \min(\mathbf{t}_{max}.x, \mathbf{t}_{max}.y) $$
    If $t_0 > t_1$, the ray misses the volume [S1, unofficial].

3.  **Coordinate Transformation:** Transform the entry and exit points into volume texture coordinates [S1, unofficial].
    $$ \mathbf{p}_{start} = \frac{(\mathbf{o} + t_0 \mathbf{d}) - \text{bottom}}{\text{top} - \text{bottom}} $$
    $$ \mathbf{p}_{stop} = \frac{(\mathbf{o} + t_1 \mathbf{d}) - \text{bottom}}{\text{top} - \text{bottom}} $$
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
            Terminate loop [S1, unofficial].
    c. **Advance:**
        $$ L_{rem} \leftarrow L_{rem} - \text{step\_length} $$
        $$ \mathbf{p} \leftarrow \mathbf{p} + \mathbf{s} $$
    [S1, unofficial].

6.  **Final Output:**
    $$ \mathbf{C}_{out} = \mathbf{C}^{1/\gamma} $$
    [S1, unofficial].

**Parameters:**
*   `step_length`: Fixed step size scalar [S1, unofficial].
*   `threshold` ($\tau$): Scalar value for isosurface extraction [S1, unofficial].
*   `gamma`: Color space gamma exponent [S1, unofficial].
*   Blinn-Phong constants: Ambient $I_a=0.1$, Diffuse $I_d=1.0$, Specular power $600$, Specular scale $8.0$ [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** The refinement step uses fixed fractions of `step_vector` (0.5 and 0.25) [S1, unofficial].
*   **Boundaries:** The slab intersection handles ray-box clipping; rays with $t_0 > t_1$ are discarded [S1, unofficial].
*   **Normal Calculation:** The `normal` function computes $\nabla f$ via central finite differences [G].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def isosurface_ray_marching_blinn_phong(ray_origin, ray_direction, box_bottom, box_top, 
                                        volume_texture, light_position, material_color, 
                                        background_color, gamma, threshold, step_length):
    # 1. Ray Generation (uniforms: x, y, w, h, aspect, focal, view_mat)
    d_ndc = (2.0 * x / w - 1.0, 2.0 * y / h - 1.0, -focal)
    d_ndc = (d_ndc[0] * aspect, d_ndc[1], d_ndc[2])
    ray_direction = normalize(vec4(d_ndc, 0) * view_mat).xyz
    
    # 2. Slab Intersection
    direction_inv = 1.0 / ray_direction
    t_top = direction_inv * (box_top - ray_origin)
    t_bottom = direction_inv * (box_bottom - ray_origin)
    t_min = min(t_top, t_bottom)
    t0 = max(0.0, max(t_min.x, t_min.y))
    t_max = max(t_top, t_bottom)
    t1 = min(t_max.x, t_max.y)
    
    if t0 > t1:
        return background_color # Ray misses volume

    # 3. Coordinate Transformation
    ray_start = (ray_origin + ray_direction * t0 - box_bottom) / (box_top - box_bottom)
    ray_stop = (ray_origin + ray_direction * t1 - box_bottom) / (box_top - box_bottom)
    ray_vec = ray_stop - ray_start
    ray_length = length(ray_vec)
    step_vector = step_length * ray_vec / ray_length
    
    # 4. Initialization
    position = ray_start + step_vector
    colour = pow(background_color, vec3(gamma))
    remaining_length = ray_length
    
    # 5. Marching Loop
    while remaining_length > 0:
        intensity = texture(volume_texture, position).r
        
        if intensity > threshold:
            # Refine position
            position -= step_vector * 0.5
            intensity = texture(volume_texture, position).r
            if intensity > threshold:
                position -= step_vector * 0.25
            else:
                position += step_vector * 0.25
            intensity = texture(volume_texture, position).r
            
            # Compute Blinn-Phong shading
            L = normalize(light_position - position)
            V = -normalize(ray_direction)
            N = compute_normal(position, volume_texture)
            H = normalize(L + V)
            
            Ia = 0.1
            Id = 1.0 * max(0.0, dot(N, L))
            Is = 8.0 * pow(max(0.0, dot(N, H)), 600.0)
            
            colour = (Ia + Id) * material_color + Is * vec3(1.0)
            break # Surface found, stop marching
            
        # Advance ray
        remaining_length -= step_length
        position += step_vector
        
    # 6. Final Output
    final_colour = pow(colour, vec3(1.0 / gamma))
    return final_colour

def compute_normal(position, volume_texture):
    # [G] Standard central difference for gradient approximation
    eps = 1e-5
    dx = texture(volume_texture, position + vec3(eps, 0, 0)).r - texture(volume_texture, position - vec3(eps, 0, 0)).r
    dy = texture(volume_texture, position + vec3(0, eps, 0)).r - texture(volume_texture, position - vec3(0, eps, 0)).r
    dz = texture(volume_texture, position + vec3(0, 0, eps)).r - texture(volume_texture, position - vec3(0, 0, eps)).r
    return normalize(vec3(dx, dy, dz))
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
This method originates from the `subvol` project [S1, unofficial]. It combines standard ray-box intersection techniques with a fixed-step marching algorithm and Blinn-Phong shading for isosurface visualization [S1, unofficial].

## Sources
[S1] jimpelton/subvol, https://github.com/jimpelton/subvol, fetched 2026-10-26 (unofficial)
