# Isosurface Extraction via Ray Marching

Also called: First-hit ray casting with isosurface thresholding, Marching Cubes-like Ray Intersection

## Overview
Isosurface extraction via ray marching is a direct volume rendering technique that identifies and renders the boundary of a scalar field by detecting where a viewing ray crosses a specific isovalue threshold [S1, S2, unofficial]. Unlike grid-based meshing methods such as [Marching Cubes](30-isosurface-extraction.md) which generate an explicit polygonal mesh, this method computes surface geometry and shading per-pixel during the ray traversal, allowing for interactive isovalue updates without re-meshing [S2, unofficial]. It is distinguished from other extraction methods by its reliance on simple threshold crossing and finite-difference normals rather than topological guarantees or dual-contouring optimization [S1, S2, unofficial].

## How it works
**Inputs:**
*   Scalar volume data $V$ defined on a regular grid [G].
*   Ray origin $\mathbf{o}$ and direction $\mathbf{d}$ for each pixel [G].
*   Isosurface threshold value $T$ (isovalue) [S1, unofficial].
*   Step size $s$ for coarse marching [S1, unofficial].
*   Normal smoothing parameter $u_{IsoSmooth}$ [S1, unofficial].
*   Resolution $u_{Resolution}$ of the volume grid [S1, unofficial].
*   Wall normal toggle $u_{IsoWalls}$ [S1, unofficial].
*   Normal transformation matrix $u_{NMatrix}$ [S1, unofficial].
*   Surface opacity $\alpha_{surf}$ (from transfer function) [S1, unofficial].

**Outputs:**
*   Final pixel color $C_{final}$ and opacity $\alpha_{final}$ [G].

**Data Structures:**
*   Volume $V$: A 3D array or texture where $V(x,y,z)$ returns the scalar density at grid coordinates [G].
*   State variables per ray: `inside` (boolean, initially false), `density` (scalar), `pos` (3D vector), `normal` (3D vector) [G].

**Algorithm Steps:**

1.  **Ray Marching and Crossing Detection:**
    Iterate along the ray from the near plane to the far plane with a fixed step size [S1, unofficial]. For each sample point $\mathbf{p}$, sample density $d = V(\mathbf{p})$ [S1, unofficial]. Check for isosurface crossing: if `inside` is false and $d \ge T$, or `inside` is true and $d < T$ [S1, unofficial]. Toggle the `inside` state accordingly [S1, unofficial]. Proceed to refinement only on the entering crossing (false to true) [S1, unofficial].

2.  **Intersection Refinement:**
    Refine the exact intersection position using binary search over the segment where the crossing occurred [S1, unofficial]. Initialize $a$ to the current distance along the ray, and $b$ to $a + \text{stepSize}$ [S1, unofficial]. Loop 5 times: calculate $exact = (a + b) \times 0.5$ [S1, unofficial]. Evaluate density at $\mathbf{pos} = \mathbf{o} + \mathbf{d} \times exact$ [S1, unofficial]. If $density < T$, set $b = exact$, else set $a = exact$ [S1, unofficial].

3.  **Normal Computation:**
    Compute the surface normal using finite differences [S1, unofficial]. Define a shift vector $\text{shift} = u_{IsoSmooth} / u_{Resolution}$ [S1, unofficial]. Sample density at $\mathbf{p}_{hit} + \text{shift}$ in X, Y, and Z directions [S1, unofficial]. Compute gradient $\nabla f \approx (f(x+\Delta x) - f(x), f(y+\Delta y) - f(y), f(z+\Delta z) - f(z))$ [S1, unofficial]. Normalize the gradient to get the normal [S1, unofficial]. Transform the normal using the normal matrix $u_{NMatrix}$ [S1, unofficial]. If $u_{IsoWalls} > 0$, return fixed normals at bounding box limits instead [S1, unofficial].

4.  **Shading and Compositing:**
    Apply lighting to the isosurface color [S1, unofficial]. Composite the isosurface color using front-to-back blending with $\alpha_{surf}$ [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ray_march_isosurface(ray_origin, ray_direction, volume, isovalue, step_size, resolution, iso_smooth, iso_walls, normal_matrix):
    """
    Renders an isosurface by ray marching.
    :param ray_origin: vec3
    :param ray_direction: vec3
    :param volume: 3D array or texture lookup function
    :param isovalue: float
    :param step_size: float
    :param resolution: float (u_Resolution)
    :param iso_smooth: float (u_IsoSmooth)
    :param iso_walls: float (u_IsoWalls)
    :param normal_matrix: mat3 (u_NMatrix)
    :return: (color, opacity)
    """
    accumulated_color = vec3(0.0)
    accumulated_opacity = 0.0
    inside = False
    
    # Normalize direction to ensure t represents distance [G]
    d = ray_direction / length(ray_direction)
    t = 0.0
    max_dist = 100.0 # Not given in the sources.
    
    while t < max_dist:
        pos = ray_origin + d * t
        density = volume.sample(pos)
        
        # Check for crossing
        if not inside and density >= isovalue:
            inside = True
            # Refine intersection
            a = t
            b = a + step_size # Forward marching step
            for _ in range(5):
                exact = (a + b) * 0.5
                mid_pos = ray_origin + d * exact
                mid_density = volume.sample(mid_pos)
                if mid_density < isovalue:
                    b = exact
                else:
                    a = exact
            hit_pos = ray_origin + d * ((a + b) * 0.5)
            
            # Compute Normal
            delta = iso_smooth / resolution
            grad_x = volume.sample(hit_pos + vec3(delta, 0.0, 0.0)) - density
            grad_y = volume.sample(hit_pos + vec3(0.0, delta, 0.0)) - density
            grad_z = volume.sample(hit_pos + vec3(0.0, 0.0, delta)) - density
            
            if iso_walls > 0.0:
                normal_local = vec3(0.0, 0.0, 1.0) # Simplified wall normal
            else:
                normal_local = normalize(vec3(grad_x, grad_y, grad_z))
            
            normal = normal_matrix * normal_local
            
            # Shading (standard Phong approximation) [G]
            light_dir = normalize(vec3(1.0, 1.0, -1.0))
            view_dir = normalize(-d)
            reflect_dir = reflect(-light_dir, normal)
            specular = pow(max(dot(view_dir, reflect_dir), 0.0), 32.0)
            surface_color = vec3(0.8, 0.8, 0.8) * (0.5 + 0.5 * dot(normal, light_dir)) + vec3(1.0) * specular
            surface_opacity = 1.0 # Or from transfer function
            
            # Front-to-back blending
            accumulated_color = surface_color * surface_opacity + accumulated_color * (1.0 - surface_opacity)
            accumulated_opacity = accumulated_opacity + surface_opacity * (1.0 - accumulated_opacity)
            
            if accumulated_opacity >= 1.0:
                break
                
        elif inside and density < isovalue:
            inside = False
            
        t += step_size
        
    return accumulated_color, accumulated_opacity
```

**Parameters:**
*   `isovalue`: The scalar threshold defining the surface. Can be updated interactively [S2, unofficial].
*   `iso_smooth`: Controls the step size for finite difference normal calculation. Divided by `u_Resolution` [S1, unofficial].
*   `iso_walls`: If $> 0$, enables boundary wall normals (fixed normals at bounding box limits) instead of gradient-based normals [S1, unofficial].

**Pitfalls:**
*   The binary search assumes monotonicity between samples. If the density oscillates rapidly, the intersection might be inaccurate [S1, unofficial].
*   Finite difference normals are sensitive to the step size $\Delta$; too large causes blurring, too small causes noise [S1, unofficial].

## Subtopics

### Interactive Isosurface Picking
A technique to generate an isosurface from a scalar field based on a 3D location pointed to by a stylus, allowing interactive exploration of isovalues without manual entry [S3]. The user points to a specific 3D location within the volume, and the isosurface is computed using the scalar value at that point [S3]. Optionally, a low-resolution preview of the isosurface is displayed in real-time during stylus displacement until the desired value is reached [S3].

## Operating characteristics
*   **Time Complexity:** $O(N \cdot I)$, where $N$ is the number of pixels and $I$ is the number of steps per ray. The binary search adds a constant factor ($5$ iterations) [S1, S2, unofficial].
*   **Memory Complexity:** $O(1)$ per ray, excluding the storage of the volume data itself [G].
*   **Performance:** Performance depends heavily on the volume size and the density of the isosurface. Empty-space skipping can improve performance [S2, unofficial].
*   **Strengths:** No explicit mesh generation required; allows real-time isovalue adjustment; simple to implement on GPU shaders [S1, S2, unofficial].
*   **Limitations:** No topological guarantees (can produce holes or artifacts if sampling is insufficient); normals are approximate [S1, S2, unofficial].
*   **When to use:** Interactive visualization, real-time exploration, simple surface rendering [S1, S2, unofficial].
*   **When not to use:** When topological accuracy is critical, or when a mesh is required for further processing (e.g., physics simulation, 3D printing) [G].

## Background
Isosurface extraction via ray marching is a fundamental technique in direct volume rendering, often implemented in fragment shaders for real-time visualization [S1, S2, unofficial]. Interactive picking techniques extend this method to allow users to select isovalue thresholds by pointing to structures in the volume [S3].

## Sources
[S1] jarusified/WebGL-Volume-rendering, https://github.com/jarusified/WebGL-Volume-rendering, fetched 2026-10-27 (unofficial)
[S2] Volume Rendering, https://docslib.org/doc/4315965/volume-rendering, fetched 2026-10-28 (unofficial)
[S3] A portable interface for tangible exploration of volumetric data, https://doi.org/10.1145/2671015.2671130, fetched 2026-10-29
