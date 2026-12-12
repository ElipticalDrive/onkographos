# Terrain Raymarching

Also called: Heightmap Raymarching, 高度场

## Overview
Terrain Raymarching renders a 3D terrain surface defined by a heightmap (either a texture or a procedural function) by casting rays from the camera and stepping along them until they intersect the height-defined surface [S1, unofficial]. It solves the problem of visualizing scalar height fields as pseudo-3D geometry without polygonization [S2, unofficial]. The method treats the terrain as a continuous surface $y = h(x, z)$ defined by the heightmap value at the ray's $xz$ position [S1, unofficial]. It builds on [Procedural and Mathematical Surfaces](13400-procedural-and-mathematical-surfaces.md) by evaluating a scalar height function directly along the ray path.

## How it works
**Inputs:**
*   Camera parameters: position $\mathbf{o}$ and direction vector $\mathbf{d}$ per pixel [G].
*   Heightmap function $h(x, z)$: returns the height $y$ at world coordinates $(x, z)$, implemented as a texture lookup or procedural noise function [S1, unofficial].
*   Step size $\Delta$: the distance to advance along the ray per iteration [G].

**Outputs:**
*   Color buffer: pixel color determined by height and lighting [G].

**Data Structures:**
*   No complex data structures are required beyond the heightmap storage (texture or procedural state) [G].

**Algorithm:**
1.  For each pixel, construct a ray $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$, where $\mathbf{o}$ is the camera position and $\mathbf{d}$ is the normalized direction vector [G].
2.  Initialize the current point $\mathbf{p} = \mathbf{o}$ and step counter $t = 0$ [G].
3.  Loop while $t$ is less than a maximum distance and the ray has not hit the terrain:
    a.  Evaluate the terrain height at the current ray's $x$ and $z$ coordinates: $y_{\text{terrain}} = h(p_x, p_z)$ [S1, unofficial].
    b.  Get the ray's current height: $y_{\text{ray}} = p_y$ [G].
    c.  Check for intersection: if $y_{\text{ray}} \le y_{\text{terrain}}$, the ray has hit or passed below the surface [S1, unofficial]. Break the loop.
    d.  Advance the ray: $t \leftarrow t + \Delta$, $\mathbf{p} \leftarrow \mathbf{o} + t\mathbf{d}$ [S1, unofficial].
4.  If an intersection was found, calculate the surface normal at the hit point $\mathbf{p}_{\text{hit}}$ to determine shading [G]. The normal is approximated by finite differences of the heightmap:
    $$ \mathbf{n} = \frac{1}{\sqrt{1 + (\frac{\partial h}{\partial x})^2 + (\frac{\partial h}{\partial z})^2}} \begin{bmatrix} -\frac{\partial h}{\partial x} \\ 1 \\ -\frac{\partial h}{\partial z} \end{bmatrix} $$ [G].
5.  Shade the point $\mathbf{p}_{\text{hit}}$ using the normal and lighting model, such as raymarching towards a light source for shadows [S1, unofficial].
6.  Color the pixel based on height (e.g., snow for high, grass for low) or the shading result [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def render_terrain_raymarch(camera_pos, camera_dirs, heightmap, max_steps, step_size):
    for u, v in camera_dirs:
        ray_origin = camera_pos
        ray_direction = camera_dirs[(u, v)]
        
        current_pos = list(ray_origin)
        hit = False
        t = 0.0
        
        for _ in range(max_steps):
            terrain_height = heightmap(current_pos[0], current_pos[2])
            
            if current_pos[1] <= terrain_height:
                hit = True
                break
            
            t += step_size
            current_pos = [ray_origin[0] + ray_direction[0] * t,
                           ray_origin[1] + ray_direction[1] * t,
                           ray_origin[2] + ray_direction[2] * t]
            
        if hit:
            dx = heightmap(current_pos[0] + 0.1, current_pos[2]) - heightmap(current_pos[0] - 0.1, current_pos[2])
            dz = heightmap(current_pos[0], current_pos[2] + 0.1) - heightmap(current_pos[0], current_pos[2] - 0.1)
            len_n = math.sqrt(dx*dx + 0.04 + dz*dz)
            normal = [-dx/len_n, 0.2/len_n, -dz/len_n]
            color = shade(current_pos, normal)
        else:
            color = background_color
            
        set_pixel_color(u, v, color)
```

**Parameters:**
*   `step_size`: Determines the granularity of the march. Not given in the sources.
*   `max_steps`: Limits rendering distance. Not given in the sources.

**Edge Cases:**
*   **Perspective Occlusion:** The method may occlude parts of the region due to perspective relationships [S2, unofficial].

## Subtopics

### [Heightfield Rendering](1634-heightfield-rendering.md)
Heightfield Rendering is a software rendering technique that projects a 2D heightmap onto a 2D screen by casting rays from the camera through the scene depth at discrete intervals, sampling the heightmap to determine visible surface pixels, and filling vertical spans from the horizon down to the projected terrain height. It solves the hidden surface problem for terrain by maintaining a per-column occlusion buffer, ensuring only the closest visible segment is drawn. Unlike standard ray marching which casts one ray per pixel, this method casts multiple rays per column at increasing depth intervals (Level of Detail) to create a perspective effect. It builds on [Terrain Raymarching](1357-terrain-raymarching.md) by explicitly managing discrete depth slices and screen-space coordinate stepping.

### Horizon Mapping
Horizon Mapping is a technique to describe the self-occlusion of a heightfield by calculating visibility [S3, unofficial]. Visibility is calculated by determining the altitude or horizon angle for a set of azimuth directions for every point in the surface [S3, unofficial]. This data is stored into a horizon map [S3, unofficial].

### GPU Ray Casting for Terrain
GPU Ray Casting for Terrain is a method using multiresolution height field data to render terrain in real-time via ray casting on the GPU, where the terrain surface is never polygonalized [S4, unofficial]. Unlike rasterization-based methods, this approach suffers from slower rendering speed because GPUs are optimized for rasterization, and image quality techniques such as hardware-based multisampling are lost [S4, unofficial].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of steps per pixel [G]. Performance is heavily dependent on the step size and terrain complexity [G].
*   **Memory Complexity:** Low, primarily storing the heightmap [G].
*   **Strengths:** Infinite geometric detail; no polygonization artifacts; easy to implement procedural terrain [S1, unofficial].
*   **Limitations:** Slower than rasterization on GPUs due to lack of hardware optimization for ray casting [S4, unofficial]; perspective occlusion issues [S2, unofficial].
*   **When to use:** When infinite detail is required or when avoiding polygonization artifacts is critical [G].
*   **When not to use:** When performance is paramount and the terrain can be adequately represented by polygons [G].

## Background
Raymarching is a general technique that fits the GPU, as each pixel can be calculated independently [S1, unofficial]. The technique leverages the simplicity of heightmap representations to create complex 3D scenes without explicit mesh generation [S2, unofficial]. The concept of using ray casting for terrain on the GPU was demonstrated by Dick et al. in 2009, highlighting the trade-offs between rasterization and ray casting for real-time virtual simulations [S4, unofficial].

## Sources
[S1] Raymarching Distance Fields (2013), http://9bitscience.blogspot.com/2013/07/raymarching-distance-fields_14.html, fetched 2026-10-26 (unofficial)
[S2] 第9 章：科学可视化, http://simingchen.me/smart-textbook/ch9/index.html, fetched 2026-10-30 (unofficial)
[S3] Real-Time Ray Traced Voxel Global Illumination, https://doi.org/10.34626/0vdq-7m27, fetched 2026-10-26 (unofficial)
[S4] PDF Voxel-Based Terrain for Real-Time Virtual Simulations, https://www.transvoxel.org/Lengyel-VoxelTerrain.pdf, fetched 2026-10-29 (unofficial)
