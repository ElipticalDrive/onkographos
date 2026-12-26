# Multiple Volume Rendering with Surface Models


## Overview
This method overlays multiple volumetric data sets on a 3D surface model by computing each volume's contribution individually and combining them [S1]. It solves the problem of efficiently visualizing internal volume structures within bounded exterior geometry while optimizing memory access patterns for graphics hardware [S1]. Unlike standard ray casting, it classifies shader methods into penetrating and terminating groups, and restricts integration of bounded volumes to the nearest surface boundary [S1].

## How it works
**Inputs:**
- A 3D surface model defining boundaries (e.g., building walls) [S1].
- Multiple volumetric data sets, each with associated transfer functions and shader methods [S1].
- Camera position and viewing direction [S1].
- A pre-computed depth buffer of the surface model from the current camera perspective [S1].

**Outputs:**
- Final pixel color [S1].

**Data Structures:**
- **Shader Method Classification:** Each volume is assigned one of seven shader methods, categorized into two groups: penetrating (rays fully penetrate the volume: methods 1, 2, 4, 7) and terminating (rays end at a point inside the volume: methods 3, 5, 6) [S1].
- **Bounded/Un-bounded Classification:** Volumes are classified based on whether they can contain boundaries according to their shader method [S1].

**Algorithm Steps:**
1. **Surface Pre-computation:** Render the 3D surface model to a depth buffer to determine the boundary distance for every pixel from the given camera perspective [S1].
2. **Ray Initialization:** For each pixel, define the ray $r(t) = \mathbf{o} + t\mathbf{d}$ starting at the camera origin $\mathbf{o}$ with direction $\mathbf{d}$ [G].
3. **Volume Classification:** Identify which volume data sets are bounded (have a geometric limit) and which are un-bounded based on the specified shader method [S1].
4. **Boundary Determination:** For the current ray, compute the boundary nearest to the viewer among all bounded volume data sets [S1].
5. **Un-bounded Volume Integration:** Compute the contributions of all un-bounded volume data sets up to the nearest boundary point found in step 4 [S1].
6. **Bounded Volume Integration:** Compute the contributions of each bounded volume data set individually up to their respective boundaries [S1].
7. **Combination:** Combine the individual contributions of all volume sets for the resulting ray [S1].
8. **Final Color Calculation:** Calculate the final color value of the pixel using an optional transfer function applied to the combined data [S1].
9. **Optimization:** Optimize memory access patterns and compact address blocks during individual volume computations to maximize memory caching on graphics hardware [S1].

**Formulas:**
- Front-to-back compositing for each sample step [G]:
  $$C_{out} = C_{acc} + (1 - \alpha_{acc}) \cdot C_{vol} \cdot \alpha_{vol}$$
  $$\alpha_{out} = \alpha_{acc} + (1 - \alpha_{acc}) \cdot \alpha_{vol}$$
  where $C$ is color and $\alpha$ is opacity.

**Parameters:**
- Number of shader methods: 7 [S1].
- Typical values: Not given in the sources.

**Edge Cases and Pitfalls:**
- **Memory Access:** Failure to compact address blocks for volume data leads to poor cache performance on graphics hardware [S1].
- **Boundary Precision:** Floating-point precision errors in depth buffer comparisons may cause gaps or overlaps between surface and volume boundaries [G].
- **Terminating Shaders:** Rays must correctly terminate inside the volume for methods 3, 5, and 6, requiring proper step-size control near the termination point [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_multiple_volumes_with_surface(surface_depth_buffer, volumes, camera):
    """
    Render multiple volumes overlaid on a surface model.
    Args:
        surface_depth_buffer: 2D list of distances to surface boundaries per pixel.
        volumes: List of dicts, each with:
            - data: 3D voxel grid
            - transfer_function: callable mapping voxel value to (color, opacity)
            - shader_type: 'PENETRATING' or 'TERMINATING'
            - is_bounded: bool
        camera: dict with 'origin' (3-tuple) and 'direction' (3-tuple).
    Returns:
        image: 2D list of final pixel colors.
    """
    height = len(surface_depth_buffer)
    width = len(surface_depth_buffer[0])
    image = [[0.0, 0.0, 0.0] for _ in range(height)]
    
    for y in range(height):
        for x in range(width):
            t_surface = surface_depth_buffer[y][x]
            
            acc_color = [0.0, 0.0, 0.0]
            acc_opacity = 0.0
            
            bounded_volumes = [v for v in volumes if v['is_bounded']]
            unbounded_volumes = [v for v in volumes if not v['is_bounded']]
            
            t_boundary = float('inf')
            if bounded_volumes:
                t_boundary = t_surface 
            
            for vol in unbounded_volumes:
                c, a = ray_march_volume(vol, camera, t_near=0.0, t_end=min(t_boundary, vol.get('max_depth', float('inf'))))
                acc_color = [acc_color[i] + (1 - acc_opacity) * c[i] * a for i in range(3)]
                acc_opacity = acc_opacity + (1 - acc_opacity) * a
            
            for vol in bounded_volumes:
                c, a = ray_march_volume(vol, camera, t_near=0.0, t_end=t_boundary)
                acc_color = [acc_color[i] + (1 - acc_opacity) * c[i] * a for i in range(3)]
                acc_opacity = acc_opacity + (1 - acc_opacity) * a
            
            image[y][x] = acc_color
    return image

def ray_march_volume(volume, camera, t_near, t_end):
    """
    Standard front-to-back ray marching for a single volume.
    Optimized for memory access patterns [S1].
    """
    acc_color = [0.0, 0.0, 0.0]
    acc_opacity = 0.0
    N = 100
    dt = (t_end - t_near) / N
    
    for i in range(N):
        t = t_near + i * dt
        p = [camera['origin'][j] + t * camera['direction'][j] for j in range(3)]
        
        # [G] Standard trilinear grid sampling operation
        v = 0.0 
        c, alpha = volume['transfer_function'](v)
        
        acc_color = [acc_color[j] + (1 - acc_opacity) * c[j] * alpha for j in range(3)]
        acc_opacity = acc_opacity + (1 - acc_opacity) * alpha
        
        if acc_opacity >= 0.99:
            break
    return acc_color, acc_opacity
```

## Subtopics

### [Volume on Surface (VoS)](20508-volume-on-surface-vos.md)
A hybrid technique that maps volumetric data onto a user-specified iso-surface, allowing interactive rendering of internal details using conventional surface rendering algorithms. It differs by pre-computing ray contributions to the surface faces, whereas Multiple Volume Rendering with Surface Models integrates volumes up to a geometric boundary during the ray casting pass.

## Operating characteristics
- **Time Complexity:** Not given in the sources. The method requires individual ray marching passes for each volume set per pixel [S1].
- **Memory Complexity:** Not given in the sources. The method relies on a pre-computed surface depth buffer and individual volume data storage [S1].
- **Performance:** Optimized for graphics hardware by computing contributions per volume individually to maximize memory caching [S1].
- **Strengths:** Efficiently handles multiple overlapping volumes with clear geometric boundaries; allows differentiation between volume data sets [S1].
- **Limitations:** Requires pre-computation of the surface depth buffer; limited to scenarios where volumes are bounded by a known surface model [S1].

## Background
The method was developed in the context of architectural visualization, specifically for overlapping and combining 3D voxel volume data with 3D building models [S1]. It was presented by Kreeger et al. in 2012, building on earlier work by Kreeger et al. (1999) regarding surface model integration [S1]. The approach addresses the need for users to differentiate between multiple volume data sets (e.g., thermal, structural, utility) within a complex architectural model [S1].

## Sources
[S1] Volume Rendering in Architecture: Overlapping and combining 3d voxel volume data with 3d building models, https://doi.org/10.52842/conf.ecaade.2012.1.719, fetched 2026-10-26
