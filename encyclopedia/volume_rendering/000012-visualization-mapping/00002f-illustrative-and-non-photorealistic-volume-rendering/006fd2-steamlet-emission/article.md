# Steamlet Emission

Also called: Particle Systems for Volume, Steam Rendering

## Overview
Steamlet Emission is a technique for visualizing 3D data by emitting and propagating particles, referred to as "steamlets," through the volume without surface extraction [S1, unofficial]. It replaces continuous volume integration with a discrete particle system approach, simulating phenomena like advection and diffusion [S1, unofficial]. The method differs from traditional ray casting by accumulating discrete particle contributions along viewing rays [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D scalar field (volume data), an emission strategy, and optical properties for the steamlets (color, opacity, velocity) [S1, unofficial].
*   **Output:** A 2D image produced by integrating steamlet contributions along viewing rays [S1, unofficial].

**Data Structures:**
Each steamlet is represented as a particle with the following fields [S1, unofficial]:
*   `position`: 3D vector $(x, y, z)$ indicating location within the volume.
*   `velocity`: 3D vector $(v_x, v_y, v_z)$ indicating direction and speed of propagation.
*   `optical_properties`: Scalar or vector values defining color and opacity contribution.

**Steps:**
1.  **Emission:** Emit multiple steamlets from various points within the volume [S1, unofficial][S2, unofficial]. Distribution strategies mentioned include uniform, density-based, and gradient-based emission [S1, unofficial][S2, unofficial].
2.  **Propagation:** Simulate the movement of steamlets using a particle system approach. Each steamlet updates its position based on its velocity, simulating simple phenomena such as advection and diffusion [S1, unofficial]. [G] In a standard implementation, this involves iterating through time steps $t$, updating position $P_{t+1} = P_t + V_t \cdot \Delta t$, and potentially applying diffusion noise to the velocity or position.
3.  **Integration:** Integrate the contributions of all steamlets along viewing rays to produce the initial image [S1, unofficial]. This involves accumulating the color and opacity values of each steamlet intersected by a ray.
4.  **Compositing:** Apply compositing techniques, such as front-to-back or back-to-front compositing, to ensure correct blending of steamlet contributions [S1, unofficial]. [G] Front-to-back compositing is typically preferred for alpha-blended steamlets to handle transparency correctly: $C_{out} = C_{in} + C_{steam} \cdot \alpha_{steam} \cdot (1 - \alpha_{accumulated})$.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def ray_point_distance(ray_origin, ray_dir, point):
    """Returns the perpendicular distance from a point to a ray."""
    ap = [point[i] - ray_origin[i] for i in range(3)]
    proj = sum(ap[i] * ray_dir[i] for i in range(3))
    closest = [ray_origin[i] + proj * ray_dir[i] for i in range(3)]
    return math.sqrt(sum((ap[i] - (closest[i] - ray_origin[i]))**2 for i in range(3)))

def emit_particles(volume_min, volume_max, strategy, count):
    """Generates `count` particles within the given volume bounds."""
    particles = []
    for _ in range(count):
        pos = [random.uniform(volume_min[i], volume_max[i]) for i in range(3)]
        vel = [random.uniform(-1.0, 1.0) for _ in range(3)]
        length = math.sqrt(sum(v**2 for v in vel))
        if length > 0:
            vel = [v / length for v in vel]
        particles.append({'position': pos, 'velocity': vel, 'color': [0.5, 0.5, 0.5], 'opacity': 0.1})
    return particles

def render_steamlet_emission(volume_data, camera, emission_strategy, particle_count=1000, particle_radius=0.5):
    """
    Renders a volume using Steamlet Emission.
    
    Args:
        volume_data: 3D array of scalar values.
        camera: Object with `generate_ray(x, y)` returning (origin, direction).
        emission_strategy: String ('uniform', 'density', 'gradient').
        particle_count: Number of steamlets to emit.
        particle_radius: Distance threshold for ray-particle intersection.
        
    Returns:
        2D image array of shape (height, width, 3).
    """
    # 1. Emit Steamlets
    volume_min = [0.0, 0.0, 0.0]
    volume_max = [1.0, 1.0, 1.0]
    steamlets = emit_particles(volume_min, volume_max, emission_strategy, particle_count)
    
    # 2. Propagate Steamlets (Simplified single-step)
    delta_time = 0.1
    for p in steamlets:
        p['position'] = [p['position'][i] + p['velocity'][i] * delta_time for i in range(3)]
        
    # 3. Integrate and Composite
    image_width, image_height = camera.resolution
    image = [[[0.0, 0.0, 0.0] for _ in range(image_width)] for _ in range(image_height)]
    
    for y in range(image_height):
        for x in range(image_width):
            ray_origin, ray_dir = camera.generate_ray(x, y)
            accumulated_color = [0.0, 0.0, 0.0]
            accumulated_alpha = 0.0
            
            # Find particles intersecting the ray
            intersecting = []
            for p in steamlets:
                dist = ray_point_distance(ray_origin, ray_dir, p['position'])
                if dist < particle_radius:
                    t = sum((p['position'][i] - ray_origin[i]) * ray_dir[i] for i in range(3))
                    intersecting.append((t, p))
            
            # Sort by distance along ray (front-to-back)
            intersecting.sort(key=lambda item: item[0])
            
            for t, p in intersecting:
                color = p['color']
                alpha = p['opacity']
                
                # Front-to-back compositing
                contribution = [color[i] * alpha * (1.0 - accumulated_alpha) for i in range(3)]
                accumulated_color = [accumulated_color[i] + contribution[i] for i in range(3)]
                accumulated_alpha += alpha * (1.0 - accumulated_alpha)
                
                if accumulated_alpha >= 1.0:
                    break
            
            image[y][x] = accumulated_color
            
    return image
```

**Parameters:**
*   `particle_count`: Number of steamlets. Not given in the sources.
*   `particle_radius`: Intersection threshold for ray-particle tests. Not given in the sources.
*   `emission_strategy`: Determines particle distribution. Options: 'uniform', 'density', 'gradient' [S1, unofficial][S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Fuzzy Boundaries:** The method is unsuitable for visualizing volumes with fuzzy boundaries or intricate external details [S1, unofficial].
*   **Performance:** The particle system approach's performance depends on the number of steamlets and propagation complexity [S1, unofficial].
*   **Distribution:** The sources state that common strategies exclude uniform, density-based, or gradient-based distributions, though these are listed as options [S1, unofficial][S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Depends on the number of steamlets and the complexity of the propagation simulation [S1, unofficial].
*   **Memory Complexity:** Depends on the number of steamlets stored in memory. Each steamlet requires storage for position, velocity, and optical properties [S1, unofficial].
*   **Strengths:** Directly visualizes exterior structure without surface extraction; can simulate phenomena like advection and diffusion; offers editability of individual components [S1, unofficial].
*   **Limitations:** Unsuitable for volumes with fuzzy boundaries or intricate external details [S1, unofficial].
*   **When to Use:** When an illustrative, obscured view of the volume's exterior structure is desired, or when simulating steam-like phenomena is beneficial. [G]
*   **When Not to Use:** When precise structural fidelity of fuzzy boundaries or intricate external details is required. [G]

## Background
Steamlet Emission, also known as Steam Rendering or Particle Systems for Volume, is a technique for visualizing 3D data by emitting and propagating particles through the volume [S1, unofficial][S2, unofficial]. It was developed as an alternative to traditional surface rendering methods that rely on extracting surfaces from the data [S1, unofficial].

## Sources
[S1] Llama version of Ct Volume Rendering, https://www.flyriver.com/l/ct-volume-rendering, fetched 2026-10-29 (unofficial)
[S2] ChatGPT version of Ct Volume Rendering, https://www.flyriver.com/s/ct-volume-rendering, fetched 2026-10-29 (unofficial)
