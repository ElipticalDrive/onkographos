# Volume Painting

Also called: Artistic brush-stroke volume rendering, Non-photorealistic volume rendering with brush strokes

## Overview
Volume Painting is a non-photorealistic volume rendering technique that visualizes 3D datasets with artistic brush-strokes controlled by user-defined directional texture maps [S1, unofficial]. Unlike general volume rendering which produces photorealistic results, it simulates the brush-stroke of traditional painting in 3D space by combining volumetric rendering with vector fields derived from texture maps [S1, unofficial]. It sets itself apart from siblings like [Volume Illustration](810-volume-illustration.md) by explicitly using user-defined directional textures to control stroke orientation and Perlin noise to modulate stroke width and texture, rather than relying solely on geometric features or fixed artistic styles [S1, unofficial].

## How it works
The method consists of two main phases: Preprocessing (dataset generation) and Volume Painting (rendering) [S1, unofficial].

### Inputs and Outputs
**Inputs:**
1. Triangular mesh models (created in tools like Alias Maya or Topmod) [S1, unofficial].
2. User-defined directional texture map (2D image defining brush-stroke vectors) [S1, unofficial].
3. Parameters:
   * Voxel array size: Typically $30 \times 30 \times 30$ or $50 \times 50 \times 50$, limited by physical memory [S1, unofficial].
   * Perlin noise frequency ($w$): Controls brush-stroke width [S1, unofficial].
   * Threshold ($\tau$): Determines surface boundary detection [S1, unofficial].
   * Opacity threshold: Determines if a point is part of the painted object [S1, unofficial].
   * Arbitrary real number ($a$): Controls thickness for empty-inside objects [S1, unofficial].

**Outputs:**
* A 2D image with artistic, painterly brush-stroke effects [S1, unofficial].

### Data Structures
**Volume Dataset File Structure:**
Each voxel in the 3D array stores four components [S1, unofficial]:
1. **Voxel Index:** Integer identifier.
2. **Signed Distance Field (SDF):** Float value. Positive if outside the surface, negative if inside, zero at the boundary. The absolute value is the distance to the closest surface point [S1, unofficial].
3. **Color:** RGB value assigned via UV texture coordinates [S1, unofficial].
4. **Directional Information:** Vector derived from the user-defined texture map, assigned via UV texture coordinates [S1, unofficial].

**Assignment Logic (Voxelization):**
* **SDF Sign:** Determined by the dot product of the surface normal and the vector from the voxel center to the closest surface point [S1, unofficial].
* **Color/Direction:** Assigned by accessing UV texture coordinates based on the quadratic equation for triangles [S1, unofficial].

### Algorithm Steps

1. **Preprocessing (Voxelization):**
   * Generate the volume dataset from the input triangular mesh [S1, unofficial].
   * For each voxel, calculate the SDF [S1, unofficial].
   * Assign color and directional vectors from the user-defined texture map using UV coordinates [S1, unofficial].

2. **Volume Ray Casting (Boundary Estimation):**
   * Emit rays from the camera through the voxel block [S1, unofficial].
   * Sample along the ray within a bounding box [S1, unofficial].
   * **Do not use standard compositing** ($C_{out} = C_{in} + (1 - \alpha_{in})C_i$) for boundary detection [S1, unofficial].
   * Use the **Bisection Method** to find the surface boundary:
     * Identify a temporary exterior point (SDF > 0) and an interior point (SDF < 0) [S1, unofficial].
     * Divide the distance between them in half [S1, unofficial].
     * Place the surface point between these intersections [S1, unofficial].
     * Iterate until the distance between the two positions is less than a given threshold [S1, unofficial].

3. **Gradient Estimation:**
   Two methods are provided. The Central Difference method is used for geometry normals (unaffected by LIC), while the Geo-Dome method is an alternative for cases where derivatives do not exist [S1, unofficial].

   * **Central Difference Method:**
     Calculate gradient $\vec{N} = [N_x, N_y, N_z]$ from voxel density function $f(x,y,z)$ [S1, unofficial]:
     $$N_x = f(x-1, y, z) - f(x+1, y, z)$$
     $$N_y = f(x, y-1, z) - f(x, y+1, z)$$
     $$N_z = f(x, y, z-1) - f(x, y, z+1)$$

   * **Geo-Dome Method:**
     * Position a Geo-Dome (spherical geometry with unit-length vertices $\vec{v}_i$) at the surface point [S1, unofficial].
     * Calculate gradient $\nabla f \approx \sum_{i=0}^{K} a_i \vec{v}_i$ [S1, unofficial]:
       * $a_i = 1$ if $f(\vec{v}_i + p) \ge 0$ (outside) [S1, unofficial].
       * $a_i = 0$ if $f(\vec{v}_i + p) < 0$ (inside) [S1, unofficial].
     * Sum outside vectors and subtract inside vectors [S1, unofficial].
     * Normalize the result [S1, unofficial].
     * Rotate the Geo-Dome around a random axis with random magnitude to remove artifacts caused by limited vertex count [S1, unofficial].

4. **Brush-Stroke Noise Generation:**
   * Normalize the surface point $P$ to get $h(p) = \text{normalize}(P(wp))$ [S1, unofficial].
   * Compute noise value $g(p)$ along the brush-stroke direction $\vec{v}$ [S1, unofficial]:
     $$g(p) = \frac{1}{N} \sum_{i=0}^{N} h(p_i)$$
     Where $P()$ is the Perlin noise function, $w$ is the frequency, $p$ is the surface point, $p_i$ are sample positions along $\vec{v}$, and $N$ is the number of samples [S1, unofficial].

5. **Opacity Calculation:**
   Compute opacity $\alpha$ based on the desired structure [S1, unofficial]:
   * **Solid Internal Structure:**
     $$\alpha = g(p) + f(p)$$
   * **Empty Inside:**
     $$\alpha = g(p) + |f(p) - a|$$
     Where $f(p)$ normalizes the SDF between 0 and 1, and $a$ is an arbitrary real number changing the thickness of the painted area [S1, unofficial].

6. **Surface Point Estimation:**
   * Estimate the painted object surface point $\tilde{p}$ by determining if the computed opacity $\alpha$ is larger than a given threshold [S1, unofficial].
   * Alternatively, the boundary is estimated by adding the voxel density to the value of Perlin noise applied with LIC (Line Integral Convolution) to create a new value, and checking if this new value is within the defined threshold parameters [S1, unofficial].

7. **Illumination and Shading:**
   * Collect color information $C(\tilde{p})$ from the volume datasets at the surface point [S1, unofficial].
   * Apply Phong illumination model [S1, unofficial]:
     $$I = k_a C(\tilde{p}) + \sum_{i=1}^{n} [k_d C(\tilde{p})(\vec{N} \cdot \vec{L}_i) + k_s O_s (\vec{R}_i \cdot \vec{V}_n)]$$
     Where $C()$ collects color, $I$ is illumination color, $k_a, k_d, k_s$ are ambient, diffuse, and specular coefficients, $\vec{N}$ is the normal, $\vec{L}_i$ are light vectors, $O_s$ is specular intensity, $\vec{R}_i$ are reflection vectors, and $\vec{V}_n$ is the view vector [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def volume_painting(camera_rays, volume_dataset, texture_map, params):
    """
    Renders the volume painting image.
    Args:
        camera_rays: List of (origin, direction) tuples.
        volume_dataset: 3D array of voxel dicts {'sdf': float, 'color': tuple, 'direction': tuple}.
        texture_map: 2D array of {'direction': tuple, 'color': tuple}.
        params: Dict with w, tau, a, N_samples, opacity_threshold, ka, kd, ks.
    Returns:
        List of pixel colors.
    """
    image = []
    grid_size = params['grid_size']
    
    for origin, direction in camera_rays:
        # 1. Volume Ray Casting with Bisection
        # Find initial exterior (SDF > 0) and interior (SDF < 0) points along the ray
        t_ext, t_int = 0.0, 1.0
        step = 1.0 / grid_size
        t = 0.0
        found_boundary = False
        while t <= 1.0:
            p = [origin[i] + direction[i] * t for i in range(3)]
            sdf = volume_dataset[world_to_voxel(p, grid_size)]['sdf']
            if sdf > 0:
                t_ext = t
            elif sdf < 0 and t_ext > 0:
                t_int = t
                found_boundary = True
                break
            t += step
            
        if not found_boundary:
            image.append([0.0, 0.0, 0.0])
            continue
            
        # Bisection to find precise boundary
        while abs(t_ext - t_int) > params['tau']:
            t_mid = (t_ext + t_int) / 2
            p_mid = [origin[i] + direction[i] * t_mid for i in range(3)]
            sdf_mid = volume_dataset[world_to_voxel(p_mid, grid_size)]['sdf']
            if sdf_mid > 0:
                t_ext = t_mid
            else:
                t_int = t_mid
        t_surface = (t_ext + t_int) / 2
        
        # Get surface point P
        P = [origin[i] + direction[i] * t_surface for i in range(3)]
        
        # 2. Gradient Estimation (Central Difference)
        coords = world_to_voxel(P, grid_size)
        N = [
            volume_dataset[coords[0]-1, coords[1], coords[2]]['sdf'] - volume_dataset[coords[0]+1, coords[1], coords[2]]['sdf'],
            volume_dataset[coords[0], coords[1]-1, coords[2]]['sdf'] - volume_dataset[coords[0], coords[1]+1, coords[2]]['sdf'],
            volume_dataset[coords[0], coords[1], coords[2]-1]['sdf'] - volume_dataset[coords[0], coords[1], coords[2]+1]['sdf']
        ]
        
        # 3. Brush-Stroke Noise Generation
        # h(p) = normalize(P(wp)) [S1, unofficial]
        h_p = normalize(perlin_noise(params['w'] * P))
        v = texture_map[world_to_voxel(P, grid_size)]['direction']
        noise_samples = []
        for i in range(params['N_samples']):
            p_i = [P[j] + v[j] * i for j in range(3)]
            noise_samples.append(normalize(perlin_noise(params['w'] * p_i)))
        g_p = sum(noise_samples) / len(noise_samples)
        
        # 4. Opacity Calculation
        f_p = normalize_sdf(volume_dataset, P, grid_size)
        alpha = g_p + f_p  # Solid internal structure [S1, unofficial]
        
        # 5. Surface Point Estimation & Boundary Check
        # Check if new value (voxel density + Perlin noise with LIC) is within threshold [S1, unofficial]
        new_value = f_p + g_p
        if new_value > params['opacity_threshold']:
            # 6. Illumination and Shading
            color = texture_map[world_to_voxel(P, grid_size)]['color']
            # Phong illumination [G]
            light_dir = [0.0, 1.0, 0.0]
            diffuse = params['kd'] * max(0.0, sum(n * l for n, l in zip(N, light_dir)))
            specular = params['ks'] * max(0.0, sum(n * l for n, l in zip(N, [0.0, 0.0, 1.0])))
            I = [c * (params['ka'] + diffuse + specular) for c in color]
            image.append(I)
        else:
            image.append([0.0, 0.0, 0.0])

def world_to_voxel(p, grid_size):
    return (int(p[0] * grid_size), int(p[1] * grid_size), int(p[2] * grid_size))

def normalize(v):
    mag = sum(x*x for x in v) ** 0.5
    return [x / mag if mag > 0 else 0.0 for x in v]

def normalize_sdf(volume_dataset, p, grid_size):
    sdf = volume_dataset[world_to_voxel(p, grid_size)]['sdf']
    return max(0.0, min(1.0, (sdf + 1.0) / 2.0))

def perlin_noise(p):
    # Standard Perlin noise implementation [G]
    return (math.sin(p[0]) + math.sin(p[1]) + math.sin(p[2])) / 3.0
```

### Edge Cases and Pitfalls
* **Memory Limitations:** Voxel array sizes are limited by physical memory. Larger sizes improve quality but increase processing time and memory usage significantly [S1, unofficial].
* **Geo-Dome Artifacts:** The Geo-Dome method may produce artifacts due to limited vertex count; rotating the Geo-Dome randomly helps mitigate this [S1, unofficial].
* **Derivative Existence:** The Central Difference method fails if the derivative of voxel densities does not exist; the Geo-Dome method is required in such cases [S1, unofficial].
* **Threshold Sensitivity:** The choice of threshold parameters for boundary detection and opacity significantly affects the visual result [S1, unofficial].

## Subtopics

### Volume Illustration
Focuses on illustrative styles using geometric features and edge detection, often without user-defined directional textures [G]. Choose when a more automatic, geometry-driven illustrative style is desired [G]. [Link](810-volume-illustration.md)

### Illustrative Rendering
A broader category of NPR rendering that may apply to surfaces or volumes, often using fixed artistic filters [G]. Choose when the specific brush-stroke control via texture maps is not required [G]. [Link](14479-illustrative-rendering.md)

### Illustrative Style Selection and Attribute Tuning
Methods for automatically selecting and tuning NPR parameters [G]. Choose when manual adjustment of brush-stroke parameters is impractical [G]. [Link](19705-illustrative-style-selection-and-attribute-tuning.md)

## Operating characteristics
* **Time Complexity:** Depends on the number of rays, voxel array size, and the cost of the bisection search and noise generation. Larger voxel sizes increase processing time [S1, unofficial].
* **Memory Complexity:** Proportional to the voxel array size ($30^3$ to $50^3$ or larger), storing SDF, color, and direction for each voxel [S1, unofficial].
* **Strengths:** Allows intuitive user control over brush-stroke direction via texture maps; produces artistic, painterly effects; can be animated by simulating vector fields [S1, unofficial].
* **Limitations:** High memory usage for large volumes; requires preprocessing (voxelization); quality is limited by voxel resolution and physical memory [S1, unofficial].
* **When to Use:** When the goal is to create artistic, non-photorealistic visualizations with explicit control over brush-stroke direction and width [S1, unofficial].

## Background
Volume Painting is a technique developed to simulate brush-strokes in 3D space using volumetric rendering and vector fields [S1, unofficial]. It distinguishes itself from earlier work like that of Ebert and Rheingans by focusing on artistic brush-strokes controlled by user-defined directional texture maps [S1, unofficial]. The method was implemented in C++ and tested on implicit objects and triangular meshes [S1, unofficial]. It is part of the broader field of Illustrative and Non-Photorealistic Rendering Styles [S1, unofficial].

## Sources
[S1] Volume painting: incorporating volumetric rendering with line ..., http://oaktrust.library.tamu.edu/handle/1969.1/2642, fetched 2026-10-27 (unofficial)
