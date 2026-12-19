# Deformation Texture

Also called: Hardware-Accelerated Deformation via Texture Interpolation, Sampled Deformation Function

## Overview
Deformation Texture is a technique for evaluating complex, non-linear volumetric deformation functions in fragment shaders by encoding the inverse deformation mapping into a 3D texture [S2]. It solves the problem of inverse parameterization, where the forward deformation function $D(\mathbf{u})$ maps unit volume coordinates $\mathbf{u}$ to world coordinates $\mathbf{p}$, but the rendering pipeline requires the inverse $\mathbf{u} = D^{-1}(\mathbf{p})$ to sample the volume data [S1, S2]. Unlike direct shader evaluation, which is limited by computational complexity, this method offloads the deformation logic to hardware texture interpolation, allowing efficient handling of infinite-detail functions like Hierarchical B-Splines and Thin-Plate Splines [S2]. It sets itself apart from simpler shader-based deformations (e.g., bends/twists) by trading memory bandwidth for computational simplicity, making it suitable for functions that are too expensive to evaluate per-fragment [S2].

## How it works
The method relies on precomputing a sampled representation of the inverse deformation function and storing it in a 3D texture [S2]. During rendering, the fragment shader samples this texture to retrieve the deformed coordinate, relying on the graphics hardware's trilinear interpolation to construct a piecewise-linear approximation of the continuous deformation [S2].

### Inputs and Outputs
*   **Input:** The forward deformation function $D: \mathbb{R}^3 \to \mathbb{R}^3$, which maps unit volume coordinates $\mathbf{u}$ to world coordinates $\mathbf{p}$ [S2]. The world-space bounding box of the deformed volume [S2]. The undeformed volume data $V$ [S2].
*   **Output:** A 3D deformation texture containing samples of the inverse deformation function $D^{-1}(\mathbf{p})$ [S2].

### Data Structures
*   **Deformation Texture:** A 3D texture of resolution $N \times N \times N$ [S2].
    *   **Layout:** Each texel stores a 3D vector $\mathbf{u} = (u, v, w)$ representing the unit coordinate corresponding to the world position defined by the texel's spatial location [S2].
    *   **Coordinate System:** The texture coordinates $\mathbf{t} = (s, t, r)$ range from $[0, 1]^3$ [S2]. The world position $\mathbf{p}$ corresponding to a texture coordinate is determined by the bounding box of the deformed volume [S2]. Specifically, if the deformed volume occupies a bounding box $\mathbf{B}_{min}$ to $\mathbf{B}_{max}$ in world space, a texture coordinate $\mathbf{t}$ maps to world position:
        $$ \mathbf{p} = \mathbf{B}_{min} + \mathbf{t} \cdot (\mathbf{B}_{max} - \mathbf{B}_{min}) $$
    *   **Data Type:** Typically `vec3` or `float3`, storing the inverse mapping values [S2].

### Steps
1.  **Define Lattice Grid:** Determine the resolution $N$ of the 3D grid. The resolution must be sufficient to approximate the continuous deformation [S1]. A baseline guideline from the Nyquist theorem suggests two lattice sections per pixel, but practical resolution depends on the curvature of the deformation, pixel coverage, and fire length [S1]. Typical resolutions range from a single section to several hundred sections [S1].
2.  **Evaluate Inverse Deformation (CPU):** Prior to rendering, evaluate the inverse deformation function on the CPU for all points on a regular 3D grid within the bounding box [S2]. If the inverse function $D^{-1}(\mathbf{p})$ is available analytically or efficiently, compute $\mathbf{u}_i = D^{-1}(\mathbf{p}_i)$ [S2]. If only the forward function $D(\mathbf{u})$ is available, compute $\mathbf{u}_i$ using scattered data interpolation to approximate the inverse [S2].
3.  **Store in Texture:** Populate the 3D texture with the computed $\mathbf{u}_i$ values at the corresponding texture coordinates derived from $\mathbf{p}_i$'s position within the bounding box [S2].
4.  **Fragment Shader Evaluation:** For each fragment, calculate the world position $\mathbf{p}$ of the ray intersection or volume sample [S2]. Map $\mathbf{p}$ to texture coordinates $\mathbf{t}$ within the deformation texture's bounding box [S2]. Perform a single 3D texture lookup: $\mathbf{u}_{sampled} = \text{tex3D}(DeformationTexture, \mathbf{t})$ [S2]. The hardware's trilinear interpolation provides a piecewise-linear approximation of $D^{-1}(\mathbf{p})$, yielding $\mathbf{u}_{sampled}$ [S2].
5.  **Volume Sampling:** Use $\mathbf{u}_{sampled}$ to sample the original volume data $V(\mathbf{u}_{sampled})$ [S2].

### Formulas
*   **World to Texture Mapping:**
    $$ \mathbf{t} = \frac{\mathbf{p} - \mathbf{B}_{min}}{\mathbf{B}_{max} - \mathbf{B}_{min}} $$
    Where $\mathbf{p}$ is the world position, and $\mathbf{B}_{min}, \mathbf{B}_{max}$ are the min/max bounds of the deformed volume in world space [S2].
*   **Inverse Deformation Approximation:**
    $$ \mathbf{u} \approx \text{tex3D}(T_{def}, \mathbf{t}) $$
    Where $T_{def}$ is the deformation texture [S2].
*   **Gradient Computation (On-the-fly):**
    Because the gradient depends on the deformation, it cannot be precomputed and is instead computed in the fragment shader using forward finite differences on the deformed coordinates [S2].

### Parameters
*   **Lattice Resolution ($N$):** The dimension of the 3D texture. Ranges from a single section to several hundred sections [S1]. Higher resolution reduces artifacts but increases memory usage and precomputation time [S2].
*   **Bounding Box:** The world-space extent of the deformed volume. Must be accurately computed to ensure texture coordinates map correctly [S2].

### Edge Cases and Pitfalls
*   **Discontinuities:** Current graphics hardware only supports linear interpolation, creating discontinuities in the first derivative of the curve on the borders of each lattice section [S1]. Refining the lattice resolution approximates the continuous deformation to an arbitrary degree of accuracy [S1].
*   **Smoothness Loss:** Piecewise linear approximation may fail to capture desired smoothness or high frequencies, requiring large numbers of samples [S2].
*   **Performance:** Fragment programs often become texture-lookup bound [S2]. The entire table must be evaluated densely on the CPU prior to rendering, which may be expensive [S2].
*   **Inverse Computation:** If only the forward deformation function is available, scattered data interpolation on the CPU is required, adding complexity and potential error [S2].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def intersect_ray_bbox(origin, direction, bbox_min, bbox_max):
    """Returns (t_min, t_max) where ray intersects bounding box, or None if no intersection."""
    t_min = -math.inf
    t_max = math.inf
    for i in range(3):
        if direction[i] == 0:
            if origin[i] < bbox_min[i] or origin[i] > bbox_max[i]:
                return None
        else:
            t1 = (bbox_min[i] - origin[i]) / direction[i]
            t2 = (bbox_max[i] - origin[i]) / direction[i]
            t_min = max(t_min, min(t1, t2))
            t_max = min(t_max, max(t1, t2))
    if t_min > t_max:
        return None
    return t_min, t_max

def sample_deformation_texture(texture, t):
    """Simulates hardware trilinear sampling of the deformation texture."""
    # Clamp to [0, 1] to handle boundary cases
    t = [max(0.0, min(1.0, coord)) for coord in t]
    # Return precomputed inverse deformation value at t
    return texture.sample(t)

def sample_volume(volume, u):
    """Returns density/value at unit coordinate u."""
    return volume.sample(u)

def render_volume(ray_origin, ray_direction, deformation_texture, volume_data, bbox_min, bbox_max, steps):
    """Front-to-back volume rendering using a deformation texture."""
    bounds = intersect_ray_bbox(ray_origin, ray_direction, bbox_min, bbox_max)
    if bounds is None:
        return [0.0, 0.0, 0.0], 1.0
    
    t_min, t_max = bounds
    step_size = (t_max - t_min) / steps
    color = [0.0, 0.0, 0.0]
    transmittance = 1.0
    t = t_min
    
    for _ in range(steps):
        # World position
        p = [ray_origin[i] + t * ray_direction[i] for i in range(3)]
        
        # Map to texture coordinates
        t_tex = [(p[i] - bbox_min[i]) / (bbox_max[i] - bbox_min[i]) for i in range(3)]
        
        # Retrieve deformed unit coordinate via deformation texture
        u = sample_deformation_texture(deformation_texture, t_tex)
        
        # Sample volume density at deformed coordinate
        density = sample_volume(volume_data, u)
        
        # Front-to-back accumulation
        alpha = 1.0 - math.exp(-density * step_size)
        color = [color[i] + transmittance * alpha for i in range(3)]
        transmittance *= (1.0 - alpha)
        
        t += step_size
        
    return color, transmittance
```

## Subtopics

### [Inverse Deformation Texture](18830-inverse-deformation-texture.md)
Inverse Parameterization (also known as Inverse Deformation Texture) is a technique used when forward free-form volumetric deformation is impossible to solve analytically or efficiently in real-time. It constructs a lattice grid around the deformed volume in world space and associates each lattice point with texture coordinates in the unit fire volume, allowing efficient evaluation of the deformation via implicit interpolation in fragment shaders. It sets itself apart from forward deformation methods by avoiding the need to invert the deformation function at runtime, which is computationally prohibitive for infinite-detail volumes.

## Operating characteristics
*   **Time Complexity:** Precomputation is $O(N^3)$, where $N$ is the lattice resolution, performed on the CPU [S2]. Fragment shader evaluation is $O(1)$ per sample, requiring only a single 3D texture lookup [S2].
*   **Memory Complexity:** $O(N^3)$ for the deformation texture [S2]. Not given in the sources.
*   **Performance:** On circa 2005 hardware (NVIDIA GeForce 6800GT), fragment programs often become texture-lookup bound [S2]. Simple deformations (bends, twists) are better performed directly in shaders due to lower overhead [S2]. Deformation textures are beneficial for complex functions like Hierarchical B-Splines and Thin-Plate Splines [S2].
*   **Strengths:** Decouples deformation complexity from fragment shader complexity; allows use of infinite-detail deformation functions; hardware-accelerated interpolation [S2].
*   **Limitations:** Piecewise linear approximation may introduce artifacts; requires dense precomputation; texture lookup bound; discontinuities in derivatives at lattice boundaries [S1, S2].
*   **When to Use:** When the deformation function is too complex for real-time shader evaluation (e.g., Thin-Plate Splines) and the inverse can be precomputed or approximated efficiently [S2].
*   **When Not to Use:** For simple deformations (bends, twists) where direct shader evaluation is faster and more accurate [S2].

## Background
The Deformation Texture method was introduced in the context of real-time procedural volumetric fire and interactive volume visualization [S1, S2]. It addresses the challenge of applying complex, non-linear deformations to volume data in real-time graphics [S1, S2]. The concept of storing a sampled representation of a function in a 3D texture was suggested in [RSSSG01] [S2]. The method was notably used in the movie "Shrek" for volumetric fire simulation, employing a curve-based volumetric free-form deformation model [S1]. The approach was further refined and applied to interactive visualization in the EuroVis 2006 paper [S2].

## Sources
[S1] Real-time procedural volumetric fire, https://doi.org/10.1145/1230100.1230131, fetched 2026-11-05
[S2] Integrating Dynamic Deformations into Interactive Volume Visualization, https://doi.org/10.2312/vissym.eurovis06.219-226, fetched 2026-10-31
