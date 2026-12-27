# Perlin-Worley Noise for Cloud Density

Also called: Base Density Noise, Base Density Noise Calculation, Perlin Noise Density Mapping, Perlin-Worley Noise, Procedural 3D Worley and Perlin Noise

## Overview
This method generates the base density field for volumetric clouds by combining Perlin noise (for overall shape and connectedness) with Worley noise (for billowiness and cellular structure) [S4]. It differs from simple Perlin noise approaches by using Worley noise to modulate the Perlin output, creating more realistic, fluffy cloud edges, and from pure Worley approaches by retaining the smooth, connected structures of Perlin noise [S4]. It is implemented as a 3D texture generated on the CPU and sampled on the GPU [S2, S3, unofficial].

## How it works
**Inputs:**
- 3D spatial coordinates $(x, y, z)$ for volume sampling [S1, unofficial][S4].
- Scale/Frequency parameter for spatial frequency control [S1, unofficial][S4].
- Noise seed (optional, for reproducibility) [S5, unofficial].

**Outputs:**
- A single scalar density value $\rho \in [0, 1]$ for each point [S2, unofficial].
- A 3D RGBA texture containing the noise data [S4].

**Data Structures:**
The noise is stored in a 3D RGBA texture [S4]. The layout is defined as follows [S4]:
- **Red (R) Channel:** Stores the `PerlinWorley` base density value [S4].
- **Green (G) Channel:** Stores `Worley1` (lowest frequency Worley fractal) [S4].
- **Blue (B) Channel:** Stores `Worley2` (medium frequency Worley fractal) [S4].
- **Alpha (A) Channel:** Stores `Worley3` (highest frequency Worley fractal) [S4].

Each channel typically uses 8-bit or 32-bit floating-point precision depending on the texture format (e.g., `RGBA32` or `RFloat` for single channel, but here packed into RGBA for multi-channel storage) [S4]. The texture must be tileable [S3, unofficial].

**Steps:**

1. **Generate Perlin Fractal (`PerlinFractal`):** Compute a fractal Brownian motion (FBM) sum of Perlin noise at a low frequency [S4]. This provides the base shape and connectedness [S4].
   $$ \text{PerlinFractal} = \sum_{i=0}^{N} w_i \cdot \text{Perlin}(p \cdot s_i) $$
   Where $p$ is the point, $s_i$ are scales, and $w_i$ are weights (typically decreasing) [G].

2. **Generate Worley Fractals (`Worley1`, `Worley2`, `Worley3`):** Compute three separate FBM sums of Worley noise at increasing frequencies (scales) [S4]. These provide the billowiness and cellular detail [S4].
   $$ \text{Worley}_k = \sum_{j=0}^{M} w'_j \cdot \text{Worley}(p \cdot s'_{k,j}) $$
   Where $k \in \{1, 2, 3\}$ represents the three frequency levels [G].

3. **Compute Perlin-Worley (`PerlinWorley`):** Remap the `PerlinFractal` value using `WorleyFractal` (the lowest frequency Worley, i.e., `Worley1`) to modulate the density [S4]. The formula is [S4]:
   $$ \text{PerlinWorley} = \text{Remap}(\text{PerlinFractal}, 0, 1, \text{WorleyFractal}, 1) $$
   The `Remap` function maps a value from range $[a, b]$ to $[c, d]$:
   $$ \text{Remap}(v, a, b, c, d) = c + \frac{(v - a)(d - c)}{b - a} $$
   This brightens the noise where Worley noise is large, enhancing billowiness [S4].

4. **Compute High-Frequency Worley Sum (`WorleyHighFrequencies`):** Combine the three Worley fractal channels into a single high-frequency detail map using weighted summation [S4]:
   $$ \text{WorleyHighFrequencies} = 0.625 \cdot \text{Worley1} + 0.25 \cdot \text{Worley2} + 0.125 \cdot \text{Worley3} $$
   Lower-frequency Worley noise is weighted higher [S4].

5. **Compute Base Density (`BaseNoise`):** Remap the `PerlinWorley` value using `WorleyHighFrequencies` [S4]. A configurable density offset $\delta$ is added to `PerlinWorley` before remapping [S4]:
   $$ \text{BaseNoise} = \text{Remap}(\text{PerlinWorley} + \delta, \text{WorleyHighFrequencies}, 1, 0, 1) $$
   This ensures the edges of the Perlin-Worley noise gain billowiness from the high-frequency Worley noise [S4].

6. **Texture Storage:** Store `PerlinWorley` in the Red channel, `Worley1` in Green, `Worley2` in Blue, and `Worley3` in Alpha [S4].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def remap(value, in_min, in_max, out_min, out_max):
    """Remaps a value from one range to another."""
    if in_max == in_min:
        return out_min
    return out_min + (value - in_min) * (out_max - out_min) / (in_max - in_min)

def generate_perlin_worley_noise(point, scale, worley_scales, perlin_octaves, worley_octaves):
    """
    Generates the Perlin-Worley base density noise.
    
    Args:
        point: 3D vector (x, y, z)
        scale: Base scale for Perlin noise
        worley_scales: List of 3 scales for Worley noise (increasing frequency)
        perlin_octaves: Number of octaves for Perlin FBM
        worley_octaves: Number of octaves for each Worley FBM
        
    Returns:
        tuple: (PerlinWorley, Worley1, Worley2, Worley3)
    """
    # 1. Generate Perlin Fractal at low frequency
    perlin_fractal = 0.0
    current_scale = scale
    weight = 1.0
    for _ in range(perlin_octaves):
        # [G] Standard Perlin noise evaluation at scaled point
        perlin_fractal += weight * perlin_noise(point * current_scale)
        weight *= 0.5
        current_scale *= 2.0
        
    # 2. Generate Worley Fractals at increasing frequencies
    worley1 = 0.0
    current_scale = worley_scales[0]
    weight = 1.0
    for _ in range(worley_octaves):
        # [G] Standard Worley noise evaluation at scaled point
        worley1 += weight * worley_noise(point * current_scale)
        weight *= 0.5
        current_scale *= 2.0
        
    worley2 = 0.0
    current_scale = worley_scales[1]
    weight = 1.0
    for _ in range(worley_octaves):
        # [G] Standard Worley noise evaluation at scaled point
        worley2 += weight * worley_noise(point * current_scale)
        weight *= 0.5
        current_scale *= 2.0
        
    worley3 = 0.0
    current_scale = worley_scales[2]
    weight = 1.0
    for _ in range(worley_octaves):
        # [G] Standard Worley noise evaluation at scaled point
        worley3 += weight * worley_noise(point * current_scale)
        weight *= 0.5
        current_scale *= 2.0
        
    # 3. Compute PerlinWorley
    perlin_worley = remap(perlin_fractal, 0, 1, worley1, 1)
    
    return perlin_worley, worley1, worley2, worley3

def compute_base_density(perlin_worley, worley1, worley2, worley3, density_offset):
    """
    Computes the final base density from the Perlin-Worley and Worley channels.
    
    Args:
        perlin_worley: The PerlinWorley value
        worley1, worley2, worley3: The three Worley fractal values
        density_offset: Configurable density offset delta
        
    Returns:
        float: BaseNoise value
    """
    # 4. Compute WorleyHighFrequencies
    worley_high_freq = 0.625 * worley1 + 0.25 * worley2 + 0.125 * worley3
    
    # 5. Compute BaseNoise
    base_noise = remap(perlin_worley + density_offset, worley_high_freq, 1, 0, 1)
    
    return base_noise
```

**Parameters:**
- **Scale/Frequency:** Multiplier for input coordinates. Controls spatial frequency [S1, unofficial].
- **Density Offset ($\delta$):** Configurable value added to `PerlinWorley` before final remapping [S4].
- **Texture Size:** Typically 128x128x128 for web applications to balance detail and load time [S3, unofficial]. The 128^3 texture is noted as too small to produce interesting features regardless of sampling frequency [S3, unofficial].
- **Tileable:** The 3D texture must be tileable to allow seamless repetition [S3, unofficial].

**Edge Cases and Pitfalls:**
- **Precision:** Using 8-bit channels limits detail to 256 values. Higher precision formats (e.g., 32-bit float) allow finer resolution but increase memory usage [S4].
- **Texture Size:** Small textures (e.g., 128^3) are too small to produce interesting features regardless of sampling frequency [S3, unofficial].
- **Remap Range:** If `WorleyHighFrequencies` > 1 or `PerlinWorley + delta` > 1, the remap function may produce values outside [0, 1]. Clamping may be necessary [G].
- **Boundary Conditions:** Ensure the noise functions are periodic or tileable to avoid seams in the volume [S3, unofficial].

## Subtopics

### Procedural Cloud Generation via Perlin Noise
Generates a voxel grid of cloud density using 3D Perlin noise, modulated by distance from the grid center to create a fluffy, rounded cloud shape [S5, unofficial]. It uses a cover function based on distance to clamp negative noise values and apply sharpness [S5, unofficial]. Choose this for simple, spherical cloud clusters [S5, unofficial]. Parameters: `seed` (default 188), `density` (default 5), `sharpness` (default 0.5) [S5, unofficial].

### Octave-based Noise Density
A refinement that combines multiple Perlin noise evaluations at different scales (octaves) to produce higher-frequency detail and more defined structures [S1, unofficial]. It sums the outputs of all octave evaluations [S1, unofficial]. Choose this when more detailed, less vague cloud structures are needed compared to single-scale Perlin noise [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources [G].
- **Memory Complexity:** Not given in the sources [G].
- **Performance:** CPU generation is fast; GPU sampling is efficient. Small textures (128^3) load quickly on web platforms [S3, unofficial].
- **Strengths:** Produces realistic, fluffy cloud shapes with connected structures and billowy edges [S4]. Tileable [S3, unofficial].
- **Limitations:** Requires CPU generation and texture upload. Small textures may lack detail [S3, unofficial].
- **When to Use:** For volumetric cloud rendering where realistic density fields are needed [S2, S3, unofficial].

## Background
Originated from techniques used in volumetric cloud rendering, particularly in games and real-time graphics [S2, unofficial][S4]. The Perlin-Worley combination was detailed in tutorials and resources for cloud density generation, such as the Volumetric Clouds Tutorial by Tyler Dodds [S4] and implementations by Klark007 [S2, unofficial].

## Sources
[S1] Volume Rendering Final Project (Longer), https://www.youtube.com/watch?v=j4tECzsy0CE, fetched 2026-10-27 (unofficial)
[S2] Klark007/OpenGL-Cloud-Renderer, https://github.com/Klark007/OpenGL-Cloud-Renderer, fetched 2026-10-27 (unofficial)
[S3] Efficient volumetric clouds - Resources - three.js forum, https://discourse.threejs.org/t/efficient-volumetric-clouds/66067, fetched 2026-10-29 (unofficial)
[S4] Noise Textures, https://github.com/TylerDodds/VolumetricCloudsTutorial/blob/master/Assets/VolumetricCloudsTutorial/CloudDensity/NoiseTextures/NoiseTextures.md, fetched 2026-10-29
[S5] dotcamdev/VolumetricClouds, https://github.com/dotcamdev/VolumetricClouds, fetched 2026-10-26 (unofficial)
