# Noise-based 2D Fire

Also called: 2D Fire Texture Generation, Voronoi-Perlin Fire Noise

## Overview
This method generates a 2D fire texture by multiplying Voronoi and Perlin noise, warping a standard UV coordinate with their product, sampling a Gaussian blob, and applying an orange color gradient [S1, unofficial]. It provides a procedural texture-generation approach for fire visualization [S1, unofficial].

## How it works
**Inputs and Outputs:**
Inputs are a 2D coordinate space $(u, v)$, a Voronoi noise function, a Perlin noise function, a standard UV texture map, a Gaussian blob function, and a color gradient definition [S1, unofficial]. The output is a 2D fire texture with orange coloration [S1, unofficial].

**Data Structures:**
A modified UV vector $(u', v')$ stores the warped coordinates used for sampling [S1, unofficial].

**Numbered Steps:**
1. Multiply the Voronoi noise and Perlin noise values at the input coordinates.
2. Interpolate the noise product with the standard UV texture to produce a modified UV coordinate.
3. Sample a single Gaussian blob using the modified UV coordinate to generate fire-like variations.
4. Apply a color gradient to the sampled result to produce an orange color.

**Formulas:**
The noise product is computed as $N_{prod}(u, v) = N_V(u, v) \times N_P(u, v)$, where $N_V(u, v)$ is the Voronoi noise value and $N_P(u, v)$ is the Perlin noise value [S1, unofficial]. The exact mathematical formula for interpolating $N_{prod}(u, v)$ with the standard UV texture is not given in the sources [S1, unofficial]. The Gaussian blob is evaluated as $G(u', v')$ at the modified coordinates [S1, unofficial]. The final color is computed by passing the blob value through the color gradient function [S1, unofficial].

**Parameters:**
Typical values and specific parameters for noise generation, interpolation scaling, or Gaussian spread are not given in the sources [S1, unofficial].

**Edge Cases and Pitfalls:**
Not given in the sources.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def noise_based_2d_fire(u, v, voronoi_func, perlin_func, uv_texture_func, gaussian_func, gradient_func):
    # Step 1: Multiply Voronoi and Perlin noise textures
    n_prod = voronoi_func(u, v) * perlin_func(u, v)
    
    # Step 2: Interpolate product with standard UV texture to create modified UV
    # Exact interpolation formula is not given in the sources [S1, unofficial]
    u_base, v_base = uv_texture_func(u, v)
    u_prime = u_base
    v_prime = v_base
    
    # Step 3: Sample single Gaussian blob using modified UV
    blob_val = gaussian_func(u_prime, v_prime)
    
    # Step 4: Apply color gradient to give an orange color
    final_color = gradient_func(blob_val)
    return final_color
```

## Subtopics

### [Real-Time Procedural Volumetric Fire](16933-real-time-procedural-volumetric-fire.md)
This variant extends the 2D noise application into a 3D volumetric lattice structure using hardware acceleration and particle simulation. Choose this method when a 3D volume is required and real-time performance is critical.

## Operating characteristics
Time complexity is not given in the sources [S1, unofficial]. Memory complexity is not given in the sources [S1, unofficial]. Measured performance achieved real-time results on an NVIDIA 2060 graphics card [S1, unofficial]. Strengths include the production of organic fire-like variations [S1, unofficial]. Limitations include its restriction to 2D texture generation [S1, unofficial]. Use this method for real-time 2D fire rendering where procedural generation is preferred over simulation [S1, unofficial].

## Background
The method was described in a fire simulation and rendering report [S1, unofficial].

## Sources
[S1] Fire Simulation and Rendering - GitHub Pages, https://cs184-firesim.github.io/final-report/, fetched 2026-10-27 (unofficial)
