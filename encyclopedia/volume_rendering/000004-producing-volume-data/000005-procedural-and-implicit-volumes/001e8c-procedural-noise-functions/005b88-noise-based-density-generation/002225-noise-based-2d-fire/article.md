# Noise-based 2D Fire

Also called: 2D Fire Texture Generation, Voronoi-Perlin Fire Noise

## Overview
This method generates a 2D fire texture by multiplying Voronoi and Perlin noise textures, warping a standard UV coordinate with their product, sampling a Gaussian blob, and applying an orange color gradient [S1, unofficial]. It provides a computationally lightweight alternative to full fluid simulations for real-time fire rendering [S1, unofficial].

## How it works
**Inputs and Outputs:**
The inputs are a 2D coordinate space $(u, v)$ for the texture domain, a Voronoi noise texture, a Perlin noise texture, a standard UV texture map, a Gaussian blob function, and a color gradient definition [S1, unofficial]. The output is a final 2D fire texture with orange coloration [S1, unofficial].

**Data Structures:**
A modified UV vector $(u', v')$ is stored to hold the result of the interpolation step [S1, unofficial]. A final color vector $(R, G, B)$ is stored to represent the rendered pixel [S1, unofficial].

**Numbered Steps:**
1. Multiply Voronoi noise and Perlin noise textures at the input coordinates [S1, unofficial].
2. Interpolate the product of the noises with a standard UV texture to create a modified UV coordinate [S1, unofficial].
3. Sample a single Gaussian blob using the modified UV to create fire-like variations [S1, unofficial].
4. Apply a color gradient to give an orange color to the result [S1, unofficial].

**Formulas:**
The noise product is computed as $N_{prod}(u, v) = N_V(u, v) \times N_P(u, v)$, where $N_V(u, v)$ is the Voronoi noise value and $N_P(u, v)$ is the Perlin noise value [S1, unofficial]. The exact formula for interpolating $N_{prod}(u, v)$ with the standard UV texture is not given in the sources [S1, unofficial]. The Gaussian blob is evaluated as $G(u', v')$ at the modified coordinates [S1, unofficial]. The final color is computed as $C_{final} = C_{grad}(G(u', v'))$, where $C_{grad}$ maps the sampled intensity to orange tones [S1, unofficial].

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
    
    # Step 2: Interpolate product with standard UV texture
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
Time complexity is not given in the sources [S1, unofficial]. Memory complexity is not given in the sources [S1, unofficial]. Measured performance achieved real-time results on an NVIDIA 2060 graphics card [S1, unofficial]. Strengths include low computational cost compared to fluid simulations and the production of organic fire-like variations [S1, unofficial]. Limitations include restriction to 2D texture generation and a lack of physical fluid dynamics accuracy [S1, unofficial]. Use this method for real-time 2D fire rendering where performance is prioritized over physical accuracy [S1, unofficial]. Do not use it for applications requiring 3D volumetric fire or physically accurate fluid simulation [S1, unofficial].

## Background
The method was described in a fire simulation and rendering report [S1, unofficial]. It was developed to balance visual quality and performance for real-time fire rendering by combining procedural noise with simple geometric sampling [S1, unofficial].

## Sources
[S1] Fire Simulation and Rendering - GitHub Pages, https://cs184-firesim.github.io/final-report/, fetched 2026-10-27 (unofficial)
