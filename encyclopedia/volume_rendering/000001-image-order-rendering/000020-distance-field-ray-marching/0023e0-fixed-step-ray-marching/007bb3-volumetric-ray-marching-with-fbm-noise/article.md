# Volumetric Ray Marching with FBM Noise

Also called: FBM Volumetric Ray Marching, Ray Marching with FBM Noise

## Overview
A volumetric rendering technique that uses ray marching to sample a density field defined by Fractional Brownian Motion (FBM) noise, computing light transport and shadows along the ray [S1, unofficial]. It differs from standard fixed-step ray marching by replacing the scalar density field with a procedural noise function, allowing for organic, cloud-like structures without external texture maps [S1, unofficial].

## How it works
**Inputs:**
- Ray origin `pos` (camera position) [S1, unofficial].
- Ray direction `dir` (normalized) [S1, unofficial].
- Time `u_time` for animation [S1, unofficial].
- Texture coordinates `textureCoordinates` for light attenuation calculation [S1, unofficial].

**Outputs:**
- Final color `vec3` [S1, unofficial].

**Data Structures:**
- Constants: `STEPS` (15), `OCTAVES` (6), `ZMAX` (35.0), `CAM_DISTANCE` (35.0), `SHADOW_STEPS` (20), `SHADOW_MAX` (4.0), `OPACITY` (0.4), `SHADOW_STRENGTH` (4.0), `AMBIENT_DENSITY` (3.0), `n_lights` (100) [S1, unofficial].
- Variables: `light_energy` (vec3, init 0), `transmit` (float, init 1.0), `light_sources_sum` (vec3, init 0), `cloud_strength_sum` (vec3, init 0) [S1, unofficial].

**Steps:**

1.  **Initialize Light Sources:**
    Calculate animated light positions using a Rhodonea curve [S1, unofficial]. For each light $i$ from 0 to 99:
    $$ t = u\_time \times 0.3 + \frac{2\pi}{100} i $$
    $$ k = \frac{u\_time}{3} $$
    $$ light\_bulb\_i.xy = (\cos(t \cdot k) \cdot \cos(t), \cos(t \cdot k) \cdot \sin(t)) \times 0.2 + 0.5 $$
    $$ light\_strength\_i = \frac{1.0}{5.0 \times \text{distance}(textureCoordinates, light\_bulb\_i)} $$
    Accumulate `light_sources_sum` and `cloud_strength_sum` using normalized light colors and strengths [S1, unofficial].

2.  **Ray Marching Loop:**
    Calculate step size: $z\_steps = \frac{ZMAX}{STEPS}$ [S1, unofficial].
    Iterate $i$ from 0 to `STEPS` - 1:
    -   If `transmit` < 0.1, break loop [S1, unofficial].
    -   Sample density: $d = \text{map}(pos)$ [S1, unofficial].
    -   If $d > 0.001$:
        -   **Shadow Calculation:**
            Initialize `shadow` = 0.0 [S1, unofficial].
            Calculate shadow step: $shadow\_step = \frac{SHADOW\_MAX}{SHADOW\_STEPS}$ [S1, unofficial].
            Iterate $s$ from 0 to `SHADOW_STEPS` - 1:
            $$ lpos = pos + light\_energy + light\_sources\_sum \times shadow\_step \times (s+1) $$
            $$ shadow += \text{map}(lpos) $$
            Calculate shadow term:
            $$ shadowterm = \exp\left(-shadow \times \frac{SHADOW\_STRENGTH}{SHADOW\_STEPS}\right) $$
        -   **Absorption:**
            $$ linearDensity = \min(1.0, d \times \frac{OPACITY}{STEPS}) $$
            $$ cloudDarkness = shadowterm \times linearDensity \times transmit $$
            $$ light\_energy += cloud\_color \times cloudDarkness $$
        -   **Out-scattering:**
            $$ offset = pos + (0.0, 0.25, 0.0) $$
            $$ col = (0.15, 0.45, 1.1) $$
            $$ light\_energy += col \times \exp(-\text{map}(offset) \times 0.2) \times linearDensity \times transmit \times cloud\_strength\_sum $$
        -   **Ambient Lighting:**
            $$ lpos = pos + (0.0, 0.0, 0.05) $$
            $$ lsample = \text{map}(lpos) $$
            $$ shadow += lsample $$
            $$ light\_energy += ambient\_color \times \exp(-shadow \times AMBIENT\_DENSITY) \times linearDensity \times transmit \times cloud\_strength\_sum $$
        -   **Update Transmittance:**
            $$ transmit *= 1.0 - linearDensity $$
    -   Advance position: $pos += dir \times z\_steps$ [S1, unofficial].

3.  **Final Compositing:**
    $$ sky\_color = \text{mix}((0.3, 0.6, 1.0), (0.05, 0.35, 1.0), 1.0) $$
    $$ result = light\_energy + transmit \times sky\_color $$
    $$ color = result \times 0.4 $$

**FBM Noise Function (`map`):**
1.  Transform position: $p = (pos + (0.2, 0.2, -0.5)) \times 0.2$ [S1, unofficial].
2.  Initialize $f = 0.0$, $gat = 0.0$ [S1, unofficial].
3.  Loop octave from 0 to `OCTAVES` - 1:
    $$ la = 2^{\text{octave}} $$
    $$ ga = 0.5^{\text{octave} + 1} $$
    $$ f += ga \times \text{noise}(la \times p) $$
    $$ gat += ga $$
4.  Return $\min(1.0, \max(0.0, \frac{f}{gat}))$ [S1, unofficial].

**Base Noise Function:**
1.  $p = \lfloor input \rfloor$, $w = input - p$ [S1, unofficial].
2.  $u = w^3 (w (w \times 6.0 - 15.0) + 10.0)$ (Smoothstep) [S1, unofficial].
3.  $n = p.x + 317.0 p.y + 157.0 p.z$ [S1, unofficial].
4.  Compute hashes $a-h$ using `hash1(n + offset)` for offsets corresponding to grid corners [S1, unofficial].
5.  Compute coefficients $k_0 \dots k_7$ from hashes [S1, unofficial].
6.  Return $-1.0 + 2.0 (k_0 + k_1 u.x + k_2 u.y + k_3 u.z + k_4 u.x u.y + k_5 u.y u.z + k_6 u.z u.x + k_7 u.x u.y u.z)$ [S1, unofficial].

**Hash Function:**
$$ \text{hash1}(n) = \text{fract}(n \times 17.0 \times \text{fract}(n \times 0.3183099)) $$

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def hash1(n: float) -> float:
    return math.fmod(n * 17.0 * math.fmod(n * 0.3183099, 1.0), 1.0)

def base_noise(p: tuple) -> float:
    px, py, pz = p
    floor_p = (math.floor(px), math.floor(py), math.floor(pz))
    w = (px - floor_p[0], py - floor_p[1], pz - floor_p[2])
    
    u = (w[0]**3 * (w[0] * (w[0] * 6.0 - 15.0) + 10.0),
         w[1]**3 * (w[1] * (w[1] * 6.0 - 15.0) + 10.0),
         w[2]**3 * (w[2] * (w[2] * 6.0 - 15.0) + 10.0))
         
    n = floor_p[0] + 317.0 * floor_p[1] + 157.0 * floor_p[2]
    
    offsets = [
        (0,0,0), (1,0,0), (0,1,0), (1,1,0),
        (0,0,1), (1,0,1), (0,1,1), (1,1,1)
    ]
    
    hashes = [hash1(n + o[0] + 317.0*o[1] + 157.0*o[2]) for o in offsets]
    
    k0 = hashes[0]
    k1 = hashes[1] - hashes[0]
    k2 = hashes[2] - hashes[0]
    k3 = hashes[4] - hashes[0]
    k4 = hashes[0] - hashes[1] - hashes[2] + hashes[3]
    k5 = hashes[0] - hashes[2] - hashes[4] + hashes[6]
    k6 = hashes[0] - hashes[1] - hashes[4] + hashes[5]
    k7 = hashes[0] - hashes[1] - hashes[2] + hashes[3] - hashes[4] + hashes[5] + hashes[6] - hashes[7]
    
    val = -1.0 + 2.0 * (k0 + k1*u[0] + k2*u[1] + k3*u[2] + 
                         k4*u[0]*u[1] + k5*u[1]*u[2] + k6*u[2]*u[0] + 
                         k7*u[0]*u[1]*u[2])
    return val

def fbm_noise(p: tuple, octaves: int = 6) -> float:
    p = ((p[0] + 0.2) * 0.2, (p[1] + 0.2) * 0.2, (p[2] - 0.5) * 0.2)
    
    f = 0.0
    gat = 0.0
    
    for octave in range(octaves):
        la = 2.0 ** octave
        ga = 0.5 ** (octave + 1)
        scaled_p = (p[0] * la, p[1] * la, p[2] * la)
        f += ga * base_noise(scaled_p)
        gat += ga
        
    result = f / gat
    return max(0.0, min(1.0, result))

def ray_march(pos: tuple, dir: tuple, u_time: float, texture_coords: tuple) -> tuple:
    STEPS = 15
    ZMAX = 35.0
    SHADOW_STEPS = 20
    SHADOW_MAX = 4.0
    OPACITY = 0.4
    SHADOW_STRENGTH = 4.0
    AMBIENT_DENSITY = 3.0
    n_lights = 100
    
    z_steps = ZMAX / STEPS
    inverse_step = 1.0 / STEPS
    shadow_step = SHADOW_MAX / SHADOW_STEPS
    inverse_shadow_step = 1.0 / SHADOW_STEPS
    
    light_energy = (0.0, 0.0, 0.0)
    transmit = 1.0
    
    light_sources_sum = (0.0, 0.0, 0.0)
    cloud_strength_sum = (0.0, 0.0, 0.0)
    
    k = u_time / 3.0
    
    for i in range(n_lights):
        t = u_time * 0.3 + (2.0 * math.pi / n_lights) * i
        light_bulb_x = (math.cos(t * k) * math.cos(t)) * 0.2 + 0.5
        light_bulb_y = (math.cos(t * k) * math.sin(t)) * 0.2 + 0.5
        
        dist = math.sqrt((texture_coords[0] - light_bulb_x)**2 + (texture_coords[1] - light_bulb_y)**2)
        light_strength_i = 1.0 / (5.0 * dist)
        
        light_color_i = (0.3, 0.8, 0.3)
        
        vec = (light_color_i[0] * light_strength_i, light_color_i[1] * light_strength_i, light_color_i[2] * light_strength_i)
        mag = math.sqrt(vec[0]**2 + vec[1]**2 + vec[2]**2)
        if mag > 0:
            vec = (vec[0]/mag, vec[1]/mag, vec[2]/mag)
        else:
            vec = (0,0,0)
            
        light_sources_sum = (light_sources_sum[0] + vec[0], light_sources_sum[1] + vec[1], light_sources_sum[2] + vec[2])
        cloud_strength_sum = (cloud_strength_sum[0] + light_color_i[0] * light_strength_i,
                              cloud_strength_sum[1] + light_color_i[1] * light_strength_i,
                              cloud_strength_sum[2] + light_color_i[2] * light_strength_i)

    cloud_color = (0.3, 0.8, 0.3)
    ambient_color = (0.5, 0.5, 0.5)
    
    for i in range(STEPS):
        if transmit < 0.1:
            break
            
        density = fbm_noise(pos)
        
        if density > 0.001:
            shadow = 0.0
            lpos = (pos[0] + light_energy[0], pos[1] + light_energy[1], pos[2] + light_energy[2])
            
            for s in range(SHADOW_STEPS):
                lpos = (lpos[0] + light_sources_sum[0] * shadow_step,
                        lpos[1] + light_sources_sum[1] * shadow_step,
                        lpos[2] + light_sources_sum[2] * shadow_step)
                shadow += fbm_noise(lpos)
                
            shadowterm = math.exp(-shadow * inverse_shadow_step * SHADOW_STRENGTH)
            
            linearDensity = min(1.0, density * inverse_step * OPACITY)
            
            cloudDarkness = shadowterm * linearDensity * transmit
            light_energy = (light_energy[0] + cloud_color[0] * cloudDarkness,
                            light_energy[1] + cloud_color[1] * cloudDarkness,
                            light_energy[2] + cloud_color[2] * cloudDarkness)
            
            offset = (pos[0], pos[1] + 0.25, pos[2])
            col = (0.15, 0.45, 1.1)
            out_scatter = math.exp(-fbm_noise(offset) * 0.2) * linearDensity * transmit
            light_energy = (light_energy[0] + col[0] * out_scatter * cloud_strength_sum[0],
                            light_energy[1] + col[1] * out_scatter * cloud_strength_sum[1],
                            light_energy[2] + col[2] * out_scatter * cloud_strength_sum[2])
            
            lpos_ambient = (pos[0], pos[1], pos[2] + 0.05)
            lsample = fbm_noise(lpos_ambient)
            shadow += lsample
            
            ambient_term = math.exp(-shadow * AMBIENT_DENSITY) * linearDensity * transmit
            light_energy = (light_energy[0] + ambient_color[0] * ambient_term * cloud_strength_sum[0],
                            light_energy[1] + ambient_color[1] * ambient_term * cloud_strength_sum[1],
                            light_energy[2] + ambient_color[2] * ambient_term * cloud_strength_sum[2])
            
            transmit *= (1.0 - linearDensity)
            
        pos = (pos[0] + dir[0] * z_steps, pos[1] + dir[1] * z_steps, pos[2] + dir[2] * z_steps)
        
    sky_color = (0.05, 0.35, 1.0)
    result = (light_energy[0] + transmit * sky_color[0],
              light_energy[1] + transmit * sky_color[1],
              light_energy[2] + transmit * sky_color[2])
              
    return (result[0] * 0.4, result[1] * 0.4, result[2] * 0.4)
```

## Operating characteristics
-   **Time Complexity:** $O(STEPS \times SHADOW\_STEPS)$ per pixel [G]. With default values, this is $15 \times 20 = 300$ noise evaluations per pixel, plus 100 light source calculations per frame (not per pixel) [S1, unofficial].
-   **Memory Complexity:** $O(1)$ auxiliary memory. The noise function is procedural [G].
-   **Performance:** The method is computationally expensive due to the nested shadow ray loop and the recursive nature of FBM noise (6 octaves) [G]. Measured performance on specific hardware is Not given in the sources.
-   **Strengths:** Produces organic, cloud-like visuals without texture memory. Animation is achieved via time-based light movement and noise evaluation [S1, unofficial].
-   **Limitations:** Fixed step size can lead to aliasing or missed details in thin clouds [G].

## Background
This method originates from a student project for the course TDT4230 at NTNU (Norwegian University of Science and Technology) [S1, unofficial]. It serves as a practical implementation of volumetric ray marching principles, specifically focusing on cloud rendering using procedural noise. The codebase is derived from a minimalistic OpenGL boilerplate and draws inspiration from ShaderToy examples and ShaderBits tutorials [S1, unofficial].

## Sources
[S1] YonkoSalar/Cloud-Volumetric-Ray-Marching, https://github.com/YonkoSalar/Cloud-Volumetric-Ray-Marching, fetched 2026-11-08 (unofficial)
