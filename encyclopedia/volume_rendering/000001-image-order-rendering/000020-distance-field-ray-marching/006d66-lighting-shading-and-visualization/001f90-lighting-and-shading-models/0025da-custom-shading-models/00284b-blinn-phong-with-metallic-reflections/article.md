# Blinn-Phong with Metallic Reflections

Also called: Neon City Lighting, Wet Asphalt Shader

## Overview
A custom shading model for ray-marched signed distance fields (SDFs) that extends the standard Blinn-Phong model with environment reflections weighted by a Schlick-like Fresnel term and emissive contributions [S1, unofficial]. It is designed for stylized "neon city" or "wet asphalt" aesthetics where material properties transition between diffuse and metallic based on a scalar metalness parameter [S1, unofficial].

## How it works
**Inputs:**
- Surface point $\mathbf{p}$ and its normal $\mathbf{n}$ (derived from the SDF gradient as per [Custom Shading Models](3660-custom-shading-models.md)) [S1, unofficial].
- Ray direction $\mathbf{rd}$ (from camera to $\mathbf{p}$, normalized) [S1, unofficial].
- Material properties for point $\mathbf{p}$: albedo (base color), metalness ($m \in [0, 1]$), and emissive color [S1, unofficial].
- Environment sky color function $\text{skyColor}(\mathbf{d})$ [S1, unofficial].

**Outputs:**
- Final surface color $\mathbf{C}_{out}$ [S1, unofficial].

**Data Structures:**
- Material struct `sf`:
  - `albedo`: `vec3` (RGB color) [S1, unofficial].
  - `metal`: `float` (0.0 to 1.0) [S1, unofficial].
  - `emissive`: `vec3` (RGB color) [S1, unofficial].

**Parameters:**
- Light direction: $\mathbf{l}_{dir} = \text{normalize}(-0.5, 0.8, -0.25)$ [S1, unofficial].
- Light color: $\mathbf{l}_{col} = (0.5, 0.65, 1.0)$ [S1, unofficial].
- Ambient intensity: $A = 0.16$ [S1, unofficial].
- Specular power range: $p_{spec} \in [32.0, 140.0]$ interpolated by metalness [S1, unofficial].
- Specular intensity range: $i_{spec} \in [0.4, 2.0]$ interpolated by metalness [S1, unofficial].
- Fresnel power: $f_{pow} = 5.0$ [S1, unofficial].
- Reflection intensity range: $i_{ref} \in [0.03, 0.6]$ interpolated by metalness [S1, unofficial].
- Fresnel reflection weight base: $w_{base} = 0.25$ [S1, unofficial].
- Fresnel reflection weight scale: $w_{scale} = 0.75$ [S1, unofficial].
- Shadow resolution/softness parameter: $s_{res} = 12.0$ [S1, unofficial].

**Steps:**
1. **Geometric Setup:** Calculate the normal $\mathbf{n}$ at $\mathbf{p}$ and determine the view direction $\mathbf{v} = -\mathbf{rd}$ [G].
2. **Lighting Direction:** Define the light direction $\mathbf{l} = \mathbf{l}_{dir}$ and light color $\mathbf{l}_{col}$ [S1, unofficial].
3. **Diffuse Calculation:** Compute the diffuse term:
   $$ D = \max(\mathbf{n} \cdot \mathbf{l}, 0.0) $$
4. **Shadowing:** Calculate the shadow factor $S$ using a soft shadow algorithm from $\mathbf{p} + \mathbf{n} \cdot 0.03$ towards $\mathbf{l}$ with resolution parameter 12.0 [S1, unofficial].
5. **Apply Shadow:** Modulate diffuse by shadow: $D' = D \cdot S$ [S1, unofficial].
6. **Half Vector:** Calculate the half vector between light and view:
   $$ \mathbf{h} = \text{normalize}(\mathbf{l} - \mathbf{rd}) $$
7. **Specular Calculation:** Compute the specular term:
   $$ \text{spec} = \text{pow}(\max(\mathbf{n} \cdot \mathbf{h}, 0.0), \text{mix}(32.0, 140.0, m)) \cdot S $$
   where $\text{mix}(a, b, m) = a + m(b - a)$ [S1, unofficial].
8. **Ambient Occlusion:** Calculate ambient occlusion $AO$ at $\mathbf{p}$ for normal $\mathbf{n}$ [S1, unofficial].
9. **Base Color Accumulation:** Compute the initial color contribution:
   $$ \mathbf{C}_{base} = \text{sf.albedo} \cdot (A \cdot AO) + \text{sf.albedo} \cdot \mathbf{l}_{col} \cdot D' + \mathbf{l}_{col} \cdot \text{spec} \cdot \text{mix}(0.4, 2.0, m) $$
   The specular intensity is modulated by metalness [S1, unofficial].
10. **Fresnel Term:** Calculate the Fresnel factor:
    $$ F = \text{pow}(1.0 - \max(\mathbf{n} \cdot \mathbf{v}, 0.0), 5.0) $$
    where $\mathbf{v} = -\mathbf{rd}$ [S1, unofficial].
11. **Reflection:** Calculate the reflected ray direction:
    $$ \mathbf{r} = \text{reflect}(\mathbf{rd}, \mathbf{n}) $$
    Get the sky color: $\mathbf{C}_{sky} = \text{skyColor}(\mathbf{r})$ [S1, unofficial].
12. **Reflection Contribution:** Add the reflected component to the color:
    $$ \mathbf{C}_{ref} = \mathbf{C}_{sky} \cdot \text{mix}(0.03, 0.6, m) \cdot (0.25 + 0.75 \cdot F) \cdot AO $$
    The reflection intensity is modulated by metalness and the Fresnel term [S1, unofficial].
13. **Final Color:** Combine base, reflection, and emissive:
    $$ \mathbf{C}_{out} = \mathbf{C}_{base} + \mathbf{C}_{ref} + \text{sf.emissive} $$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def blinn_phong_metallic(p, n, rd, sf, sky_color_func, soft_shadow_func):
    # 1. Setup
    l_dir = normalize(vec3(-0.5, 0.8, -0.25))
    l_col = vec3(0.5, 0.65, 1.0)
    ambient = 0.16
    metal = sf.metal
    albedo = sf.albedo
    emissive = sf.emissive
    
    # 2. Diffuse
    diff = max(dot(n, l_dir), 0.0)
    
    # 3. Shadow
    # Offset point slightly along normal to avoid self-intersection
    p_offset = p + n * 0.03
    shadow = soft_shadow_func(p_offset, l_dir, 12.0)
    diff *= shadow
    
    # 4. Specular
    half_vec = normalize(l_dir - rd)
    spec_power = mix(32.0, 140.0, metal)
    spec_intensity = mix(0.4, 2.0, metal)
    spec = pow(max(dot(n, half_vec), 0.0), spec_power) * shadow
    
    # 5. Ambient Occlusion
    # AO calculation not specified in sources [G]
    ao = 1.0 # Default to 1.0 if not implemented
    
    # 6. Base Color
    color = albedo * (ambient * ao) + albedo * l_col * diff + l_col * spec * spec_intensity
    
    # 7. Fresnel
    v = -rd
    fresnel = pow(1.0 - max(dot(n, v), 0.0), 5.0)
    
    # 8. Reflection
    r = reflect(rd, n)
    sky = sky_color_func(r)
    refl_intensity = mix(0.03, 0.6, metal)
    refl_weight = 0.25 + 0.75 * fresnel
    color += sky * refl_intensity * refl_weight * ao
    
    # 9. Emissive
    color += emissive
    
    return color
```

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Strengths:** Simple to implement; provides a stylized, high-contrast look suitable for neon/cyberpunk aesthetics; metallic reflections add visual richness without complex microfacet sampling [S1, unofficial].
- **Limitations:** Not physically based; specular highlights are view-independent in shape (only power changes); Fresnel term is a power law approximation, not a true Schlick approximation [S1, unofficial].
- **When to use:** Stylized ray-marched scenes with strong artificial lighting and reflective surfaces (e.g., wet roads, neon signs) [S1, unofficial].

## Background
This model originates from the "neon-raymarcher" project by PIGJET, an unofficial implementation of a ray-marched city scene [S1, unofficial]. It is designed to simulate the look of a neon-lit city with wet asphalt, combining standard Blinn-Phong shading with environment reflections to create a cohesive artistic style [S1, unofficial].

## Sources
[S1] PIGJET/neon-raymarcher, https://github.com/PIGJET/neon-raymarcher, fetched 2026-10-27 (unofficial)
