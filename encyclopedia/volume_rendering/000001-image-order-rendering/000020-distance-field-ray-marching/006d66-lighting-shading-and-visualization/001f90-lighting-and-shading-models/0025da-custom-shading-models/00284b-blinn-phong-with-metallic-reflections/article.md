# Blinn-Phong with Metallic Reflections

Also called: Neon City Lighting, Wet Asphalt Shader

## Overview
A custom shading model for ray-marched signed distance fields that combines Blinn-Phong diffuse and specular terms with environment reflections weighted by a Schlick-like Fresnel term and emissive contributions [S1, unofficial]. It uses a scalar metalness parameter to interpolate between diffuse and metallic reflectance properties [S1, unofficial].

## How it works
**Inputs:**
- Surface point $\mathbf{p}$ and its normal $\mathbf{n} = \text{calcNormal}(\mathbf{p})$ [S1, unofficial].
- Ray direction $\mathbf{rd}$ (from camera to $\mathbf{p}$, normalized) [S1, unofficial].
- Material properties for point $\mathbf{p}$: albedo (base color), metalness ($m \in [0, 1]$), and emissive color [S1, unofficial].
- Environment sky color function $\text{skyColor}(\mathbf{d})$ [S1, unofficial].

**Outputs:**
- Final surface color `color` [S1, unofficial].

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
3. **Diffuse Calculation:** Compute the diffuse term: $D = \max(\mathbf{n} \cdot \mathbf{l}, 0.0)$ [S1, unofficial].
4. **Shadowing:** Calculate the shadow factor $S$ using a soft shadow algorithm from $\mathbf{p} + \mathbf{n} \cdot 0.03$ towards $\mathbf{l}$ with resolution parameter 12.0 [S1, unofficial].
5. **Apply Shadow:** Modulate diffuse by shadow: $D' = D \cdot S$ [S1, unofficial].
6. **Half Vector:** Calculate the half vector between light and view: $\mathbf{h} = \text{normalize}(\mathbf{l} - \mathbf{rd})$ [S1, unofficial].
7. **Specular Calculation:** Compute the specular term: $\text{spec} = \text{pow}(\max(\mathbf{n} \cdot \mathbf{h}, 0.0), \text{mix}(32.0, 140.0, m)) \cdot S$ [S1, unofficial].
8. **Ambient Occlusion:** Calculate ambient occlusion $AO$ at $\mathbf{p}$ for normal $\mathbf{n}$ [S1, unofficial].
9. **Base Color Accumulation:** Compute the initial color contribution: $\mathbf{C}_{base} = \text{sf.albedo} \cdot (A \cdot AO) + \text{sf.albedo} \cdot \mathbf{l}_{col} \cdot D' + \mathbf{l}_{col} \cdot \text{spec} \cdot \text{mix}(0.4, 2.0, m)$ [S1, unofficial].
10. **Fresnel Term:** Calculate the Fresnel factor: $F = \text{pow}(1.0 - \max(\mathbf{n} \cdot \mathbf{v}, 0.0), 5.0)$ [S1, unofficial].
11. **Reflection:** Calculate the reflected ray direction: $\mathbf{r} = \text{reflect}(\mathbf{rd}, \mathbf{n})$ [S1, unofficial]. Get the sky color: $\mathbf{C}_{sky} = \text{skyColor}(\mathbf{r})$ [S1, unofficial].
12. **Reflection Contribution:** Add the reflected component to the color: $\mathbf{C}_{ref} = \mathbf{C}_{sky} \cdot \text{mix}(0.03, 0.6, m) \cdot (0.25 + 0.75 \cdot F) \cdot AO$ [S1, unofficial].
13. **Final Color:** Combine base, reflection, and emissive: `color` = $\mathbf{C}_{base} + \mathbf{C}_{ref} + \text{sf.emissive}$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def blinn_phong_metallic(p, n, rd, sf, sky_color_func, soft_shadow_func, calc_ao_func):
    l_dir = normalize(vec3(-0.5, 0.8, -0.25))
    l_col = vec3(0.5, 0.65, 1.0)
    ambient = 0.16
    metal = sf.metal
    albedo = sf.albedo
    emissive = sf.emissive
    
    diff = max(dot(n, l_dir), 0.0)
    
    # softShadow implementation not provided in sources [G]
    shadow = soft_shadow_func(p + n * 0.03, l_dir, 12.0)
    diff *= shadow
    
    half_vec = normalize(l_dir - rd)
    spec_power = mix(32.0, 140.0, metal)
    spec_intensity = mix(0.4, 2.0, metal)
    spec = pow(max(dot(n, half_vec), 0.0), spec_power) * shadow
    
    # calcAO implementation not provided in sources [G]
    ao = calc_ao_func(p, n)
    
    color = albedo * (ambient * ao) + albedo * l_col * diff + l_col * spec * spec_intensity
    
    v = -rd
    fresnel = pow(1.0 - max(dot(n, v), 0.0), 5.0)
    
    r = reflect(rd, n)
    sky = sky_color_func(r)
    refl_intensity = mix(0.03, 0.6, metal)
    refl_weight = 0.25 + 0.75 * fresnel
    color += sky * refl_intensity * refl_weight * ao
    
    color += emissive
    return color

def mix(a, b, t):
    return a + t * (b - a)
```

**Edge Cases and Pitfalls:**
- Self-intersection is avoided by offsetting the shadow ray origin by $\mathbf{n} \cdot 0.03$ [S1, unofficial].
- The Fresnel term uses a fixed power of 5.0, which may produce overly sharp or soft reflections depending on the viewing angle and material roughness [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1, unofficial].
- **Memory Complexity:** Not given in the sources [S1, unofficial].
- **Strengths:** Not given in the sources [S1, unofficial].
- **Limitations:** Not given in the sources [S1, unofficial].
- **When to use:** Not given in the sources [S1, unofficial].

## Background
The method originates from an unofficial GitHub repository containing a ray-marched city scene generator [S1, unofficial]. No further historical, developmental, or application details are provided in the sources [S1, unofficial].

## Sources
[S1] PIGJET/neon-raymarcher, https://github.com/PIGJET/neon-raymarcher, fetched 2026-10-27 (unofficial)
