# SDF Phong Lighting

Also called: SDF Directional Lighting, TextMeshPro Lighting

## Overview
SDF Phong Lighting applies directional diffuse and specular lighting to Signed Distance Field (SDF) text or volume data by accumulating Phong reflection terms based on estimated surface normals and configurable light angles [S1, unofficial]. It relies strictly on the gradient for the normal vector and a standard dot-product diffuse and specular model [S1, unofficial].

## How it works
**Inputs:**
- `n`: Surface normal vector [S1, unofficial].
- `l`: Light direction vector [S1, unofficial].
- `col`: Base color of the surface [S1, unofficial].
- Parameters: `_LightAngle`, `_SpecularColor`, `_SpecularPower`, `_Reflectivity`, `_Diffuse`, `_Ambient` [S1, unofficial].

**Outputs:**
- `final_color`: The lit color of the fragment [S1, unofficial].

**Data Structures:**
Not given in the sources.

**Steps:**
1. Compute light direction `l` from `_LightAngle` [S1, unofficial].
2. Compute specular term using the dot product of the normal and light direction raised to a reflectivity exponent [S1, unofficial].
3. Scale the specular term by `_SpecularColor` and `_SpecularPower` [S1, unofficial].
4. Compute diffuse factor by subtracting the scaled dot product from one, and multiply the base color by this factor [S1, unofficial].
5. Compute ambient factor using a linear interpolation between `_Ambient` and one based on the squared Z component of the normal, and multiply the color by this factor [S1, unofficial].
6. Add the scaled specular term to the base color [S1, unofficial].

**Formulas:**
- Specular: $spec = \text{pow}(\max(0, n \cdot l), \text{Reflectivity})$ [S1, unofficial].
- Diffuse: $col_{diff} = 1 - (n \cdot l) \times \text{Diffuse}$ [S1, unofficial].
- Ambient: $col_{amb} = \text{lerp}(\text{Ambient}, 1, n_z^2)$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sdf_phong_lighting(n, l, col, specular_color, specular_power, reflectivity, diffuse, ambient):
    # Light direction l is derived from _LightAngle [S1, unofficial].
    dot_nl = n[0] * l[0] + n[1] * l[1] + n[2] * l[2]
    spec = max(0.0, dot_nl) ** reflectivity
    specular_term = (specular_color[0] * spec * specular_power,
                     specular_color[1] * spec * specular_power,
                     specular_color[2] * spec * specular_power)
    diffuse_factor = 1.0 - dot_nl * diffuse
    col = (col[0] * diffuse_factor, col[1] * diffuse_factor, col[2] * diffuse_factor)
    n_z_sq = n[2] * n[2]
    ambient_factor = ambient + (1.0 - ambient) * n_z_sq
    col = (col[0] * ambient_factor, col[1] * ambient_factor, col[2] * ambient_factor)
    final_color = (col[0] + specular_term[0], col[1] + specular_term[1], col[2] + specular_term[2])
    return final_color
```

**Parameters:**
- `_LightAngle` (float, default 3.1416): Light direction in radians [S1, unofficial].
- `_SpecularColor` (Color, default 1,1,1,1): Specular highlight color [S1, unofficial].
- `_SpecularPower` (float, default 2.0): Specular intensity multiplier [S1, unofficial].
- `_Reflectivity` (float, default 10): Specular shininess exponent [S1, unofficial].
- `_Diffuse` (float, default 0.5): Diffuse lighting factor [S1, unofficial].
- `_Ambient` (float, default 0.5): Ambient lighting factor [S1, unofficial].

**Edge Cases and Pitfalls:**
- The diffuse formula $1 - (n \cdot l) \times \text{Diffuse}$ can produce values greater than one if $n \cdot l$ is negative, potentially brightening back-facing surfaces [S1, unofficial].
- The ambient term depends on $n_z^2$, making the lighting direction-dependent if the normal is in world space [S1, unofficial].

## Subtopics

### SDF Glow Effect
Adds a colored glow around the text by computing a falloff function based on the signed distance and applying it to a glow color [S1, unofficial]. It is applied by adding the glow color to the face color: `faceColor.rgb += glowColor.rgb * glowColor.a` [S1, unofficial]. Parameters include `_GlowColor` (default 0,1,0,0.5), `_GlowOffset` (default 0), `_GlowInner` (default 0.05), `_GlowOuter` (default 0.05), and `_GlowPower` (default 0.75) [S1, unofficial]. The implementation of `GetGlowColor(sd, scale)` is not provided in the source snippet [S1, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
Not given in the sources.

**Measured Performance:**
Not given in the sources.

**Scaling:**
Not given in the sources.

**Strengths and Limitations:**
Not given in the sources.

**When to Use:**
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] andersblomqvist/unity-nanovdb-renderer, https://github.com/andersblomqvist/unity-nanovdb-renderer, fetched 2026-10-27 (unofficial)
