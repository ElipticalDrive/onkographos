# SDF Phong Lighting

Also called: SDF Directional Lighting, TextMeshPro Lighting

## Overview
SDF Phong Lighting applies directional diffuse and specular lighting to Signed Distance Field (SDF) text or volume data by estimating surface normals from the SDF gradient and accumulating Phong reflection terms [S1, unofficial]. It relies strictly on the gradient for the normal vector and a standard dot-product diffuse/specular model [S1, unofficial].

## How it works
**Inputs:**
- `n`: Surface normal vector, estimated from the SDF gradient (normalized) [S1, unofficial].
- `l`: Light direction vector, derived from `_LightAngle` [S1, unofficial].
- `col`: Base color of the surface [S1, unofficial].
- Parameters: `_LightAngle`, `_SpecularColor`, `_SpecularPower`, `_Reflectivity`, `_Diffuse`, `_Ambient` [S1, unofficial].

**Outputs:**
- `final_color`: The lit color of the fragment [S1, unofficial].

**Data Structures:**
- The method operates on standard scalar and vector types (`float`, `float3`, `float4`) [S1, unofficial].

**Steps:**
1. Compute light direction `l` from `_LightAngle` [S1, unofficial].
2. Compute specular: `spec = pow(max(0, dot(n, l)), _Reflectivity)` [S1, unofficial].
3. Scale specular by `_SpecularColor` and `_SpecularPower` [S1, unofficial].
4. Compute diffuse: `col *= 1 - (dot(n, l) * _Diffuse)` [S1, unofficial].
5. Compute ambient: `col *= lerp(_Ambient, 1, n.z*n.z)` [S1, unofficial].
6. Add specular to base color [S1, unofficial].

**Formulas:**
- Specular: $spec = \text{pow}(\max(0, n \cdot l), \text{Reflectivity})$ [S1, unofficial].
- Diffuse: $col_{diff} = 1 - (n \cdot l) \times \text{Diffuse}$ [S1, unofficial].
- Ambient: $col_{amb} = \text{lerp}(\text{Ambient}, 1, n_z^2)$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sdf_phong_lighting(n: Vec3, l: Vec3, col: Vec3,
                       specular_color: Vec3,
                       specular_power: float,
                       reflectivity: float,
                       diffuse: float,
                       ambient: float) -> Vec3:
    # Light direction l is derived from _LightAngle [S1, unofficial].
    dot_nl = dot(n, l)
    spec = pow(max(0.0, dot_nl), reflectivity)
    specular_term = specular_color * spec * specular_power
    col = col * (1.0 - dot_nl * diffuse)
    n_z_sq = n.z * n.z
    ambient_factor = ambient + (1.0 - ambient) * n_z_sq
    col = col * ambient_factor
    final_color = col + specular_term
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
- The diffuse formula $1 - (n \cdot l) \times \text{Diffuse}$ can produce values $> 1$ if $n \cdot l$ is negative, potentially brightening back-facing surfaces [S1, unofficial].
- The ambient term depends on $n_z^2$, making the lighting direction-dependent if the normal is in world space [S1, unofficial].

## Subtopics

### SDF Glow Effect
Adds a colored glow around the text by computing a falloff function based on the signed distance and applying it to a glow color [S1, unofficial]. It is applied by adding the glow color to the face color: `faceColor.rgb += glowColor.rgb * glowColor.a` [S1, unofficial]. Parameters include `_GlowColor` (default 0,1,0,0.5), `_GlowOffset` (default 0), `_GlowInner` (default 0.05), `_GlowOuter` (default 0.05), and `_GlowPower` (default 0.75) [S1, unofficial]. The implementation of `GetGlowColor(sd, scale)` is not provided in the source snippet [S1, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
- Time: $O(1)$ per fragment, as it involves a fixed number of arithmetic operations [S1, unofficial].
- Memory: $O(1)$, requiring only scalar registers for the calculation [S1, unofficial].

**Measured Performance:**
- Not given in the sources.

**Scaling:**
- Not given in the sources.

**Strengths and Limitations:**
- Not given in the sources.

**When to Use:**
- Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] andersblomqvist/unity-nanovdb-renderer, https://github.com/andersblomqvist/unity-nanovdb-renderer, fetched 2026-10-27 (unofficial)
