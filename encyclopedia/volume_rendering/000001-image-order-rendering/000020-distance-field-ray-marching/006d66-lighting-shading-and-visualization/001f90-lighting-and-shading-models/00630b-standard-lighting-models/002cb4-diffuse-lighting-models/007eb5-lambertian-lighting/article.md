# Lambertian Lighting
Also called: Lambertian Reflectance, Lambertian shading

## Overview
Lambertian Lighting calculates diffuse surface illumination by simulating light scattering, where the reflected intensity depends on the surface orientation (normal direction) and the light direction [S1, unofficial]. It is distinguished from its siblings by computing only the cosine-weighted diffuse term without specular or view-dependent components [G].

## How it works
**Inputs:**
*   $\mathbf{n}$: The surface normal vector at the shading point $\mathbf{p}$, normalized to unit length [S1, unofficial].
*   $\mathbf{l}$: The direction vector from the shading point to the light source [S1, unofficial].
*   $\mathbf{c}_{base}$: The base color (albedo) of the surface material [S1, unofficial].
*   $\mathbf{c}_{light}$: The color intensity of the light source [S1, unofficial].

**Outputs:**
*   $\mathbf{c}_{out}$: The final RGB color of the pixel [S1, unofficial].

**Data Structures:**
Not given in the sources.

**Steps:**
1.  Retrieve the light direction $\mathbf{l}$ and light color $\mathbf{c}_{light}$ from the rendering environment [S1, unofficial]. In Unity-based implementations, these are accessed via built-in variables `_WorldSpaceLightPos0.xyz` and `_LightColor0.rgb` [S1, unofficial].
2.  Compute the dot product between the surface normal $\mathbf{n}$ and the light direction $\mathbf{l}$: $d = \mathbf{n} \cdot \mathbf{l}$ [S1, unofficial].
3.  Clamp the dot product to the range $[0, 1]$ to ensure no negative lighting: $NdotL = \max(d, 0)$ [S1, unofficial].
4.  Calculate the final color by multiplying the base color, the light color, and the clamped dot product: $\mathbf{c}_{out}.rgb = \mathbf{c}_{base} \times \mathbf{c}_{light} \times NdotL$ [S1, unofficial].
5.  Set the alpha channel to 1.0 [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Vec3:
    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z
    def __mul__(self, s):
        return Vec3(self.x * s, self.y * s, self.z * s)
    def __rmul__(self, s):
        return self.__mul__(s)
    def __add__(self, other):
        return Vec3(self.x + other.x, self.y + other.y, self.z + other.z)

class Vec4:
    def __init__(self, x, y, z, w):
        self.x, self.y, self.z, self.w = x, y, z, w

def simple_lambert(normal: Vec3, base_color: Vec3, light_color: Vec3, light_dir: Vec3) -> Vec4:
    """
    Computes Lambertian diffuse lighting.
    Args:
        normal: Unit surface normal vector.
        base_color: Surface albedo (RGB).
        light_color: Light source color (RGB).
        light_dir: Direction vector from point to light source.
    Returns:
        Vec4: Final color (RGBA).
    """
    # Step 2 & 3: Compute and clamp dot product
    dot_product = normal.x * light_dir.x + normal.y * light_dir.y + normal.z * light_dir.z
    ndotl = max(dot_product, 0.0)
    
    # Step 4: Multiply components
    final_rgb = base_color * (light_color * ndotl)
    
    # Step 5: Set alpha
    alpha = 1.0
    
    return Vec4(final_rgb.x, final_rgb.y, final_rgb.z, alpha)
```

**Parameters:**
*   `_Color`: The base color of the surface material [S1, unofficial].
*   `_LightColor0.rgb`: The color of the light source [S1, unofficial].
*   `_WorldSpaceLightPos0.xyz`: The direction to the light source [S1, unofficial].

**Edge Cases and Pitfalls:**
Not given in the sources.

## Subtopics

### Lambertian Shading with Entry-Face Normals
A variant designed for voxel-based or grid-based rendering where explicit surface normals are unavailable or approximated by the entry face of the ray march [S2, unofficial]. It uses a fixed key light direction and the normal of the first hit voxel face [S2, unofficial].
*   **Definition:** Computes diffuse lighting using a fixed key light direction and the entry-face normal of the first hit voxel, combined with a base RGB color [S2, unofficial].
*   **Steps:**
    1.  Map the hit face index (0..5) to a unit normal vector: 0=-X, 1=+X, 2=-Y, 3=+Y, 4=-Z, 5=+Z [S2, unofficial].
    2.  Define a fixed key light direction $\mathbf{L} = (-0.4, 0.8, -0.6)$ [S2, unofficial].
    3.  Normalize $\mathbf{L}$ by dividing by its Euclidean length [S2, unofficial].
    4.  Compute the dot product $ndl = \mathbf{n} \cdot \mathbf{L}_{norm}$ [S2, unofficial].
    5.  Clamp to 0.0 if negative: $ndl = \max(0, ndl)$ [S2, unofficial].
    6.  Calculate the shading factor $k = 0.18 + 0.82 \times ndl$ [S2, unofficial].
    7.  Multiply the base RGB color by $k$ and clamp the result to 0..255 for output [S2, unofficial].
*   **Formula:** $k = 0.18 + 0.82 \times \max(0, \mathbf{n} \cdot \mathbf{L})$ and $\mathbf{C}_{out} = k \times \mathbf{C}_{base}$, where $\mathbf{n}$ is the entry-face normal and $\mathbf{L}$ is the normalized light direction $(-0.4, 0.8, -0.6)$ [S2, unofficial].
*   **Parameters:** Ambient factor: 0.18, Diffuse factor: 0.82, Light direction: $(-0.4, 0.8, -0.6)$ [S2, unofficial].

## Operating characteristics
Not given in the sources.

## Background
The Lambertian reflectance model simulates how light behaves on 3D surfaces, where the amount of reflected light depends on the surface orientation and the light direction [S1, unofficial]. It was adapted for volumetric rendering to provide depth cues to arbitrary geometries drawn inside a cube, relying on the surface normal and light direction to simulate 3D shape [S1, unofficial]. The specific implementation details are derived from Unity shader programming contexts [S1, unofficial].

## Sources
[S1] Surface Shading and Volumetric Rendering, http://www.alanzucconi.com/?p=5174, fetched 2026-11-06 (unofficial)
[S2] terminatewithextremeprejudice/brickgrid, https://github.com/terminatewithextremeprejudice/brickgrid, fetched 2026-12-26 (unofficial)
