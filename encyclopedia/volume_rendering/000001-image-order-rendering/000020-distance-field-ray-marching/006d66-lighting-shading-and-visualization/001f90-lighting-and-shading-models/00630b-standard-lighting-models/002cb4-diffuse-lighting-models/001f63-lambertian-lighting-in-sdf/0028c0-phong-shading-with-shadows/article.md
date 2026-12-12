# Phong Shading with Shadows

Also called: BRDF Lighting Model, Improved Lighting Models, Phong Model, Phong Relighting, Phong Shading Model, Phong Shading for Surface Faces, Standard Illumination Model

## Overview
Phong Shading with Shadows calculates the final color of a surface point by combining ambient, diffuse, and specular lighting components using the Phong reflection model, modulated by shadow factors [S5, unofficial]. It supports multiple light types including positional, head, and camera lights, with cone angle, attenuation, and one-sided lighting [S4, unofficial]. Unlike its parent [Lambertian Lighting in SDF](2023-lambertian-lighting-in-sdf.md), which computes only diffuse lighting, this method adds specular highlights and shadowing [S5, unofficial].

## How it works
**Inputs:**
- SDF function $SDF(p)$ returning the distance to the nearest surface from point $p$ [G].
- Camera position $C_{cam}$ and ray direction $rayDir$ for the current pixel [G].
- Light source parameters: position $L_{pos}$ (for positional lights), color $I$, and intensity [S5, S4, unofficial].
- Material properties: ambient coefficient $k_a$, diffuse coefficient $k_d$, specular coefficient $k_s$, and shininess exponent $k_p$ (or $n$) [S5, S3, unofficial].

**Outputs:**
- Final pixel color $C_{final}$.

**Data Structures:**
- `struct material`:
  - `vec3 ka`: Ambient color/intensity.
  - `float kd`: Diffuse reflection coefficient.
  - `float ks`: Specular reflection coefficient.
  - `float kp`: Shininess exponent [S5, unofficial].
- `struct light`:
  - `vec3 c`: Light color.
  - `float intensiv`: Light intensity [S5, unofficial].

**Steps:**

1. **Ray Marching:** Start at camera position $p = C_{cam}$ [G]. Iterate $p \leftarrow p + rayDir \cdot SDF(p)$ until $SDF(p) < \epsilon$ (hit surface) or max steps reached [G]. If hit, compute surface normal $N$.
2. **Surface Normal Recovery:** Compute the gradient of the SDF at the hit point $p$: $\nabla SDF(p)$ [S3, unofficial]. Normalize the gradient to get the normal: $N = \frac{\nabla SDF(p)}{\|\nabla SDF(p)\|}$ [S3, unofficial]. Flip the normal if it faces away from the viewer: if $\text{dot}(N, -rayDir) < 0.0$, then $N = -N$ [S2, unofficial]. Alternatively, invert normal if facing away from view: $normal *= (\text{step}(0.0, \text{dot}(normal, eyeDir)) * 2.0 - 1.0)$ [S6, unofficial].
3. **Light Direction Calculation:** For a positional light at $L_{pos}$: $L = \frac{L_{pos} - p}{\|L_{pos} - p\|}$ [S5, unofficial]. For a directional light, $L$ is constant [G].
4. **Shadow Factor Calculation:** Cast a shadow ray from $p$ towards the light source: $p_{shadow} = p + N \cdot \epsilon$ [G]. March along $L$ with step size $SDF(p_{shadow})$ [G]. If $SDF(p_{shadow}) < \epsilon$ before reaching the light, the point is in shadow [G]. Compute shadow factor $sh$ using either hard or soft shadow trace [S5, unofficial].
5. **Phong Lighting Calculation:**
   - **Diffuse Component:** $C_{diff} = k_d \cdot I \cdot \max(N \cdot L, 0)$ [S5, unofficial].
   - **Specular Component:** Compute reflection vector $R = \text{reflect}(-L, N)$ [S2, S5, unofficial]. Compute view vector $V = \frac{C_{cam} - p}{\|C_{cam} - p\|}$ [S6, unofficial]. Calculate specular intensity: $C_{spec} = k_s \cdot I \cdot \max(R \cdot V, 0)^{k_p}$ [S5, unofficial]. The exponent $k_p$ controls shininess [S5, S3, unofficial].
   - **Ambient Component:** $C_{amb} = k_a$ [S5, unofficial]. Some implementations use $C_{amb} = \text{AMBIENT\_LIGHTING\_FACTOR} \cdot col$ [S6, unofficial].
6. **Final Color:** Combine components and apply shadow: $C_{final} = (C_{amb} + C_{diff} + C_{spec}) \cdot sh$ [S5, unofficial]. Clamp the result to $[0, 1]$ for each color channel [S6, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def phong_shading_with_shadows(sdf, camera_pos, ray_dir, light_pos, light_color, material, max_steps, epsilon=1e-4):
    """
    Calculate Phong shading with shadows for a single ray.
    Standard vector/math operations (vec3, normalize, dot, reflect, max, pow, min) are assumed [G].
    """
    p = camera_pos
    for _ in range(max_steps):
        dist = sdf(p)
        if dist < epsilon:
            break
        p += ray_dir * dist
    else:
        return vec3(0.0, 0.0, 0.0)

    # 1. Compute Normal
    h = epsilon * 10.0
    grad = vec3(
        sdf(p + vec3(h, 0, 0)) - sdf(p - vec3(h, 0, 0)),
        sdf(p + vec3(0, h, 0)) - sdf(p - vec3(0, h, 0)),
        sdf(p + vec3(0, 0, h)) - sdf(p - vec3(0, 0, h))
    ) / (2.0 * h)
    N = normalize(grad)
    if dot(N, -ray_dir) < 0.0:
        N = -N

    # 2. Light & View Directions
    L = normalize(light_pos - p)
    V = normalize(camera_pos - p)

    # 3. Shadow Factor
    shadow_p = p + N * epsilon
    in_shadow = False
    for _ in range(max_steps // 2):
        shadow_dist = sdf(shadow_p)
        if shadow_dist < epsilon:
            in_shadow = True
            break
        shadow_p += L * shadow_dist
    sh = 0.0 if in_shadow else 1.0

    # 4. Phong Components
    ndotl = max(dot(N, L), 0.0)
    C_diff = material['kd'] * ndotl * light_color

    R = reflect(-L, N)
    rdotv = max(dot(R, V), 0.0)
    C_spec = material['ks'] * pow(rdotv, material['kp']) * light_color

    C_amb = material['ka']

    # 5. Final Color
    C_final = (C_amb + C_diff + C_spec) * sh
    return vec3(min(C_final.x, 1.0), min(C_final.y, 1.0), min(C_final.z, 1.0))
```

**Parameters:**
- $k_a$ (ambient): Constant 0.1 [S2, unofficial].
- $k_d$ (diffuse): Diffuse constant in the Phong model [S3, unofficial].
- $k_s$ (specular): Specular constant in the Phong model [S3, unofficial].
- $k_p$ (shininess): Shininess constant in the Phong model. Higher values make the surface smoother and shinier [S3, unofficial]. Typical values include 32.0 [S6, unofficial].
- $\epsilon$: Epsilon for hit detection. Not given in the sources.

**Edge Cases and Pitfalls:**
- **Gradient Noise:** In homogeneous regions, the SDF gradient is noisy or zero, leading to artifacts in the normal [S7].
- **Self-Shadowing:** Incorrect epsilon can cause self-shadowing artifacts [G].
- **Back-Facing Normals:** Failing to flip normals for back-facing surfaces results in incorrect lighting [S2, S6, unofficial].

## Subtopics

### [Lighting Transfer Function](6468-lighting-transfer-function.md)
The Lighting Transfer Function (LTF) is a volume rendering shading technique that replaces scalar lighting coefficients with lookup tables dependent on two scalar values sampled along the gradient direction, allowing users to control lighting specifically for material boundaries. It solves the problem of assigning specific lighting coefficients (ambient, diffuse, specular) to material boundaries and homogeneous regions in a volume, allowing users to control how light interacts with scalar data boundaries independently of opacity. Unlike methods using scalar gradient magnitude alone, this method uses scalar values perpendicular to the boundary (along the gradient) to distinguish material types and boundaries, avoiding the shading of homogeneous material using only scalar gradient magnitude.

### [Differentiable Blinn-Phong Light Estimation](8621-differentiable-blinn-phong-light-estimation.md)
This method solves the inverse problem of estimating the position and intensity of point light sources given an observed image, known scene geometry, and material properties. It formulates light estimation as an optimization problem that minimizes the photometric error between a rendered image and the target image using a differentiable rendering pipeline based on the Blinn-Phong model. It distinguishes itself from sibling methods like [Lighting Transfer Function](6468-lighting-transfer-function.md) and its parent [Phong Shading with Shadows](4356-phong-shading-with-shadows.md) by explicitly modeling 3D point light sources and handling non-distant lighting parallax, whereas alternatives like Spherical Harmonics are limited to low-frequency or distant lighting approximations.

### [Opacity Influenced Inconstant Method](14965-opacity-influenced-inconstant-method.md)
The Opacity Influenced Inconstant Method is a shading technique for 3D holographic pyramid rendering that extends Phong shading by introducing an opacity variable to enhance depth cues and reveal the internal structure of 3D models. It differs from its parent, [Phong Shading with Shadows](4356-phong-shading-with-shadows.md), by modulating diffuse and ambient lighting with opacity to create a transparent, holographic appearance, and by using a specific multi-light configuration to maximize shape perception without casting shadows. Unlike [Lighting Transfer Function](6468-lighting-transfer-function.md) which focuses on energy conservation, this method prioritizes visual depth cues for holographic displays. The method achieves hologram views by dividing the screen into nine segments using `glViewport` in OpenGL to provide four views (right, left, front, back).

### [Lit-Tensor Shading](20963-lit-tensor-shading.md)
Lit-Tensor Shading is a volume rendering technique that illuminates tensor splats to visualize direction and curvature in tensor fields. It adapts the Blinn-Phong lighting model by deriving surface normals from the tensor's principal axes, allowing the shading to reflect the local anisotropy of the data. Unlike Hue-balls which use color coding for deflection, Lit-Tensors use illumination to convey geometric structure.

### Cube Map Dependent Texture Read Shading
An efficient per-pixel surface shading method using cube map dependent texture reads to evaluate the Blinn-Phong model, avoiding the need for per-pixel vector normalization [S7]. It treats an RGB color component (normal or reflection vector) as texture coordinates (s, t, r) for a cube map [S7]. The texel at the intersection of the line through the origin in direction (s, t, r) and the cube face is accessed [S7]. The color value represents incoming diffuse radiance if (s, t, r) is a surface normal, or specular radiance if it is a reflection vector [S7]. Performance cost: Per-pixel cube map evaluation can be up to 3 times slower than evaluating dot products for a limited number of light sources in the fragment shader [S7]. Pitfall: Denormalization artifacts from the original Rezk-Salama approach are avoided by cube map reads [S7]. It differs from standard fragment shader dot products by encoding arbitrary numbers of lights or a full environment map in the cube map, at the cost of performance [S7].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Measured Performance:** Not given in the sources. Cube map dependent texture reads are up to 3 times slower than dot products [S7].
- **Scaling:** Not given in the sources.
- **Strengths:** Provides specular highlights and shadows, enhancing depth perception [S5, unofficial]. Simple to implement [S3, unofficial].
- **Limitations:** Sensitive to SDF gradient noise in homogeneous regions [S7].
- **When to use:** When realistic surface appearance with specular highlights and shadows is required [S5, unofficial].
- **When not to use:** When shading homogeneous regions where gradient-based normals are noisy [S7].

## Background
It is a standard illumination model using the Phong model to calculate diffuse, specular, and ambient lighting [S4, unofficial]. It supports multiple light types including positional, head, and camera lights [S4, unofficial]. Variants like the Lighting Transfer Function and Differentiable Blinn-Phong Light Estimation extend the basic model for specific applications [S1].

## Sources
[S1] Surface and volume rendering in three-dimensional imaging: A comparison, https://doi.org/10.1007/bf03168161, fetched 2026-10-26
[S2] xwghua/clearvolume-plus, https://github.com/xwghua/clearvolume-plus, fetched 2026-10-26 (unofficial)
[S3] omkarchittar/Neural_Surfaces, https://github.com/omkarchittar/Neural_Surfaces, fetched 2026-10-26 (unofficial)
[S4] Cinematic Volume Rendering in Your Web Browser: VolView and VTK.js, https://www.kitware.com/cinematic-volume-rendering/, fetched 2026-10-27 (unofficial)
[S5] trimesh33/sdf, https://github.com/trimesh33/sdf, fetched 2026-10-27 (unofficial)
[S6] GitHub - mlavik1/UnityVolumeRendering: Volume rendering, implemented in ..., https://github.com/mlavik1/UnityVolumeRendering, fetched 2026-10-28 (unofficial)
[S7] Multidimensional Transfer Functions for Interactive Volume ..., https://www.academia.edu/5403340/Multidimensional_Transfer_Functions_for_Interactive_Volume_Rendering, fetched 2026-11-01
