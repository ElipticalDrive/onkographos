# Light Evaluation for SDF Faces
## Overview
This method applies diffuse, specular, and ambient lighting to a face color based on a surface normal and light direction [S1, unofficial]. It builds on [Custom Shading Models](3660-custom-shading-models.md) [G].
## How it works
**Inputs:**
- `faceColor`: A 4D vector containing base RGB color and an alpha component `a` [S1, unofficial].
- `n`: The surface normal vector [S1, unofficial].
- `_LightAngle`: A scalar parameter defining the light direction via sine and cosine [S1, unofficial].
- `_Diffuse`: A scalar multiplier for the diffuse term [S1, unofficial].
- `_Ambient`: A scalar for the ambient lighting base [S1, unofficial].

**Outputs:**
- `color`: A 4D vector representing the final shaded color with the original alpha [S1, unofficial].

**Data Structures:**
- The normal $\mathbf{n}$ is a 3D vector [S1, unofficial].
- The light direction $\mathbf{l}$ is a normalized 3D vector derived from `_LightAngle` [S1, unofficial].

**Parameters:**
- `_LightAngle`, `_Diffuse`, and `_Ambient` control light direction, diffuse modulation, and ambient intensity respectively [S1, unofficial]. Typical values are not given in the sources.

**Steps and Formulas:**
1. **Normal Adjustment:** Set the Z-component of the normal to its absolute value: $n_z = |n_z|$ [S1, unofficial].
2. **Light Direction Calculation:** Construct and normalize the light direction vector $\mathbf{l}$ from the sine and cosine of `_LightAngle`: $\mathbf{l} = \text{normalize}(\cos(\text{_LightAngle}), \sin(\text{_LightAngle}), 0)$ [S1, unofficial].
3. **Specular & Base Accumulation:** Compute the base color by clamping the RGB components to zero and adding the specular term scaled by the face alpha: $\mathbf{c} = \max(\text{faceColor}.rgb, 0) + \text{GetSpecular}(\mathbf{n}, \mathbf{l}) \times \text{faceColor}.a$ [S1, unofficial].
4. **Diffuse Modulation:** Multiply the accumulated color by the diffuse factor: $\mathbf{c} = \mathbf{c} \times (1 - \mathbf{n} \cdot \mathbf{l} \times \text{_Diffuse})$ [S1, unofficial].
5. **Ambient/Height Modulation:** Multiply the color by a linear interpolation factor based on the squared Z-component of the normal: $\mathbf{c} = \mathbf{c} \times \text{lerp}(\text{_Ambient}, 1, n_z^2)$ [S1, unofficial].
6. **Output Assembly:** Pack the result into a 4D vector: $\text{color} = \text{float4}(\mathbf{c}, \text{faceColor}.a)$ [S1, unofficial].

**Edge Cases and Pitfalls:**
- The `abs(n.z)` operation may flip surface orientation perception if the geometry spans both positive and negative Z orientations [S1, unofficial].
- The specular helper relies on an external implementation; missing view direction parameters may require a fixed or light-centric highlight model [G].
- In the gradient-based variant, division by zero occurs if the gradient magnitude is zero or very small during normalization [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def vec3(x, y, z):
    return [x, y, z]

def vec4(x, y, z, w):
    return [x, y, z, w]

def dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

def length(v):
    return math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)

def normalize(v):
    l = length(v)
    return [v[0]/l, v[1]/l, v[2]/l]

def max_vec3(a, b):
    return [max(a[0], b[0]), max(a[1], b[1]), max(a[2], b[2])]

def lerp(a, b, t):
    return a + (b - a) * t

def GetSpecular(n, l):
    # Standard Blinn-Phong specular calculation [G]
    h = normalize(vec3(l[0] + n[0], l[1] + n[1], l[2] + n[2]))
    return max(0.0, dot(n, h)) ** 32.0

def evaluate_light_for_sdf_faces(face_color, normal, light_angle, diffuse_param, ambient_param):
    # 1. Normal Adjustment
    n = [normal[0], normal[1], normal[2]]
    n[2] = abs(n[2])

    # 2. Light Direction Calculation
    l = normalize(vec3(math.cos(light_angle), math.sin(light_angle), 0.0))

    # 3. Specular & Base Accumulation
    specular_val = GetSpecular(n, l) * face_color[3]
    base_rgb = max_vec3(face_color[:3], [0.0, 0.0, 0.0])
    col = [base_rgb[0] + specular_val, base_rgb[1] + specular_val, base_rgb[2] + specular_val]

    # 4. Diffuse Modulation
    dot_nl = dot(n, l)
    diffuse_factor = 1.0 - (dot_nl * diffuse_param)
    col = [col[0] * diffuse_factor, col[1] * diffuse_factor, col[2] * diffuse_factor]

    # 5. Ambient/Height Modulation
    height_factor = n[2] * n[2]
    ambient_factor = lerp(ambient_param, 1.0, height_factor)
    col = [col[0] * ambient_factor, col[1] * ambient_factor, col[2] * ambient_factor]

    # 6. Output Assembly
    return vec4(col[0], col[1], col[2], face_color[3])
```
## Subtopics

### Gradient-Based Surface Detection with Lighting
This variant integrates surface detection directly into the lighting evaluation loop [S2, unofficial]. It calculates the gradient of the SDF at the current ray position to determine the surface normal dynamically [S2, unofficial].
- **Method:**
  1. Calculate the gradient $\nabla f$ at the current position `currPos` [S2, unofficial].
  2. Compute the magnitude `gradMag = length(gradient)` [S2, unofficial].
  3. If `gradMag > _MinGradient`, normalize the normal: $\mathbf{n} = \nabla f / \text{gradMag}$ [S2, unofficial].
  4. Calculate lighting using `calculateLighting(col.rgb, normal, getLightDirection(-ray.direction), -ray.direction, 0.15)` [S2, unofficial].
  5. Set alpha to 1.0 and break the ray marching loop [S2, unofficial].
- **Parameters:**
  - `_MinGradient`: Specifies the minimum gradient magnitude threshold required to consider a voxel as a surface for lighting calculation [S2, unofficial].
  - `_MinVal`: Defines the minimum density value threshold for surface detection [S2, unofficial].
  - `_MaxVal`: Defines the maximum density value threshold for surface detection [S2, unofficial].
- **Pitfalls:** Division by zero occurs if the gradient magnitude is zero or very small during normalization [S2, unofficial]. The implementation assumes `gradMag > _MinGradient` is checked before normalization [S2, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Strengths:** Provides explicit procedural control over diffuse, specular, and ambient lighting modulation for SDF faces [S1, unofficial]. The gradient-based variant allows dynamic surface detection and normal estimation directly within the rendering loop [S2, unofficial].
- **Limitations:** The specular component relies on an external helper function whose exact implementation varies [S1, unofficial]. The normal adjustment (`abs(n.z)`) may alter surface orientation perception if not intended for the specific geometry [S1, unofficial].
- **When to use:** Suitable for SDF-based rendering where face-specific color and specular intensity modulation are required, or when dynamic gradient-based surface detection is needed during ray marching [S1, S2, unofficial].
## Background
This method originates from the Unity NanoVDB Renderer project, which implements volume rendering using the NVIDIA NanoVDB format [S1, unofficial]. It represents a specific shading pass for "faces" detected within the volume data, likely used for stylized or material-specific rendering where face attributes are stored in the voxel data [S1, unofficial]. The gradient-based variant is associated with the UnityVolumeRendering repository [S2, unofficial].
## Sources
[S1] andersblomqvist/unity-nanovdb-renderer, https://github.com/andersblomqvist/unity-nanovdb-renderer, fetched 2026-10-27 (unofficial)
[S2] GitHub - mlavik1/UnityVolumeRendering: Volume rendering, implemented in ..., https://github.com/mlavik1/UnityVolumeRendering, fetched 2026-10-28 (unofficial)
