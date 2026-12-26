# Point Light Definition

Also called: Point Light Source Model, PointLight Struct, Spot Light Source Model, Surface Light Source Models

## Overview
A point light is a mathematical model for a light source that emits energy from a single position $\mathbf{x}_S$ with no physical size, radiating equally in all directions with a specified total irradiance $H$ [S2, unofficial]. It defines the source term $S(\mathbf{x}, \hat{\mathbf{n}})$ for light transport in participating media [S2, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
- $\mathbf{x}_S$: The 3D position of the light source [S2, unofficial].
- $H$: The total irradiance (power) emitted by the source [S2, unofficial].
- $\mathbf{x}$: The evaluation point in space [S2, unofficial].
- $\hat{\mathbf{n}}$: The direction vector of emission [S2, unofficial].

**Outputs:**
- $S(\mathbf{x}, \hat{\mathbf{n}})$: The radiance emitted by the source at position $\mathbf{x}$ in direction $\hat{\mathbf{n}}$ [S2, unofficial].

### Data Structures
The implementation requires a data structure to store the light's parameters [S1, unofficial]. Based on the reference implementation, the `PointLight` struct contains the following fields [S1, unofficial]:

| Field Name | Type | Description |
| :--- | :--- | :--- |
| `DiffuseColour` | `Vector3` | RGB color of the diffuse component [S1, unofficial]. |
| `Position` | `Vector3` | 3D coordinates $(x, y, z)$ of the light source [S1, unofficial]. |
| `SpecularColour` | `Vector3` | RGB color of the specular component [S1, unofficial]. |
| `Attenuation` | `float` | Linear attenuation coefficient [S1, unofficial]. |
| `Falloff` | `float` | Exponential falloff exponent [S1, unofficial]. |

The mathematical definition in [S2, unofficial] treats $H$ as a scalar irradiance without color or attenuation parameters. Implementers must map $H$ to the magnitude of the color vectors or treat them separately depending on the shading model [G].

### Mathematical Formulation
The point light is defined by the following equation [S2, unofficial]:

$$S(\mathbf{x}, \hat{\mathbf{n}}) = \frac{H}{4\pi} \delta(\mathbf{x} - \mathbf{x}_S)$$

Where:
- $H$ is the total irradiance [S2, unofficial].
- $\delta(\cdot)$ is the Dirac delta function [G].
- $\mathbf{x}_S$ is the position of the light source [S2, unofficial].

For a **Spot Light**, which emits preferentially in certain directions, the definition extends to [S2, unofficial]:

$$S(\mathbf{x}, \hat{\mathbf{n}}) = \frac{H}{4\pi} \delta(\mathbf{x} - \mathbf{x}_S) F(\hat{\mathbf{n}})$$

Where $F(\hat{\mathbf{n}})$ is a dimensionless angular distribution function normalized such that $\int d\Omega F(\hat{\mathbf{n}}) = 4\pi$ [S2, unofficial].

For a **Conical Spot Light** with no penumbra, the angular function is [S2, unofficial]:

$$F_{cone}(\hat{\mathbf{n}}) = \begin{cases} F_0 & \hat{\mathbf{n}} \cdot \hat{\mathbf{n}}_C > \cos(\theta_C) \\ 0 & \hat{\mathbf{n}} \cdot \hat{\mathbf{n}}_C \leq \cos(\theta_C) \end{cases}$$

Where:
- $\hat{\mathbf{n}}_C$ is the central axis direction of the cone [S2, unofficial].
- $\theta_C$ is the cone half-angle [S2, unofficial].
- $F_0 = 2\pi (1 - \cos(\theta_C))$ is a constant ensuring normalization [S2, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def evaluate_point_light(light, point_pos, normal, view_dir):
    # 1. Calculate vector from light to point
    light_to_point = point_pos - light.Position
    distance_sq = dot(light_to_point, light_to_point)
    distance = sqrt(distance_sq)
    # Guard against division by zero
    if distance < 1e-6:
        distance = 1e-6
        distance_sq = 1e-12
    # 2. Normalize direction
    dir = light_to_point / distance
    # 3. Apply attenuation [G]
    # Attenuation formula not given in sources; using standard quadratic model
    attenuation = 1.0 / (light.Attenuation + light.Falloff * distance_sq)
    # 4. Diffuse component
    n_dot_l = max(dot(normal, dir), 0.0)
    diffuse = light.DiffuseColour * n_dot_l * attenuation
    # 5. Specular component (Blinn-Phong) [G]
    half_vec = normalize(dir + view_dir)
    n_dot_h = max(dot(normal, half_vec), 0.0)
    specular_power = 32.0
    specular = light.SpecularColour * (n_dot_h ** specular_power) * attenuation
    return diffuse + specular
```

### Parameters and Defaults
Default values from the reference implementation [S1, unofficial]:
- **Light 1**: Position $(50, 10, 30)$, Diffuse $(1, 1, 1)$, Specular $(0, 0, 1)$, Attenuation $50$, Falloff $2$ [S1, unofficial].
- **Light 2**: Position $(-10, 10, -10)$, Diffuse $(1, 0, 0)$, Specular $(1, 0, 0)$, Attenuation $20$, Falloff $20$ [S1, unofficial].

### Edge Cases and Pitfalls
- **Singularity at Source**: The Dirac delta $\delta(\mathbf{x} - \mathbf{x}_S)$ is infinite at $\mathbf{x}_S$ [G]. In rasterization or ray tracing, this is handled by checking if the ray originates from the light position or by using the attenuation formula which remains finite [G].
- **Zero Distance**: Division by zero occurs if the evaluation point coincides with the light position. A small epsilon guard is required [G].
- **Spotlight Normalization**: The constant $F_0$ must be calculated correctly to ensure energy conservation. If $\theta_C = 0$, $F_0 = 0$. If $\theta_C = \pi/2$, $F_0 = 2\pi$ [S2, unofficial].

## Operating characteristics
- **Time Complexity**: $O(1)$ per light per surface point [G].
- **Memory Complexity**: $O(1)$ per light [G].
- **Measured performance**: Not given in the sources [G].
- **Scaling**: Not given in the sources [G].
- **Strengths**: Extremely fast to evaluate; no shadow map or volume scattering integration needed for direct illumination calculation itself (shadows are a separate step) [G].
- **Limitations**: Does not represent physical light sources with area, leading to hard shadows and lack of soft shadow penumbra unless approximated [G].
- **When to use**: Real-time rendering, voxel engines, or any scenario where performance is critical and soft shadows from area lights are not required [G].

## Background
The mathematical formulation using the Dirac delta function is described in "Concepts for Volume Rendering" [S2, unofficial]. Practical implementation details, including data structures and default parameters, are found in the MonoGame Voxel Game Engine repository [S1, unofficial].

## Sources
[S1] TerryLyons16/MonoGame_VoxelGameEngine, https://github.com/TerryLyons16/MonoGame_VoxelGameEngine, fetched 2026-10-27 (unofficial)
[S2] Concepts for Volume Rendering, https://jtessen.people.clemson.edu/reports/papers_files/volumerendering.pdf, fetched 2026-10-29 (unofficial)
