# Light Format

Also called: Light data structure, Light object fields

## Overview
The Light Format defines the data structure for storing light source parameters in a CUDA-based raymarching engine [S1]. It enables efficient host-to-device memory transfer for local illumination evaluation in participating media [S1].

## How it works
**Inputs and Outputs:**
The method takes a host-side list of light definitions as input [S1]. It outputs a contiguous block of device memory containing `Light` objects [S1].

**Data Structures:**
A `Light` object consists of the following fields [S1]:
1.  **Position**: Homogeneous 3D vector. $w=1$ denotes a point light, and $w=0$ denotes a directional light with $xyz$ as the direction [S1].
2.  **Colour**: Homogeneous 3D vector. $w$ stores the inverse intensity [S1].
3.  **Attenuation**: 3-component vector for constant, linear, and quadratic falloff [S1].
4.  **Hardness**: Linear scalar for shadow softness, with a valid range of $[3, 128]$ [S1].
5.  **Radius**: Linear scalar for the maximum illumination distance [S1].
6.  **ShadowRadius**: Linear scalar for the maximum shadow casting distance [S1].
7.  **Shadows**: Boolean to enable or disable shadow casting [S1].

**Numbered Steps:**
1.  Lights are stored in a vector on the host CPU [S1].
2.  The first two entries in the vector are reserved for "sky" and "fog" calculations [S1].
3.  The entire vector is copied to device memory once per frame [S1].
4.  The ray-marching shader reads the `Light` object corresponding to the current light index [S1].
5.  Attenuation is applied based on distance or direction, except for sky/fog lights [S1].
6.  Shadow testing uses `Hardness`, `Radius`, and `ShadowRadius` if `Shadows` is true [S1].

**Formulas:**
Standard quadratic attenuation for point lights is calculated as [G]:
$$ A(d) = \frac{1}{k_c + k_l \cdot d + k_q \cdot d^2} $$
where $k_c, k_l, k_q$ are the constant, linear, and quadratic attenuation values, and $d$ is the distance from the sample point to the light source [G].

For sky/fog lights, attenuation is ignored and forced to $[1, 0, 0]$ because they are considered infinitely distant [S1].

**Parameters:**
*   **Hardness**: Minimum $3$, maximum $128$ [S1].
*   **Sky Attenuation**: Fixed to $[1, 0, 0]$ [S1].
*   **Radius/ShadowRadius**: Maximum illumination and shadow casting distances [S1].

**Edge Cases and Pitfalls:**
*   **Sky Light Attenuation**: Sky lights ignore user-defined attenuation values and use $[1, 0, 0]$ [S1].
*   **Hardness Bounds**: Values below $3$ may cause shadow artifacts; values above $128$ are clamped for perfectly sharp shadows [S1].
*   **Dynamic Updates**: The light editor supports dynamic addition and removal at runtime, requiring a full frame copy to device memory [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Light:
    position: tuple  # (x, y, z, w)
    color: tuple     # (r, g, b, w_inv_intensity)
    attenuation: tuple # (k_c, k_l, k_q)
    hardness: float
    radius: float
    shadow_radius: float
    shadows: bool

def evaluate_light(light: Light, point: tuple, light_index: int) -> dict:
    # Sky/fog lights are the first two in the vector
    is_sky_or_fog = light_index < 2

    if is_sky_or_fog:
        attenuation = (1.0, 0.0, 0.0)
    else:
        attenuation = light.attenuation

    # Standard quadratic attenuation [G]
    k_c, k_l, k_q = attenuation
    dx, dy, dz = light.position[0] - point[0], light.position[1] - point[1], light.position[2] - point[2]
    distance = (dx*dx + dy*dy + dz*dz)**0.5
    if distance == 0.0: distance = 1e-6
    attenuation_factor = 1.0 / (k_c + k_l * distance + k_q * distance * distance)

    # Direction calculation
    if light.position[3] == 1.0: # Point light
        direction = (dx, dy, dz)
        norm = (dx*dx + dy*dy + dz*dz)**0.5
        direction = (direction[0]/norm, direction[1]/norm, direction[2]/norm)
    else: # Directional light
        direction = (light.position[0], light.position[1], light.position[2])
        norm = (direction[0]**2 + direction[1]**2 + direction[2]**2)**0.5
        direction = (direction[0]/norm, direction[1]/norm, direction[2]/norm)

    intensity = 1.0 / light.color[3]
    color = (light.color[0] * intensity * attenuation_factor,
             light.color[1] * intensity * attenuation_factor,
             light.color[2] * intensity * attenuation_factor)

    return {"direction": direction, "color": color, "hardness": light.hardness, "shadows": light.shadows}
```

## Subtopics

### [Point Light Definition](22433-point-light-definition.md)
A point light is a mathematical model for a light source that emits energy from a single position $\mathbf{x}_S$ with no physical size, radiating equally in all directions with a specified total irradiance $H$. It defines the source term $S(\mathbf{x}, \hat{\mathbf{n}})$ for light transport in participating media.

## Operating characteristics
*   **Time Complexity**: $O(1)$ per light per sample for direct memory lookup, and $O(N)$ for the host-to-device copy operation performed once per frame [S1, G].
*   **Memory Complexity**: $O(N)$ for storing light data on the device, where each `Light` object occupies a fixed size of approximately 48-52 bytes depending on padding [G].
*   **Strengths**: The flat data structure allows for efficient vectorization and coalesced memory access when lights are processed in parallel [G].
*   **Limitations**: The per-frame copy can become a bottleneck with a large number of lights, and the fixed structure does not natively support complex light types like arbitrary area lights [G].
*   **When to use**: Suitable for real-time or interactive ray-marching applications with moderate light counts and dynamic updates [G].

## Background
The Light Format is described in the context of CUDA-based raymarching distance fields [S1]. It originates from the implementation details of a specific raymarching engine, as documented in "Raymarching Distance Fields with CUDA" [S1]. The format is designed to support both standard lighting and special "sky/fog" lighting modes, which are critical for atmospheric effects in volumetric rendering [S1].

## Sources
[S1] Raymarching Distance Fields with CUDA, https://doi.org/10.3390/electronics10222730, fetched 2026-10-26
