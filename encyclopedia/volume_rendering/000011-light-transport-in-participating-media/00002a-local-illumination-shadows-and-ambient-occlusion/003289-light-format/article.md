# Light Format

Also called: Light data structure, Light object fields

## Overview
Light Format defines the data structure and memory layout for light sources in a rendering pipeline, storing them in a host vector that is copied once per frame to device memory [S1]. It is distinguished by its use of homogeneous coordinates to differentiate point and directional lights, and by reserving the first two vector entries for special sky and fog calculations [S1].

## How it works
**Inputs and Outputs:**
- Input: A list of light parameters defined on the host CPU [S1].
- Output: A contiguous block of light data in device (GPU) memory, typically accessed as an array or buffer during ray marching [S1].

**Data Structures:**
The core structure is the `Light` object [S1]. Lights are stored in a vector (array) on the host and copied once per frame to device memory [S1]. The first two lights in this vector are reserved for special "sky" and "fog" calculations [S1].

**Light Object Fields:**
1. **Position:** A homogeneous 3D vector ($\mathbf{p} = [x, y, z, w]$) [S1].
   - If $w = 1$, the light is a **Point Light** [S1]. The vector represents the spatial position [S1].
   - If $w = 0$, the light is a **Directional Light** [S1]. The vector $[x, y, z]$ represents the direction of the light rays [S1].
2. **Colour:** A homogeneous 3D vector ($\mathbf{c} = [r, g, b, i]$) [S1].
   - The RGB components represent the light's color [S1].
   - The 4th component $i$ represents the **inverse intensity** ($1/I$) [S1].
3. **Attenuation:** A 3-component vector $\mathbf{a} = [a_c, a_l, a_q]$ representing constant, linear, and quadratic attenuation factors [S1].
   - *Pitfall:* If the light is a "sky light" (one of the first two in the vector), these values are ignored and treated as $[1, 0, 0]$ because sky lights are considered infinitely distant [S1].
4. **Hardness:** A linear float representing shadow softness [S1].
   - Range: Minimum 3 (maximum softness without artifacts) to Maximum 128 (perfectly sharp shadows) [S1].
5. **Radius:** A linear float representing the maximum distance the light can illuminate [S1].
6. **ShadowRadius:** A linear float representing the maximum distance the light can cast shadows [S1].
7. **Shadows:** A boolean flag enabling or disabling shadow casting for this light [S1].

**Numbered Steps:**
1. **Host Initialization:** Create a vector of `Light` objects on the CPU and populate fields based on scene requirements [S1].
2. **Special Light Assignment:** Assign the first two entries in the vector to sky and fog lights [S1]. Ensure their attenuation is effectively $[1, 0, 0]$ [S1].
3. **Memory Transfer:** Copy the entire vector of lights to device memory once per frame, following the same procedure as material data [S1].
4. **Device Access:** During ray marching, the shader accesses the light at index $i$ from the device buffer to compute illumination at the current sample point [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Light:
    def __init__(self):
        self.position = [0.0, 0.0, 0.0, 0.0]  # xyz = pos/dir, w = 1 (point) or 0 (directional)
        self.color = [0.0, 0.0, 0.0, 0.0]     # rgb = color, w = inverse intensity
        self.attenuation = [1.0, 0.0, 0.0]     # constant, linear, quadratic
        self.hardness = 3.0                    # 3.0 to 128.0
        self.radius = 0.0                      # max illumination distance
        self.shadow_radius = 0.0               # max shadow casting distance
        self.shadows = True                    # enable/disable shadows

def setup_lights(host_lights):
    """
    Prepare lights for GPU transfer.
    """
    if len(host_lights) < 2:
        raise ValueError("At least two lights required for sky and fog")

    # Special handling for sky/fog lights (indices 0 and 1)
    for i in range(2):
        host_lights[i].attenuation = [1.0, 0.0, 0.0]

    # Copy to device memory (pseudo-operation)
    # Exact device transfer mechanism not specified in sources [S1]
    device_light_buffer = list(host_lights)
    return device_light_buffer
```

**Parameters with Typical Values:**
- **Hardness:** 3 (soft) to 128 (sharp) [S1].
- **Sky Light Attenuation:** $[1, 0, 0]$ [S1].
- **Default Point Light 1 (from variant):** Position $(50, 10, 30)$, Diffuse $(1,1,1)$, Specular $(0,0,1)$, Attenuation 50, Falloff 2 [S2, unofficial].
- **Default Point Light 2 (from variant):** Position $(-10, 10, -10)$, Diffuse $(1,0,0)$, Specular $(1,0,0)$, Attenuation 20, Falloff 20 [S2, unofficial].

**Edge Cases and Pitfalls:**
- **Sky Light Attenuation:** Sky lights must not use standard attenuation formulas [S1]. The source explicitly states that attenuation values are ignored and $[1, 0, 0]$ is used because they are infinitely distant [S1].
- **Light Type Ambiguity:** The type of light is determined solely by the $w$ component of the position vector [S1]. Implementers must check $w$ before interpreting $xyz$ as position or direction [G].
- **Indexing:** The first two lights have special semantic meaning (sky/fog) [S1]. General lighting logic should skip or handle these indices differently if they are not intended for direct object illumination [G].

## Subtopics

### Point Light Definition
A specific variant of the light format used in voxel game engines [S2, unofficial]. It differs from the general format by explicitly separating diffuse and specular colors and using a scalar attenuation/falloff model rather than a 3-component vector [S2, unofficial]. It is chosen when a simpler, per-light scalar falloff is preferred over the quadratic attenuation model [S2, unofficial].
- **Fields:** `DiffuseColour` (Vector3), `Position` (Vector3), `SpecularColour` (Vector3), `Attenuation` (float), `Falloff` (float) [S2, unofficial].

## Operating characteristics
- **Memory:** The light data is small and fixed-size per light [S1]. The entire vector is transferred once per frame, making the overhead negligible compared to volume data transfer [S1].
- **Performance:** Accessing light data in the shader is a simple memory load [G]. The complexity of lighting evaluation depends on the shading model, not the format itself [G].
- **Strengths:** Simple, compact representation [S1]. Homogeneous coordinates allow unified handling of point and directional lights [S1].
- **Limitations:** The fixed vector size and special indexing for sky/fog lights may require adaptation for scenes with many dynamic lights or different sky models [G].

## Background
The format is described in the context of GPU-based rendering pipelines [S1]. The variant with scalar attenuation and separate specular colors comes from a voxel game engine implementation [S2, unofficial].

## Sources
[S1] Raymarching Distance Fields with CUDA, https://doi.org/10.3390/electronics10222730, fetched 2026-10-26
[S2] TerryLyons16/MonoGame_VoxelGameEngine, https://github.com/TerryLyons16/MonoGame_VoxelGameEngine, fetched 2026-10-27 (unofficial)
