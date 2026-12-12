# Volumetric Scattering via Ray Marching (Single Light)

Also called: Exponential Fog Light Shafts, Ray Marching Light Volume Integration, Ray Marching with Spot Factor, Tomas Ohlsson's volumetric shader, Volumetric.frag method

## Overview
This method simulates volumetric light shafts (god rays) in participating media by performing ray marching from the camera through the scene volume, integrating single-scattering contributions from spot lights along the view ray [S1, unofficial]. It is implemented as a post-processing compute shader technique that reconstructs world positions from a depth buffer and marches rays up to a maximum distance `scatteringZFar` [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:** `inputTexture` (color buffer), `depthTexture` (depth buffer), `VolumetricCB` (constant buffer containing media properties, camera matrices, and light data) [S1, unofficial].
- **Output:** `outputTexture` (final composited color) [S1, unofficial].

**Data Structures:**
The constant buffer `VolumetricCB` layout is defined as [S1, unofficial]:
- `c0.x`: `absorptionTau` (float)
- `c0.y`: `absorptionColor` (float3)
- `c1.x`: `scatteringSamples` (int)
- `c1.y`: `scatteringTau` (float)
- `c1.z`: `scatteringZFar` (float)
- `c2`: `scatteringColor` (float3)
- `c3`–`c6`: `gInvProj` (matrix)
- `c7`–`c10`: `gInvView` (matrix)
- `c11`: `gCameraPos` (float3)
- `c12`+: `gLights` (array of `Light` structs)

The `Light` struct contains [S1, unofficial]:
- `Position` (float3)
- `Direction` (float3)
- `Range` (float)
- `Color` (float3)
- `VolumetricStrength` (float)
- `Diffuse` (float3)
- `SpotPower` (float)
- `outerCosine` (float)
- `innerCosine` (float)
- `Type` (int, where `SPOT_LIGHT` is a specific constant)
- `FalloffEnd` (float)

**Numbered Steps:**

1.  **Reconstruct World Position:**
    For each pixel $(u, v)$, retrieve the depth value $d$ from `depthTexture` [S1, unofficial].
    Convert pixel coordinates to Normalized Device Coordinates (NDC) using $x = (u / \text{width} \times 2) - 1$ and $y = (v / \text{height} \times -2) + 1$, with $z = d$ [S1, unofficial].
    Transform NDC to view space by multiplying by the inverse projection matrix `gInvProj` and dividing by the $w$ component [S1, unofficial].
    Transform view space to world space by multiplying by the inverse view matrix `gInvView` [S1, unofficial].
    Let $P_{world}$ be the reconstructed world position [S1, unofficial].

2.  **Initialize Ray March:**
    Calculate the vector from the camera to the fragment: $\vec{V}_{cam} = P_{world} - \mathbf{gCameraPos}$ [S1, unofficial].
    If $|\vec{V}_{cam}| > \text{scatteringZFar}$, clamp the length to $\text{scatteringZFar}$ [S1, unofficial].
    Calculate the step vector: $\Delta \vec{x} = \vec{V}_{cam} / (\text{scatteringSamples} + 1)$ [S1, unofficial].
    Initialize the ray origin $x = \mathbf{gCameraPos}$ [S1, unofficial].
    Add a random offset to break up banding: $x \leftarrow x + \Delta \vec{x} \cdot r$, where $r = \text{random}(P_{world}.xy + P_{world}.z)$ [S1, unofficial].

3.  **Scattering Loop:**
    Initialize `result` = $(0, 0, 0)$ [S1, unofficial].
    For $i$ from $0$ to $\text{scatteringSamples} - 1$:
    a. Calculate the light vector: $\vec{L} = x - \text{light.Position}$ [S1, unofficial].
    b. Calculate light distance: $dist = |\vec{L}|$ [S1, unofficial].
    c. Calculate the solid angle factor: $\omega = 4\pi \cdot dist^2$ [S1, unofficial].
    d. Calculate the incoming radiance from the light source, attenuated by absorption to the light:
       $$L_{in} = T_{abs}(dist) \cdot \text{visibility} \cdot \text{light.Diffuse} \cdot \text{light.SpotPower} / \omega$$
       Note: In the reference implementation, `visibility` is hardcoded to $1.0$, which is a known pitfall for correct shadowing [S1, unofficial].
    e. Calculate the scattered radiance towards the camera:
       $$L_{i} = L_{in} \cdot \text{scatteringTau} \cdot \text{scatteringColor} \cdot P(\hat{L}, \hat{V})$$
       where $\hat{L} = \text{normalize}(\vec{L})$ and $\hat{V} = \text{normalize}(\mathbf{gCameraPos} - P_{world})$ [S1, unofficial].
    f. Accumulate the contribution, attenuated by absorption from the sample point to the camera:
       $$\text{result} \leftarrow \text{result} + L_{i} \cdot T_{abs}(|x - \mathbf{gCameraPos}|) \cdot |\Delta \vec{x}|$$
    g. Advance the sample point: $x \leftarrow x + \Delta \vec{x}$ [S1, unofficial].

4.  **Main Dispatch:**
    For each pixel, if the light type is `SPOT_LIGHT` and the distance from the world position to the light is less than `FalloffEnd`, add the computed `volumetricScattering` result to the output [S1, unofficial].

**Formulas:**

*   **Absorption Transmittance:**
    $$T_{abs}(dist) = C_{abs} \times e^{-dist \times (\tau_{abs} + \tau_{scat})}$$
    Where $C_{abs}$ is `absorptionColor`, $\tau_{abs}$ is `absorptionTau`, and $\tau_{scat}$ is `scatteringTau` [S1, unofficial].

*   **Phase Function:**
    $$P(\theta) = \frac{0.5 + 16.5 \times x^{32}}{4\pi}$$
    Where $x = \frac{1 + \cos\theta}{2}$ and $\cos\theta = \frac{\text{inDir} \cdot \text{outDir}}{|\text{inDir}| |\text{outDir}|}$ [S1, unofficial].

**Parameters:**
- `absorptionTau`: float, typical value $-0.061$ [S1, unofficial]. Controls absorption coefficient.
- `scatteringTau`: float, typical value $0.059$ [S1, unofficial]. Controls scattering coefficient.
- `scatteringSamples`: int, typical value $16$ [S1, unofficial].
- `scatteringZFar`: float, defines the maximum marching distance [S1, unofficial].

**Pitfalls:**
- **Visibility:** Setting `visibility` to a constant $1.0$ ignores shadow maps, resulting in light shafts penetrating opaque objects incorrectly [S1, unofficial].
- **Light Direction Transformation:** Incorrectly transforming the light direction vector (e.g., multiplying by the view matrix when not needed, or vice versa) causes the volumetric cone to point in the wrong direction relative to the light source [S1, unofficial]. The correct transformation depends on whether the light direction is stored in world or view space [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

SPOT_LIGHT = 1

def random(co):
    """Hash-based random number generator matching the source implementation."""
    dot_val = co[0] * 12.9898 + co[1] * 78.233
    return math.fmod(math.sin(dot_val) * 43758.5453123, 1.0)

def mat_vec_mul(M, v):
    """Multiplies a 4x4 matrix M by a 4D vector v."""
    return [
        M[0][0]*v[0] + M[0][1]*v[1] + M[0][2]*v[2] + M[0][3]*v[3],
        M[1][0]*v[0] + M[1][1]*v[1] + M[1][2]*v[2] + M[1][3]*v[3],
        M[2][0]*v[0] + M[2][1]*v[1] + M[2][2]*v[2] + M[2][3]*v[3],
        M[3][0]*v[0] + M[3][1]*v[1] + M[3][2]*v[2] + M[3][3]*v[3]
    ]

def vec_len(v):
    """Returns the Euclidean length of a 3D vector."""
    return math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)

def vec_normalize(v):
    """Returns a normalized 3D vector."""
    l = vec_len(v)
    if l == 0.0:
        return [0.0, 0.0, 0.0]
    return [v[0]/l, v[1]/l, v[2]/l]

def absorption_transmittance(dist, absorption_color, absorption_tau, scattering_tau):
    """Calculates T_abs(dist)."""
    return [c * math.exp(-dist * (absorption_tau + scattering_tau)) for c in absorption_color]

def phase_function(in_dir, out_dir):
    """Calculates the phase function P(theta)."""
    cos_angle = (in_dir[0]*out_dir[0] + in_dir[1]*out_dir[1] + in_dir[2]*out_dir[2]) / (vec_len(in_dir) * vec_len(out_dir))
    x = (1.0 + cos_angle) / 2.0
    return (0.5 + 16.5 * (x ** 32)) / (4.0 * math.pi)

def pixel_world_pos(depth_value, pixel, width, height, g_inv_proj, g_inv_view):
    """Reconstructs world position from depth and pixel coordinates."""
    x = (pixel[0] / width * 2) - 1
    y = (pixel[1] / height * -2) + 1
    z = depth_value
    ndc_coords = [x, y, z, 1.0]
    
    p = mat_vec_mul(g_inv_proj, ndc_coords)
    p = [p[0]/p[3], p[1]/p[3], p[2]/p[3], p[3]]
    
    world_coords = mat_vec_mul(g_inv_view, p)
    return [world_coords[0], world_coords[1], world_coords[2]]

def volumetric_scattering(world_position, light, g_camera_pos, absorption_color, absorption_tau, scattering_tau, scattering_color, scattering_samples, scattering_z_far):
    """Calculates volumetric scattering for a single light at a world position."""
    result = [0.0, 0.0, 0.0]
    cam_to_frag = [world_position[0] - g_camera_pos[0], 
                   world_position[1] - g_camera_pos[1], 
                   world_position[2] - g_camera_pos[2]]
    
    dist_cam_frag = vec_len(cam_to_frag)
    
    if dist_cam_frag > scattering_z_far:
        cam_to_frag = vec_normalize(cam_to_frag) * scattering_z_far
    
    delta_step = [cam_to_frag[0] / (scattering_samples + 1),
                  cam_to_frag[1] / (scattering_samples + 1),
                  cam_to_frag[2] / (scattering_samples + 1)]
    
    frag_to_cam_norm = vec_normalize([g_camera_pos[0] - world_position[0],
                                       g_camera_pos[1] - world_position[1],
                                       g_camera_pos[2] - world_position[2]])
    
    x = [g_camera_pos[0], g_camera_pos[1], g_camera_pos[2]]
    
    rand_val = random([world_position[0], world_position[1] + world_position[2]])
    x = [x[0] + delta_step[0] * rand_val,
         x[1] + delta_step[1] * rand_val,
         x[2] + delta_step[2] * rand_val]
    
    for i in range(scattering_samples):
        visibility = 1.0
        
        light_to_x = [x[0] - light.position[0],
                      x[1] - light.position[1],
                      x[2] - light.position[2]]
        
        light_dist = vec_len(light_to_x)
        omega = 4.0 * math.pi * light_dist * light_dist
        
        lin = [v * visibility * light.diffuse * light.spot_power / omega for v in absorption_transmittance(light_dist, absorption_color, absorption_tau, scattering_tau)]
        
        li = [lin[j] * scattering_tau * scattering_color[j] * phase_function(vec_normalize(light_to_x), frag_to_cam_norm) for j in range(3)]
        
        dist_to_cam = vec_len([x[0] - g_camera_pos[0], x[1] - g_camera_pos[1], x[2] - g_camera_pos[2]])
        t_cam = absorption_transmittance(dist_to_cam, absorption_color, absorption_tau, scattering_tau)
        delta_step_len = vec_len(delta_step)
        
        result = [result[j] + li[j] * t_cam[j] * delta_step_len for j in range(3)]
        
        x = [x[0] + delta_step[0], x[1] + delta_step[1], x[2] + delta_step[2]]
        
    return result

def compute_shader_main(pixel, input_texture, depth_texture, g_inv_proj, g_inv_view, g_camera_pos, 
                        absorption_color, absorption_tau, scattering_tau, scattering_color, 
                        scattering_samples, scattering_z_far, lights):
    """Main compute shader entry point."""
    width, height = input_texture.get_dimensions()
    
    depth_value = depth_texture[pixel].r
    world_position = pixel_world_pos(depth_value, pixel, width, height, g_inv_proj, g_inv_view)
    
    volumetric_color = [0.0, 0.0, 0.0]
    
    for light in lights:
        if light.type == SPOT_LIGHT:
            dist_to_light = vec_len([light.position[0] - world_position[0],
                                     light.position[1] - world_position[1],
                                     light.position[2] - world_position[2]])
            if dist_to_light < light.falloff_end:
                scattering_result = volumetric_scattering(world_position, light, g_camera_pos, 
                                                          absorption_color, absorption_tau, scattering_tau, 
                                                          scattering_color, scattering_samples, scattering_z_far)
                volumetric_color = [volumetric_color[j] + scattering_result[j] for j in range(3)]
    
    input_color = input_texture[pixel]
    output_color = [volumetric_color[j] + input_color[j] for j in range(3)] + [input_color.a]
                    
    return output_color
```

## Subtopics

### [Scan-line Volume Rendering](13027-scan-line-volume-rendering.md)
Scan-line Volume Rendering is a technique for rendering light shafts in participating media by computing radiance reaching the viewer through single-scattering integration over illuminated regions only. It distinguishes itself from full ray marching by using a scan-line approach combined with geometric shadow volumes to identify and integrate light only within lit segments of the medium.

## Operating characteristics
- **Time Complexity:** $O(N \cdot L \cdot S)$, where $N$ is the number of pixels, $L$ is the number of spot lights, and $S$ is the number of scattering samples per light [S1, unofficial].
- **Memory Complexity:** Not given in the sources.
- **Performance:** The method is computationally expensive due to the nested loops over pixels, lights, and samples. It requires a compute shader dispatch for the entire screen resolution [S1, unofficial].
- **Strengths:** Simple to implement as a post-processing pass; does not require explicit volume geometry or voxel grids [S1, unofficial].
- **Limitations:** Performance scales linearly with the number of lights and samples; hard shadows are not supported by default (requires visibility calculation) [S1, unofficial]. Banding artifacts can occur without random offsetting [S1, unofficial].
- **When to use:** Real-time applications with a limited number of spot lights where approximate light shafts are acceptable [S1, unofficial].
- **When not to use:** Scenes with many dynamic lights or high-resolution requirements where performance is critical [S1, unofficial].

## Background
This method is a community implementation for DirectX 12, derived from a compute shader technique for multiple spot lights [S1, unofficial]. It was developed to address the limitations of simple blur-based light shafts by incorporating single-scattering physics and spot light attenuation [S1, unofficial].

## Sources
[S1] DX12) Trying to Implement Volumetric Scattering for multiple Spot Light, but It's not going well, https://stackoverflow.com/questions/71985186/dx12-trying-to-implement-volumetric-scattering-for-multiple-spot-light-but-it, fetched 2026-10-27 (unofficial)
