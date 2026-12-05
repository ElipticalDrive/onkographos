# Light Space Raymarching with Shadow Mapping

Also called: executeRaymarching, vml/raymarching.frag

## Overview
Light Space Raymarching with Shadow Mapping is a local illumination technique that evaluates light intensity contribution along a ray by performing raymarching in light space, incorporating shadow visibility via shadow maps and anisotropic scattering [S1, unofficial]. It differs from standard camera-space raymarching by transforming the ray trajectory into the light's coordinate system, allowing direct depth comparison against a pre-rendered shadow map to determine occlusion [S1, unofficial].

## How it works
**Inputs and Outputs:**
The method takes a ray defined by its origin and direction in light space, along with scene parameters, and outputs the accumulated light intensity contribution for a volume sample [S1, unofficial].
- **Inputs:**
  - `startPosLightSpace`: Ray origin in light clip space (`vec4`) [S1, unofficial].
  - `cameraPosLightSpace`: Camera position in light clip space (`vec4`) [S1, unofficial].
  - `cameraViewDirInvLightSpace`: Inverse view direction in light clip space (`vec4`) [S1, unofficial].
  - `shadowMapSampler`: Sampler bound to the shadow map texture (`sampler2D`) [S1, unofficial].
  - `lightProjection`: Light projection matrix (`mat4`) [S1, unofficial].
  - `lightColor`: Light color vector (`vec4`) [S1, unofficial].
  - `numberOfSamples`: Number of raymarching steps (power of 2) [S1, unofficial].
  - `phi`: Light source intensity parameter [S1, unofficial].
  - `tau`: Absorption coefficient [S1, unofficial].
  - `albedo`: Surface albedo [S1, unofficial].
  - `BIAS`: Shadow map bias constant, value `0.005` [S1, unofficial].
  - `PI_RCP`: Reciprocal of Pi, value `0.31830988618379067153776752674503` [S1, unofficial].

**Data Structures:**
The implementation relies on standard OpenGL texture units for the shadow map (e.g., `GL_TEXTURE9` for depth) [S1, unofficial]. The ray position is maintained in light clip space coordinates throughout the march [S1, unofficial].

**Steps:**
1. **Initialize Accumulator:** Set accumulated light `vli = 0.0` and step size `sampleNumInv = 1.0 / numberOfSamples` [S1, unofficial].
2. **Raymarching Loop:** Iterate `t` from `0.0` to `1.0` with increment `sampleNumInv` [S1, unofficial].
    a. **Calculate Position:** Determine current ray position in light space: `rayPositionLightSpace = startPosLightSpace + cameraViewDirInvLightSpace * t` [S1, unofficial].
    b. **Visibility Test:** Transform the current 3D position to shadow map coordinates [S1, unofficial]. Let `rayCoordLightSpace` be the clip-space position after projection and perspective division [S1, unofficial]. Sample the shadow map:
       $$ v = \begin{cases} 1 & \text{if } \text{texture}(\text{shadowMapSampler}, \text{rayCoordLightSpace}.xy).z \ge \text{rayCoordLightSpace}.z - \text{BIAS} \\ 0 & \text{otherwise} \end{cases} $$
       This checks if the current point is closer to the light than the occluder recorded in the shadow map [S1, unofficial].
    c. **Distance Calculation:** Calculate distance to light source $d = \|\text{rayPositionLightSpace}.xyz\|$ and its reciprocal $dRcp = 1/d$ [S1, unofficial].
    d. **Radiant Flux Attenuation:** Compute attenuation due to distance:
       $$ \text{fluxAttenuation} = \phi \cdot 0.25 \cdot \pi \cdot dRcp^2 $$
       Note: The source uses `0.25 * PI_RCP` which equals $1/(4\pi)$, consistent with inverse-square law normalization for point lights [S1, unofficial].
    e. **Light Intensity ($L_i$):** Calculate the intensity contribution for the current sample:
       $$ L_i = \tau \cdot \text{albedo} \cdot \text{fluxAttenuation} \cdot v \cdot \exp(-\tau \cdot d) \cdot p $$
       Here, $p$ represents the anisotropic scattering factor, though its specific formula is not provided in the notes [S1, unofficial]. The term $\exp(-\tau \cdot d)$ accounts for absorption over the distance from the light to the sample point [S1, unofficial].
    f. **Accumulate:** Add the final contribution for this step to `vli`:
       $$ \text{vli} \leftarrow \text{vli} + L_i \cdot \exp(-\tau \cdot l) \cdot \text{sampleNumInv} $$
       Where $l$ is the path length from the sample point to the camera, and $\exp(-\tau \cdot l)$ is the transmittance from the sample to the camera [S1, unofficial].
3. **Finalize:** Average the accumulated light:
   $$ \text{vli} = \text{vli} / \text{numberOfSamples} $$
4. **Output:** Set fragment color:
   $$ \text{fragColor} = \text{lightColor}.xyz \cdot \text{vli} $$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def light_space_raymarching(start_pos_light, camera_pos_light, camera_view_dir_inv_light, 
                            shadow_map_sampler, light_projection, light_color, 
                            num_samples, phi, tau, albedo, bias, pi_rcp):
    """
    Performs raymarching in light space to compute volumetric illumination.
    Assumes standard math/vector operations: vec4, length, texture, exp, max.
    """
    step_size = 1.0 / num_samples
    vli = 0.0
    flux_factor = phi * 0.25 * pi_rcp

    for i in range(num_samples):
        t = i * step_size

        # 1. Calculate position in light space
        ray_pos_3d = start_pos_light.xyz + camera_view_dir_inv_light.xyz * t

        # 2. Transform to clip space for shadow map sampling
        clip_pos = light_projection * vec4(ray_pos_3d, 1.0)
        clip_pos = clip_pos / clip_pos.w  # Perspective divide to NDC

        # 3. Visibility test
        shadow_depth = texture(shadow_map_sampler, clip_pos.xy).z
        current_depth = clip_pos.z
        v = 1.0 if shadow_depth >= current_depth - bias else 0.0

        # 4. Distance to light
        d = length(ray_pos_3d)
        d_rcp = 1.0 / max(d, 1e-6)  # Guard against division by zero [G]

        # 5. Radiant flux attenuation
        flux_atten = flux_factor * d_rcp * d_rcp

        # 6. Light intensity Li
        p = 1.0  # [G] Anisotropic scattering factor; value not specified in sources
        li = tau * albedo * flux_atten * v * exp(-tau * d) * p

        # 7. Transmittance to camera (l)
        l = length(ray_pos_3d - camera_pos_light.xyz)

        # 8. Accumulate
        vli += li * exp(-tau * l) * step_size

    # 9. Finalize
    vli /= num_samples
    frag_color = light_color.xyz * vli
    return frag_color
```

**Edge Cases and Pitfalls:**
- **Precision:** Using light clip space requires careful handling of perspective division for depth comparison [S1, unofficial]. The shadow map depth must be compared in the same space as the ray position [S1, unofficial].
- **Degenerate Input:** If `d` (distance to light) is zero, `dRcp` becomes undefined [G].
- **Phase Function:** The variable $p$ (anisotropic scattering) is mentioned but not defined [S1, unofficial].

## Operating characteristics
- **Time Complexity:** $O(N)$ per pixel, where $N$ is `numberOfSamples` [G]. The shadow map lookup is $O(1)$ [G].
- **Memory Complexity:** $O(W \cdot H)$ for the shadow map, where $W, H$ are shadow map dimensions [G]. Additional memory for FBO attachments as shown in the source (multiple color attachments for debugging) [S1, unofficial].
- **Performance:** The method is efficient for hard shadows but may suffer from aliasing if `numberOfSamples` is low [S1, unofficial]. The use of power-of-2 samples suggests optimization for hardware tiling or specific shader architectures [S1, unofficial].
- **Strengths:** Direct integration of shadow maps allows for sharp, accurate hard shadows [S1, unofficial]. Light-space processing simplifies visibility testing [S1, unofficial].
- **Limitations:** Hard shadows only (no soft shadows without additional techniques) [S1, unofficial]. Dependent on shadow map resolution and bias tuning [S1, unofficial].

## Background
This method originates from the "Novel View Synthesis" project by Secumfex, specifically the `VRVRVive` repository [S1, unofficial]. It is implemented in the fragment shader `vml/raymarching.frag` and function `executeRaymarching` [S1, unofficial].

## Sources
[S1] Secumfex/VRVRVive, https://github.com/Secumfex/VRVRVive, fetched 2026-10-28 (unofficial)
