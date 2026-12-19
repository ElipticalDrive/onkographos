# Light Space Raymarching with Shadow Mapping

Also called: executeRaymarching, vml/raymarching.frag

## Overview
Light Space Raymarching with Shadow Mapping is a local illumination technique for participating media that evaluates light intensity by marching a ray from the camera toward the light source within the light's coordinate space [S1, unofficial]. It differs from standard view-space raymarching by transforming the ray origin and direction into light clip space, allowing direct depth comparison against a shadow map to determine visibility $v$ at each sample point [S1, unofficial].

## How it works
**Inputs and Outputs:**
The method takes the camera position, start position, and inverse view direction, all transformed into light space [S1, unofficial]. It outputs the accumulated light intensity contribution for a pixel [S1, unofficial].
*   **Input Uniforms:**
    *   `startPosLightSpace`: `vec4` representing the ray start position in light space [S1, unofficial].
    *   `cameraPosLightSpace`: `vec4` representing the camera position in light space [S1, unofficial].
    *   `cameraViewDirInvLightSpace`: `vec4` representing the inverse of the camera view direction in light space [S1, unofficial].
    *   `shadowMapSampler`: `sampler2D` for the shadow map texture [S1, unofficial].
    *   `lightProjection`: `mat4` light projection matrix [S1, unofficial].
    *   `lightColor`: `vec4` light color/intensity [S1, unofficial].
    *   `phi`: Light source intensity parameter [S1, unofficial].
    *   `tau`: Absorption coefficient [S1, unofficial].
    *   `albedo`: Surface albedo [S1, unofficial].
    *   `numberOfSamples`: Number of samples as a power of 2 [S1, unofficial].
    *   `BIAS`: Shadow map bias constant, value 0.005 [S1, unofficial].
*   **Constants:**
    *   `PI_RCP`: Reciprocal of Pi, value 0.31830988618379067153776752674503 [S1, unofficial].

**Data Structures:**
The primary data structure is the shadow map (2D texture) storing depth values from the light's perspective [S1, unofficial]. The raymarching loop accumulates a single floating-point value `vli` (visible light intensity) per pixel [S1, unofficial].

**Algorithm Steps:**
1.  **Initialization:** Initialize `vli = 0.0` [G]. Calculate `sampleNumInv = 1.0 / numberOfSamples` [S1, unofficial].
2.  **Raymarching Loop:** Iterate $t$ from $0.0$ to $1.0$ with step `sampleNumInv` [S1, unofficial].
    a.  **Position Calculation:** Determine the current position in light space [S1, unofficial]. Let $\mathbf{p}_{start}$ be `startPosLightSpace.xyz` and $\mathbf{d}_{inv}$ be `cameraViewDirInvLightSpace.xyz` [S1, unofficial]. The current position $\mathbf{p}_t$ is:
        $$ \mathbf{p}_t = \mathbf{p}_{start} + t \cdot \mathbf{d}_{inv} $$
        [G] (Linear interpolation along the inverse view direction in light space).
    b.  **Visibility Test:** Transform $\mathbf{p}_t$ to light clip space coordinates $(x_c, y_c, z_c)$ [S1, unofficial]. Sample the shadow map at $(x_c, y_c)$ to get the stored depth $z_{shadow}$ [S1, unofficial]. Calculate visibility $v$:
        $$ v = \begin{cases} 1 & \text{if } z_{shadow} \ge z_c - \text{BIAS} \\ 0 & \text{otherwise} \end{cases} $$
        [S1, unofficial]
    c.  **Distance Calculation:** Calculate the distance $d$ from the current position to the light source [S1, unofficial]. In light space, $d$ is derived from the position:
        $$ d = \|\mathbf{p}_t\| $$
        $$ d_{Rcp} = 1/d $$
        [S1, unofficial]
    d.  **Radiant Flux Attenuation:** Calculate the attenuation due to distance:
        $$ \text{fluxAttenuation} = \phi \cdot 0.25 \cdot \pi_{RCP} \cdot d_{Rcp}^2 $$
        [S1, unofficial]
    e.  **Light Intensity ($L_i$):** Calculate the intensity contribution for the current sample:
        $$ L_i = \tau \cdot \text{albedo} \cdot \text{fluxAttenuation} \cdot v \cdot \exp(-\tau \cdot d) \cdot p $$
        [S1, unofficial] (The term $p$ is mentioned in the notes but not defined [S1, unofficial].)
    f.  **Accumulation:** Accumulate the contribution, accounting for transmittance from the camera to the current point:
        $$ \text{contribution} = L_i \cdot \exp(-\tau \cdot l) \cdot \Delta s $$
        [S1, unofficial] (where $l$ is the distance from the ray origin to the current sample, and $\Delta s$ is the step size [S1, unofficial].)
3.  **Final Output:** Average the accumulated light:
    $$ vli_{final} = vli / \text{numberOfSamples} $$
    [S1, unofficial] Set the fragment color:
    $$ \text{fragColor} = \text{lightColor} \cdot vli_{final} $$
    [S1, unofficial]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def light_space_raymarching(start_pos_ls, camera_pos_ls, view_dir_inv_ls, shadow_map, light_proj, light_color, phi, tau, albedo, num_samples, bias, p=1.0):
    pi_rcp = 0.31830988618379067153776752674503
    sample_num_inv = 1.0 / num_samples
    vli = 0.0
    
    for t in range(num_samples):
        t_float = t * sample_num_inv
        
        # Position Calculation
        current_pos_ls = start_pos_ls.xyz + t_float * view_dir_inv_ls.xyz
        
        # Distance Calculation
        d = length(current_pos_ls)
        d_rcp = 1.0 / d
        
        # Visibility Test
        clip_pos = light_proj * vec4(current_pos_ls, 1.0)
        clip_pos /= clip_pos.w
        # rayCoordLightSpace.xy corresponds to clip_pos.xy in the notes
        shadow_uv = clip_pos.xy * 0.5 + 0.5 # Standard NDC to [0,1] conversion [G]
        shadow_depth = texture(shadow_map, shadow_uv).z
        current_depth = clip_pos.z
        
        if shadow_depth >= current_depth - bias:
            v = 1.0
        else:
            v = 0.0
            
        # Radiant Flux Attenuation
        flux_atten = phi * 0.25 * pi_rcp * d_rcp * d_rcp
        
        # Light Intensity Li
        li = tau * albedo * flux_atten * v * exp(-tau * d) * p
        
        # Accumulation
        l = length(current_pos_ls - start_pos_ls.xyz)
        step_size = sample_num_inv
        contribution = li * exp(-tau * l) * step_size
        vli += contribution
        
    # Final Output
    vli_final = vli / num_samples
    frag_color = light_color.xyz * vli_final
    return frag_color
```

**Edge Cases and Pitfalls:**
*   **Shadow Acne:** The `BIAS` parameter is critical to prevent self-shadowing artifacts. A value of 0.005 is specified [S1, unofficial].
*   **Undefined Parameter $p$:** The source notes include a factor $p$ in the $L_i$ calculation but do not define it [S1, unofficial].
*   **Light Space Transformation:** The accuracy of the method depends on the correct transformation of camera-space coordinates into light clip space [S1, unofficial]. Errors here lead to incorrect visibility tests [S1, unofficial].
*   **Precision:** Depth comparison in clip space can suffer from precision issues at large distances [G].

## Operating characteristics
*   **Time Complexity:** $O(N)$ per pixel, where $N$ is the number of samples (`numberOfSamples`) [S1, unofficial]. The complexity is linear with respect to the number of samples and independent of scene geometry complexity [S1, unofficial].
*   **Memory Complexity:** $O(W \times H)$ for the shadow map, where $W, H$ are the shadow map dimensions [S1, unofficial]. The raymarching itself uses $O(1)$ additional memory per pixel [S1, unofficial].
*   **Performance:** Fast for real-time applications due to the simplicity of the shadow map lookup and the lack of complex scattering calculations [S1, unofficial]. Performance scales with `numberOfSamples` and shadow map resolution [S1, unofficial].
*   **Strengths:** Efficient approximation of volumetric shadows; easy to implement with standard graphics APIs; integrates well with existing shadow mapping pipelines [S1, unofficial].
*   **Limitations:** Approximate; suffers from shadow map resolution artifacts (pixelation, aliasing); limited to single light source visibility per sample; the undefined parameter $p$ and exact transmittance calculation ($l$) may reduce physical accuracy [S1, unofficial].
*   **When to Use:** Real-time volumetric rendering where performance is critical and approximate shadows are acceptable [S1, unofficial].
*   **When Not to Use:** Offline rendering requiring high physical accuracy; scenes with complex multi-bounce lighting or anisotropic scattering requiring detailed phase functions [S1, unofficial].

## Background
The method originates from a raymarching implementation for calculating light intensity in participating media using light-space coordinates and shadow maps [S1, unofficial]. It represents a practical application of light-space raymarching for volumetric effects, leveraging standard shadow mapping techniques to handle visibility in participating media [S1, unofficial]. The approach is part of a broader family of local illumination methods for volumes, balancing visual quality with computational efficiency [S1, unofficial].

## Sources
[S1] Secumfex/VRVRVive, https://github.com/Secumfex/VRVRVive, fetched 2026-10-28 (unofficial)
