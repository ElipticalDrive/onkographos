# Light Space Raymarching with Shadow Mapping

Also called: executeRaymarching, vml/raymarching.frag

## Overview
Light Space Raymarching with Shadow Mapping is a local illumination technique for participating media that calculates light intensity by marching along the view ray within the light's coordinate space [S1, unofficial]. It differs from view-space raymarching by transforming ray positions to light clip space to perform direct depth comparisons against a shadow map for visibility testing at each sample point [S1, unofficial].

## How it works
**Inputs and Outputs:** The method takes `startPosLightSpace` (`vec4`), `cameraPosLightSpace` (`vec4`), and `cameraViewDirInvLightSpace` (`vec4`) as inputs, all expressed in light space [S1, unofficial]. It outputs the accumulated light intensity contribution per pixel, written to `fragColor` [S1, unofficial].

**Uniforms and Parameters:** The shader uses `shadowMapSampler` (`sampler2D`), `lightProjection` (`mat4`), and `lightColor` (`vec4`) [S1, unofficial]. Parameters include `phi` (light intensity), `tau` (absorption coefficient), `albedo` (surface albedo), `numberOfSamples` (power of 2), `BIAS` (0.005), and `PI_RCP` (0.31830988618379067153776752674503) [S1, unofficial].

**Data Structures:** A 2D shadow map texture stores depth values from the light's perspective [S1, unofficial]. A single accumulator variable `vli` stores the per-pixel visible light intensity [S1, unofficial].

**Algorithm Steps:**
1. Initialize `vli = 0.0` [G]. Compute `sampleNumInv = 1.0 / numberOfSamples` [S1, unofficial].
2. Loop $t$ from $0.0$ to $1.0$ with increment `sampleNumInv` [S1, unofficial].
    a. Compute current position in light space: $\mathbf{p}_t = \text{startPosLightSpace.xyz} + t \cdot \text{cameraViewDirInvLightSpace.xyz}$ [S1, unofficial].
    b. Transform $\mathbf{p}_t$ to light clip space to obtain `rayCoordLightSpace` [S1, unofficial]. Sample the shadow map at `rayCoordLightSpace.xy` to retrieve stored depth $z_{\text{shadow}}$ [S1, unofficial]. Compute visibility $v$: $v = 1$ if $z_{\text{shadow}} \ge \text{rayCoordLightSpace.z} - \text{BIAS}$, else $0$ [S1, unofficial].
    c. Compute distance to light source: $d = \|\mathbf{p}_t\|$ and $d_{\text{Rcp}} = 1/d$ [S1, unofficial].
    d. Compute radiant flux attenuation: $\text{fluxAttenuation} = \phi \cdot 0.25 \cdot \text{PI\_RCP} \cdot d_{\text{Rcp}}^2$ [S1, unofficial].
    e. Compute light intensity: $L_i = \tau \cdot \text{albedo} \cdot \text{fluxAttenuation} \cdot v \cdot \exp(-\tau \cdot d) \cdot p$ [S1, unofficial]. (Note: $p$ is used in the source formula but its definition is not provided [S1, unofficial].)
    f. Compute distance from ray origin to current sample: $l = \|\mathbf{p}_t - \text{startPosLightSpace.xyz}\|$ [G]. Accumulate contribution: $\text{contribution} = L_i \cdot \exp(-\tau \cdot l) \cdot \text{sampleNumInv}$ [S1, unofficial]. Add to `vli`.
3. After the loop, average the accumulator: $vli = vli / \text{numberOfSamples}$ [S1, unofficial]. Set output: $\text{fragColor} = \text{lightColor.xyz} \cdot vli$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import numpy as np

def light_space_raymarching(start_pos_ls, view_dir_inv_ls, shadow_map, light_proj, light_color, phi, tau, albedo, num_samples, bias, p=1.0):
    pi_rcp = 0.31830988618379067153776752674503
    sample_num_inv = 1.0 / num_samples
    vli = 0.0
    
    for i in range(num_samples):
        t = i * sample_num_inv
        current_pos_ls = start_pos_ls[:3] + t * view_dir_inv_ls[:3]
        
        clip_pos = light_proj @ np.append(current_pos_ls, 1.0)
        clip_pos /= clip_pos[3]
        ray_coord_ls = clip_pos[:3]
        
        shadow_uv = ray_coord_ls[:2] * 0.5 + 0.5
        shadow_depth = shadow_map[shadow_uv] # Simplified lookup [G]
        v = 1.0 if shadow_depth >= ray_coord_ls[2] - bias else 0.0
        
        d = np.linalg.norm(current_pos_ls)
        d_rcp = 1.0 / d
        flux_atten = phi * 0.25 * pi_rcp * d_rcp * d_rcp
        li = tau * albedo * flux_atten * v * math.exp(-tau * d) * p
        
        l = np.linalg.norm(current_pos_ls - start_pos_ls[:3])
        contribution = li * math.exp(-tau * l) * sample_num_inv
        vli += contribution
        
    vli /= num_samples
    frag_color = light_color[:3] * vli
    return frag_color
```

**Edge Cases and Pitfalls:**
*   Shadow acne is mitigated by the `BIAS` parameter (0.005) [S1, unofficial].
*   The parameter $p$ appears in the intensity formula but is not defined in the sources [S1, unofficial].
*   Depth comparison precision may degrade at large distances or with coarse shadow maps [G].
*   The loop bounds and step size must align with `numberOfSamples` to ensure uniform sampling [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N)$ per pixel, where $N$ is `numberOfSamples`, due to the fixed iteration count [S1, unofficial].
*   **Memory Complexity:** Dominated by the shadow map texture storage, while the raymarching loop uses $O(1)$ additional memory per pixel [S1, unofficial].
*   **Performance:** Scales linearly with `numberOfSamples` and depends on shadow map resolution for visibility sampling [S1, unofficial].
*   **Strengths:** Direct integration with standard shadow mapping pipelines and deterministic sample counts [S1, unofficial].
*   **Limitations:** Reliance on a single shadow map for visibility, which may cause resolution artifacts, and the undefined $p$ parameter affecting physical accuracy [S1, unofficial].

## Background
The method originates from a raymarching implementation for calculating light intensity in participating media using light-space coordinates and shadow maps [S1, unofficial]. It applies standard shadow mapping techniques to volumetric rendering by transforming ray positions into the light's coordinate space for depth testing [S1, unofficial].

## Sources
[S1] Secumfex/VRVRVive, https://github.com/Secumfex/VRVRVive, fetched 2026-10-28 (unofficial)
