# Alpha-Blended Cloud Rendering with Occlusion

Also called: AlphaTest Cloud Shader, Noise-Clipped Cloud Rendering with Approximate SSS, Unity Cloud Rendering Shader

## Overview
A fragment-based cloud rendering technique that uses 3D noise sampling with alpha clipping to define volume boundaries, combined with a multi-term lighting model (diffuse, subsurface scattering approximation, view brightening, and shadows) for surface shading [S1, unofficial]. It differs from its parent [Cloud Fragment Shader (3D Noise Volume Rendering)](16861-cloud-fragment-shader-3d-noise-volume-rendering.md) by replacing simple background blending with a depth-aware occlusion mixing system that allows clouds to interact with opaque scene geometry, and by using instanced rendering to stack multiple cloud layers with varying density thresholds [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A base mesh, a 3D noise texture (`_3DNoise`), camera depth normals texture (`_CameraDepthNormalsTexture`), and instanced properties for layer-specific parameters [S1, unofficial].
*   **Outputs:** A color buffer with alpha-blended clouds and a depth buffer [S1, unofficial].

**Data Structures:**
*   **Vertex Input (`appdata`):**
    *   `vertex`: `half4` (POSITION)
    *   `normal`: `half3` (NORMAL)
    *   `uv`: `float2` (TEXCOORD0)
    *   `instanceID`: `UNITY_VERTEX_INPUT_INSTANCE_ID`
*   **Vertex Output (`v2f`):**
    *   `pos`: `float4` (SV_POSITION)
    *   `worldPos`: `float3` (TEXCOORD0)
    *   `uv`: `float3` (TEXCOORD1)
    *   `normalW`: `half3` (TEXCOORD4)
    *   `screenPos_xyw_depth_01_z`: `float4` (TEXCOORD5). Layout: `x = 0.5*(xc+wc)`, `y = 0.5*(yc+wc)`, `z = depth01`, `w = wc`.
    *   `fogCoord`: `UNITY_FOG_COORDS(2)`
    *   `shadowCoord`: `SHADOW_COORDS(3)`
    *   `instanceID`: `UNITY_VERTEX_INPUT_INSTANCE_ID`
*   **Instanced Properties Buffer (`Props`):**
    *   `_NoiseTiling`: `half`
    *   `_PosOffset`: `half`
    *   `_ClipThres`: `half`

**Numbered Steps:**

1.  **Vertex Shader:**
    1.  Setup instance ID: `UNITY_SETUP_INSTANCE_ID(v)` [S1, unofficial].
    2.  Displace vertex: `v.vertex.xyz += v.normal * UNITY_ACCESS_INSTANCED_PROP(Props, _PosOffset)` [S1, unofficial].
    3.  Compute clip position: `o.pos = UnityObjectToClipPos(v.vertex)` [S1, unofficial].
    4.  Compute world position: `o.worldPos = mul(unity_ObjectToWorld, v.vertex).xyz` [S1, unofficial].
    5.  Compute world normal: `o.normalW = UnityObjectToWorldNormal(v.normal)` [S1, unofficial].
    6.  Compute screen position and depth: `o.screenPos_xyw_depth_01_z = ComputeScreenPos(o.pos)` and set `o.screenPos_xyw_depth_01_z.z = COMPUTE_DEPTH_01` [S1, unofficial].
    7.  Compute UVs: `o.uv.xyz = v.vertex.xyz * 0.5 + 0.5` [S1, unofficial].
    8.  Animate UVs: `o.uv = o.uv * UNITY_ACCESS_INSTANCED_PROP(Props, _NoiseTiling) + _Time.y * _UVSpeed` [S1, unofficial].
    9.  Transfer fog and shadow coordinates [S1, unofficial].

2.  **Fragment Shader - Direction Setup:**
    1.  Setup instance ID: `UNITY_SETUP_INSTANCE_ID(i)` [S1, unofficial].
    2.  Normalize directions: `normalW`, `lightDirW`, `viewDirW` [S1, unofficial].
    3.  Compute backlit direction: `backLitDirW = - (lightDirW + (1 - _SSSRange) * normalW)` [S1, unofficial].
    4.  Compute shadow attenuation: `UNITY_LIGHT_ATTENUATION(atten, i, i.worldPos)` [S1, unofficial].

3.  **Fragment Shader - Cosine Terms:**
    1.  `nl = saturate((dot(normalW, lightDirW) + 0.5) / 1.5)` [S1, unofficial].
    2.  `nv = saturate(dot(normalW, viewDirW))` [S1, unofficial].
    3.  `sss = saturate(dot(normalW, backLitDirW))` [S1, unofficial].

4.  **Fragment Shader - Noise Sampling and Clipping:**
    1.  Sample 3D noise: `noise = tex3D(_3DNoise, i.uv).r` [S1, unofficial].
    2.  Compute rim inverse: `rimInv = pow(nv, 0.2)` [S1, unofficial].
    3.  Compute dither: `dither = saturate(frac(99999 * sin( _Time.y * (i.worldPos.x + i.worldPos.y))))` [S1, unofficial].
    4.  Blend noise with dither: `noise *= lerp(dither, 1, rimInv)` [S1, unofficial].
    5.  Get clip threshold: `clipThres = UNITY_ACCESS_INSTANCED_PROP(Props, _ClipThres)` [S1, unofficial].
    6.  Clip fragment: `clip(noise - clipThres)` [S1, unofficial].

5.  **Fragment Shader - Lighting Terms:**
    1.  Compute layer intensity: `layerIntensity = lerp(1, clipThres, _DepthContrast)` [S1, unofficial].
    2.  Compute diffuse term: `diffuseTerm = pow(nl, _DiffuseContrast - max(clipThres, noise))` [S1, unofficial].
    3.  Compute view term: `viewTerm = _ViewBrightenIntensity * pow(nv, _ViewBrightenContrast * (1 - clipThres))` [S1, unofficial].
    4.  Compute SSS term: `sssTerm = _SSSIntensity * pow(sss, _SSSContrast + max(clipThres, noise))` [S1, unofficial].
    5.  Assemble final factor:
        ```python
        finalFactor = 0
        if(_ApplyDiffuse): finalFactor += diffuseTerm
        if(_ApplySSS): finalFactor += sssTerm
        if(_ApplyShadow): finalFactor *= atten
        if(_ApplyViewBrighten): finalFactor = lerp(finalFactor, 1, viewTerm)
        finalFactor = saturate(layerIntensity * finalFactor)
        ```

6.  **Fragment Shader - Occlusion Mixing:**
    1.  Divide screen position xy by w: `i.screenPos_xyw_depth_01_z.xy /= i.screenPos_xyw_depth_01_z.w` [S1, unofficial].
    2.  Sample depth from depth normals texture: `depthOpaque01 = DecodeFloatRG(tex2D(_CameraDepthNormalsTexture, i.screenPos_xyw_depth_01_z.xy).zw)` [S1, unofficial].
    3.  Get fragment depth: `depthFrag01 = i.screenPos_xyw_depth_01_z.z` [S1, unofficial].
    4.  Compute depth difference: `depthDiff = saturate(depthOpaque01 - depthFrag01)` [S1, unofficial].
    5.  Smoothstep and power for occlusion: `depthDiff = pow(smoothstep(0, _OccludeeVisibleRange * 0.1, depthDiff), _OccludeeVisibility)` [S1, unofficial].
    6.  Compute alpha: `alpha = noise * depthDiff` [S1, unofficial].

7.  **Fragment Shader - Final Output:**
    1.  Compute final color: `finalColor = fixed4(_LightColor0.rgb * lerp(_ShadowColor, _BrightColor, finalFactor), alpha)` [S1, unofficial].
    2.  Apply fog: `UNITY_APPLY_FOG(i.fogCoord, finalColor)` [S1, unofficial].
    3.  Return color [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def saturate(x):
    return max(0.0, min(1.0, x))

def lerp(a, b, t):
    return a + t * (b - a)

def dot(v1, v2):
    return sum(a * b for a, b in zip(v1, v2))

def normalize(v):
    length = math.sqrt(sum(x * x for x in v))
    return [x / length for x in v] if length > 0 else v

def ComputeScreenPos(pos_clip):
    w = pos_clip[3]
    return [0.5 * (pos_clip[0] + w), 0.5 * (pos_clip[1] + w), pos_clip[2] / w, w]

def DecodeFloatRG(zw):
    return zw[0] + zw[1] * 65536.0

def smoothstep(edge0, edge1, x):
    t = saturate((x - edge0) / (edge1 - edge0))
    return t * t * (3.0 - 2.0 * t)

def render_cloud_fragment(vertex_pos, vertex_normal, vertex_uv, time, camera_pos, light_dir, depth_normals_tex, shadow_atten,
                          apply_diffuse, apply_sss, apply_shadow, apply_view_brighten,
                          noise_tiling, pos_offset, clip_thres, depth_contrast, diffuse_contrast, sss_range, sss_intensity, sss_contrast,
                          view_brighten_intensity, view_brighten_contrast, occludee_visibility, occludee_visible_range, bright_color, shadow_color, light_color):
    # Vertex Shader Steps
    displaced_pos = [vertex_pos[i] + vertex_normal[i] * pos_offset for i in range(3)]
    clip_pos = displaced_pos
    world_pos = displaced_pos
    world_normal = normalize(vertex_normal)
    screen_pos = ComputeScreenPos(clip_pos)
    frag_depth = screen_pos[2]
    uv = [vertex_pos[i] * 0.5 + 0.5 for i in range(3)]
    uv = [uv[i] * noise_tiling + time * 0.1 for i in range(3)]

    # Fragment Shader Steps
    normalW = world_normal
    lightDirW = normalize(light_dir)
    viewDirW = normalize([camera_pos[i] - world_pos[i] for i in range(3)])
    backLitDirW = [- (lightDirW[i] + (1.0 - sss_range) * normalW[i]) for i in range(3)]

    atten = shadow_atten

    nl = saturate((dot(normalW, lightDirW) + 0.5) / 1.5)
    nv = saturate(dot(normalW, viewDirW))
    sss = saturate(dot(normalW, backLitDirW))

    noise = 0.5
    rimInv = pow(nv, 0.2)
    dither = saturate(math.fmod(99999.0 * math.sin(time * (world_pos[0] + world_pos[1])), 1.0))
    noise = noise * lerp(dither, 1.0, rimInv)

    if noise < clip_thres:
        return None

    layerIntensity = lerp(1.0, clip_thres, depth_contrast)
    diffuseTerm = pow(nl, diffuse_contrast - max(clip_thres, noise))
    viewTerm = view_brighten_intensity * pow(nv, view_brighten_contrast * (1.0 - clip_thres))
    sssTerm = sss_intensity * pow(sss, sss_contrast + max(clip_thres, noise))

    finalFactor = 0.0
    if apply_diffuse: finalFactor += diffuseTerm
    if apply_sss: finalFactor += sssTerm
    if apply_shadow: finalFactor *= atten
    if apply_view_brighten: finalFactor = lerp(finalFactor, 1.0, viewTerm)
    finalFactor = saturate(layerIntensity * finalFactor)

    screenUV = [screen_pos[i] / screen_pos[3] for i in range(2)]
    depthOpaque01 = DecodeFloatRG(depth_normals_tex[screenUV])
    depthFrag01 = frag_depth
    depthDiff = saturate(depthOpaque01 - depthFrag01)
    depthDiff = pow(smoothstep(0.0, occludee_visible_range * 0.1, depthDiff), occludee_visibility)

    alpha = noise * depthDiff
    finalColor = [light_color[i] * lerp(shadow_color[i], bright_color[i], finalFactor) for i in range(3)] + [alpha]

    return finalColor
```

**Parameters:**
*   `_PosOffset`: Instanced half, default 0. Normal extrusion amount [S1, unofficial].
*   `_NoiseTiling`: Instanced half, range [0.1, 10], default 1. UV scaling [S1, unofficial].
*   `_UVSpeed`: Float, range [0, 1], default 0.1. UV flow speed [S1, unofficial].
*   `_ClipThres`: Instanced half, range [0, 1], default 0. Alpha clip threshold [S1, unofficial].
*   `_DepthContrast`: Float, range [0, 1], default 0.4. Layer intensity blending [S1, unofficial].
*   `_DiffuseContrast`: Float, range [1, 2], default 1.2. Diffuse exponent [S1, unofficial].
*   `_SSSRange`: Float, range [0, 1], default 1. SSS direction offset [S1, unofficial].
*   `_SSSIntensity`: Float, range [0, 1], default 0.8. SSS intensity [S1, unofficial].
*   `_SSSContrast`: Float, range [0, 1], default 0.2. SSS exponent offset [S1, unofficial].
*   `_ViewBrightenIntensity`: Float, range [0, 1], default 0.2. View brightening intensity [S1, unofficial].
*   `_ViewBrightenContrast`: Float, range [1, 10], default 2. View brightening exponent [S1, unofficial].
*   `_3DNoise`: 3D texture sampler [S1, unofficial].
*   `_OccludeeVisibility`: Float, range [0.01, 1], default 0. Occlusion visibility strength [S1, unofficial].
*   `_OccludeeVisibleRange`: Float, range [0, 1], default 0.1. Occlusion visible range [S1, unofficial].
*   `_BrightColor`: Color, default (1,1,1). Lit albedo [S1, unofficial].
*   `_ShadowColor`: Color, default (0,0,0). Shadow albedo [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Light Leaking:** The modified `nl` calculation `saturate((dot(normalW, lightDirW) + 0.5) / 1.5)` prevents light from leaking into the back of the volume by shifting and scaling the cosine term [S1, unofficial].
*   **Depth Precision:** `SV_POSITION` input in the fragment shader cannot be used directly for clip-space Z because xy are screen pixel coordinates and zw meaning is undocumented. `ComputeScreenPos` and `COMPUTE_DEPTH_01` must be used in the vertex shader instead [S1, unofficial].
*   **Occlusion Requirements:** Uses `_CameraDepthNormalsTexture` for occlusion depth, which requires opaque objects (`RenderType = "Opaque"`). Alternative `_CameraDepthTexture` requires `Queue <= 2500` and `ShadowCaster` pass [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** O(N) per fragment, where N is the number of cloud layers. Each layer requires a 3D texture sample, lighting calculations, and depth texture sampling [S1, unofficial].
*   **Memory Complexity:** O(L) for instanced properties, where L is the number of layers. Requires `_CameraDepthNormalsTexture` which adds memory bandwidth pressure [S1, unofficial].
*   **Measured Performance:** Performance scales linearly with the number of layers and resolution. The use of instanced rendering (`DrawMeshInstanced`) reduces CPU overhead compared to individual mesh draws [S1, unofficial].
*   **Strengths:** Real-time occlusion with scene geometry, visually rich lighting model (SSS, view brightening), efficient instancing [S1, unofficial].
*   **Limitations:** Hard edges from alpha clipping (mitigated by dithering), requires opaque geometry for occlusion, potential overdraw if layers are not sorted or culled properly [S1, unofficial].
*   **When to Use:** Real-time cloud rendering in games where interaction with scene geometry is desired [S1, unofficial].
*   **When Not to Use:** Offline rendering requiring physically accurate volumetric scattering, or scenes with no opaque geometry for occlusion [S1, unofficial].

## Background
Developed as part of the VolumeCloud project [S1, unofficial]. It builds on the techniques described in [Cloud Fragment Shader (3D Noise Volume Rendering)](16861-cloud-fragment-shader-3d-noise-volume-rendering.md) by adding occlusion and instancing.

## Sources
[S1] ShuchangXu/VolumeCloud, https://github.com/ShuchangXu/VolumeCloud, fetched 2026-10-26 (unofficial)
