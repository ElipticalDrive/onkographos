# Temporal GI Accumulation with Reprojection

Also called: RT variant GI, Reprojected GI

## Overview
This method accumulates hardware ray-traced indirect illumination over time by reprojecting the previous frame's GI buffer into the current frame, reducing noise and convergence time for dynamic scenes [S1, unofficial]. It differs from [Hardware Ray Tracing Global Illumination](3648-hardware-ray-tracing-global-illumination.md) by adding temporal history blending and from [Dynamic Diffuse Global Illumination (DDGI)](8142-dynamic-diffuse-global-illumination-ddgi.md) by relying on per-pixel reprojection rather than sparse probe caching for temporal stability [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Current frame camera state: `world_origin`, `prev_origin`, `prev_forward`, `prev_right`, `prev_up`, `tan_half_fov`, `resolution` (x, y), `GI_ENABLE`, `GI_PROBE_MODE`, `reproject_lighting`, `GI_MAX_T`, `GI_STRENGTH`, `REPROJ_EPS2` [S1, unofficial].
- Hit distance `t` from the primary ray [S1, unofficial].
- Surface shading point `p` (world space), normal `n`, view vector `v` [S1, unofficial].
- Previous frame G-buffer position buffer: `light_in` (2D texture storing world-space positions) [S1, unofficial].
- Previous frame GI buffer: `gi_in` (2D texture of `f32`) [S1, unofficial].
- Output buffer: `gi_out` (2D storage texture of `rgba32float`) [S1, unofficial].

**Data Structures:**
- `gi_in`: `texture_2d<f32>` bound at `@group(1) @binding(3)` [S1, unofficial].
- `gi_out`: `texture_storage_2d<rgba32float, write>` bound at `@group(1) @binding(4)` [S1, unofficial].
- `light_in`: 2D texture storing previous frame G-buffer positions, accessed via `textureLoad` [S1, unofficial].

**Numbered Steps:**
1. **Early Exit:** If `GI_ENABLE < 0.5` or `t >= GI_MAX_T`, store `vec4<f32>(0.0, 0.0, 0.0, 1.0)` to `gi_out` and return `0.0` [S1, unofficial].
2. **Fade Factor:** Calculate a distance-based fade factor to prevent artifacts at the maximum ray distance [S1, unofficial].
3. **Probe Mode Branch:** If `GI_PROBE_MODE > 0.5`, sample irradiance probes, scale by strength and fade, store the result to `gi_out`, and return immediately [S1, unofficial].
4. **Per-Pixel Ray Trace:** Otherwise, compute a fresh indirect sample using hardware ray tracing and scale by the fade factor [S1, unofficial].
5. **Reprojection Trigger:** If `camera.reproject_lighting > 0.5`, attempt temporal reprojection [S1, unofficial].
6. **Coordinate Transformation:** Calculate the relative hit position, the displacement vector from the previous camera origin, and the depth along the previous forward vector [S1, unofficial].
7. **NDC Projection:** If depth is positive, project the displacement to Normalized Device Coordinates using the previous camera's right/up vectors, field of view, and aspect ratio [S1, unofficial].
8. **UV Conversion:** Convert NDC to screen UV coordinates [S1, unofficial].
9. **Position Validation:** If the UV is within `[0, 1)`, load the previous frame's G-buffer position and compare it to the current hit position [S1, unofficial].
10. **History Blending:** If the position difference is within the squared epsilon threshold, load the previous frame's GI and blend it with the current sample using a fixed history weight [S1, unofficial].
11. **Store Result:** Store the final accumulated value to `gi_out` as `vec4<f32>(acc, 1.0)` and return it [S1, unofficial].

**Formulas:**
- Fade factor: $fade = 1.0 - \text{smoothstep}(GI\_MAX\_T \times 0.6, GI\_MAX\_T, t)$ [S1, unofficial].
- Relative hit position: $hitpos\_rel = p - camera.world\_origin$ [S1, unofficial].
- Displacement vector: $d = p - camera.prev\_origin$ [S1, unofficial].
- Depth: $pz = \text{dot}(d, camera.prev\_forward)$ [S1, unofficial].
- Aspect ratio: $aspect = camera.resolution.x / camera.resolution.y$ [S1, unofficial].
- NDC coordinates: $ndc = \left( \frac{\text{dot}(d, camera.prev\_right)}{pz \times camera.tan\_half\_fov \times aspect}, \frac{\text{dot}(d, camera.prev\_up)}{pz \times camera.tan\_half\_fov} \right)$ [S1, unofficial].
- Screen UV: $uvp = (ndc.x \times 0.5 + 0.5, 0.5 - ndc.y \times 0.5)$ [S1, unofficial].
- Pixel coordinates: $pc = \text{vec2<i32>}(uvp \times camera.resolution)$ [S1, unofficial].
- Position delta: $dpos = g.xyz - hitpos\_rel$ [S1, unofficial].
- History blend: $acc = \text{mix}(acc, prev, 0.9)$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dot(a, b): return sum(x*y for x,y in zip(a,b))
def mix(a, b, t): return a + t*(b-a)
def smoothstep(edge0, edge1, x):
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3 - 2 * t)
def vec2(x, y): return (x, y)
def vec3(x, y, z): return (x, y, z)
def vec4(x, y, z, w): return (x, y, z, w)

def indirect_light(p, n, v, t, camera, gi_in, light_in, gi_out, seed):
    if camera.GI_ENABLE < 0.5 or t >= camera.GI_MAX_T:
        gi_out.store(vec4(0.0, 0.0, 0.0, 1.0))
        return 0.0
    
    fade = 1.0 - smoothstep(camera.GI_MAX_T * 0.6, camera.GI_MAX_T, t)
    
    if camera.GI_PROBE_MODE > 0.5:
        gi = sample_probes(p, n, v) * (camera.GI_STRENGTH * fade)
        gi_out.store(vec4(gi, 1.0))
        return gi
        
    acc = rt_gather_indirect(p, n, seed) * fade
    
    if camera.reproject_lighting > 0.5:
        hitpos_rel = p - camera.world_origin
        d = p - camera.prev_origin
        pz = dot(d, camera.prev_forward)
        
        if pz > 0.01:
            aspect = camera.resolution.x / camera.resolution.y
            ndc_x = dot(d, camera.prev_right) / (pz * camera.tan_half_fov * aspect)
            ndc_y = dot(d, camera.prev_up) / (pz * camera.tan_half_fov)
            uvp = vec2(ndc_x * 0.5 + 0.5, 0.5 - ndc_y * 0.5)
            
            if 0.0 <= uvp.x < 1.0 and 0.0 <= uvp.y < 1.0:
                pc = vec2(int(uvp.x * camera.resolution.x), int(uvp.y * camera.resolution.y))
                g = light_in.load(pc, 0)
                dpos = g.xyz - hitpos_rel
                
                if dot(dpos, dpos) < camera.REPROJ_EPS2:
                    prev = gi_in.load(pc, 0).rgb
                    acc = mix(acc, prev, 0.9)
                    
    gi_out.store(vec4(acc, 1.0))
    return acc

def rt_gather_indirect(p, n, seed):
    # [G] Standard hardware ray-traced indirect illumination gather from p along hemisphere around n.
    # Implementation details not provided in the sources.
    return vec3(0.0)

def sample_probes(p, n, v):
    # [G] Standard irradiance probe lookup and SH evaluation at p.
    # Implementation details not provided in the sources.
    return vec3(0.0)
```

**Parameters:**
- `GI_ENABLE`: Pipeline-override toggle. `1.0` (default) enables GI; `0.0` disables it for performance comparisons [S1, unofficial].
- `GI_PROBE_MODE`: Toggle between probe cache (`1.0`) and legacy per-pixel bounce ray (`0.0`) [S1, unofficial].
- `GI_MAX_T`: Maximum ray distance for GI [S1, unofficial].
- `GI_STRENGTH`: Multiplier for probe-based GI [S1, unofficial].
- `REPROJ_EPS2`: Squared epsilon for position matching during reprojection. Value not explicitly given in the sources [S1, unofficial].
- Blend factor: `0.9` (90% history, ~10-frame convergence) [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Probe Mode Return:** When `GI_PROBE_MODE > 0.5`, the function returns the probe sample immediately, skipping the reprojection step [S1, unofficial].
- **Reprojection Skip:** If the position match fails due to occlusion changes, object motion, or depth discontinuities, the blending step is skipped and the fresh ray-traced sample is used [S1, unofficial].
- **Zero Depth:** If $pz \le 0.01$, reprojection is skipped to avoid division by zero or invalid projections [S1, unofficial].
- **Out of Bounds UV:** If the projected UV is outside $[0, 1)$, reprojection is skipped [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1, unofficial].
- **Memory Complexity:** Not given in the sources [S1, unofficial].
- **Measured Performance:** Not given in the sources [S1, unofficial].
- **Scaling:** Not given in the sources [S1, unofficial].
- **Strengths:** Not given in the sources [S1, unofficial].
- **Limitations:** Not given in the sources [S1, unofficial].
- **When to use:** Not given in the sources [S1, unofficial].
- **When not to use:** Not given in the sources [S1, unofficial].

## Background
This method is implemented in the `voxelG` project by mstampfli [S1, unofficial]. It is part of a real-time global illumination pipeline that uses hardware ray tracing cores for indirect lighting [S1, unofficial]. The approach combines per-pixel ray tracing with temporal accumulation to improve visual quality [S1, unofficial].

## Sources
[S1] mstampfli/voxelG, https://github.com/mstampfli/voxelG, fetched 2026-10-24 (unofficial)
