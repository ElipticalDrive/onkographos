# Dynamic Volume Raycasting with Accumulated Shading

Also called: Dynamic Volume Raycasting (Accumulated Shading), MarchPS_OUT RaymarchPS, Méthode de Scharsach, RayCast.fx accumulatedShading, Scharsach Ray-Casting, accumulatedShading

## Overview
Dynamic Volume Raycasting with Accumulated Shading is a GPU-based volume rendering technique that performs front-to-back alpha blending and shading accumulation within a fragment shader using dynamic branching [S1, unofficial]. It extends Krüger’s method by leveraging Shader Model 3.0 features to iterate along rays inside the fragment shader, enabling early ray termination based on accumulated opacity [S1, unofficial]. Unlike static volume rendering, this method supports dynamic volumes composed of overlapping spherical sources, updating the density field via a compute shader before rendering [S2, unofficial]. The complete rendering pipeline executes in four passes to allow navigation and compositing with standard surface geometry, while the core ray accumulation itself runs in a single pass [S1, unofficial].

## How it works
The complete rendering pipeline executes in four passes to allow navigation and compositing with standard surface geometry, while the core ray accumulation runs in a single pass within the fragment shader [S1, unofficial]. The core rendering logic is contained in the `accumulatedShading` function.

### Inputs and Outputs
**Inputs:**
*   `eyeray`: A ray structure containing origin `o` (float4) and direction `d` (float4) [S2, unofficial].
*   `f2NearFar`: A float2 containing the near (`x`) and far (`y`) t-values of the ray intersection with the volume bounding box in texture space [S2, unofficial].
*   `ray_len`: The length of the ray used to scale `f2NearFar` to world space [S2, unofficial].
*   `f2MinMaxDen`: A float2 containing the minimum and maximum density values to consider for rendering [S2, unofficial].
*   `cb_f2MinMaxDensity`: A float2 containing the transfer function’s density range [S2, unofficial].
*   `VOXEL_SIZE`: A constant defining the physical size of a voxel [S2, unofficial].
*   `volume_tex`: A 3D texture resource storing the volume data [S2, unofficial].
*   `view_matrix`: A 4x4 view matrix for depth calculation [S2, unofficial].

**Outputs:**
*   `outColor`: The accumulated color (float4) [S2, unofficial].
*   `outDepth`: The depth of the first surface entry (float) [S2, unofficial].

### Data Structures
*   **Volume Data Texture (`tex_DataVolume`)**: `RWTexture3D<float4>` [S2, unofficial].
    *   `x`: Accumulated density.
    *   `yzw`: Normalized color vector [S2, unofficial].
*   **Ball Info Buffer**: A constant buffer (`cbuffer`) containing `float4 balls[MAX_BALLS]` [S2, unofficial].
    *   `xyz`: Center of the sphere.
    *   `w`: Radius parameter used in the `Ball` density calculation [S2, unofficial].
*   **Ball Color Buffer**: An array `ballsCol[MAX_BALLS]` of `float3` [S2, unofficial].

### Compute Shader Update (Dynamic Volume Generation)
Before raycasting, the volume density field is updated based on a list of dynamic spherical sources [S2, unofficial].

1.  Initialize `field` to `float4(0, 1, 1, 1)` for each voxel [S2, unofficial].
2.  Iterate through all balls `i` from `0` to `numOfBalls - 1`:
    *   Calculate density contribution using a distance-based falloff function `Ball(currentPos, balls[i].xyz, balls[i].w)` [S2, unofficial].
    *   Add `density` to `field.x` [S2, unofficial].
    *   Add color contribution: `ballsCol[i].xyz * pow(density, 3) * 1000` to `field.yzw` [S2, unofficial].
3.  Normalize `field.yzw` [S2, unofficial].
4.  Store `field` in `tex_DataVolume` at the current compute shader thread ID [S2, unofficial].

### Ray Initialization
1.  Set ray origin `eyeray.o` to `cb_f4ViewPos` [S2, unofficial].
2.  Calculate ray direction `eyeray.d` from the camera origin to the pixel position `input.Pos` [S2, unofficial].
3.  Normalize `eyeray.d.xyz` [S2, unofficial].
4.  **Pitfall Handling**: If any component of the normalized direction is exactly `0.0`, replace it with `1e-15` to prevent division by zero in subsequent intersection calculations [S2, unofficial].
5.  Load `f2NearFar` from the `g_srvFarNear` resource at index `input.Tex` [S2, unofficial].
6.  Multiply `f2NearFar` by the ray length `len` to convert from texture space to world space t-values [S2, unofficial].

### Ray Marching Loop (Fragment Shader)
The following pseudocode implements the core accumulation loop [S2, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def accumulatedShading(eyeray_o, eyeray_d, f2NearFar, ray_len, f2MinMaxDen, density_range, volume_tex, view_matrix, voxel_size):
    bFirstEnter = True
    f2NearFar_world = [f2NearFar[0] * ray_len, f2NearFar[1] * ray_len]
    Pnear = eyeray_o + eyeray_d * f2NearFar_world[0]
    Pfar = eyeray_o + eyeray_d * f2NearFar_world[1]

    P = Pnear
    t = f2NearFar_world[0]
    tSmallStep = 0.8 * voxel_size
    PsmallStep = eyeray_d * tSmallStep

    field_now = volume_tex.sample(local2tex(P), 0)[0]

    src = [0.0, 0.0, 0.0, 0.0]
    dst = [0.0, 0.0, 0.0, 0.0]
    outDepth = 0.0

    while t <= f2NearFar_world[1]:
        texCoord = local2tex(P)
        Field = volume_tex.sample(texCoord, 0)

        if f2MinMaxDen[0] <= Field[0] <= f2MinMaxDen[1]:
            if bFirstEnter:
                outDepth = (view_matrix[2][0]*P[0] + view_matrix[2][1]*P[1] + view_matrix[2][2]*P[2] + view_matrix[2][3]) / 10.0
                bFirstEnter = False

            opacity = transferFunction(Field[0], density_range)

            src[3] = opacity * 0.25
            src[0] = Field[1] * src[3]
            src[1] = Field[2] * src[3]
            src[2] = Field[3] * src[3]

            dst[0] = (1.0 - dst[3]) * src[0] + dst[0]
            dst[1] = (1.0 - dst[3]) * src[1] + dst[1]
            dst[2] = (1.0 - dst[3]) * src[2] + dst[2]
            dst[3] = (1.0 - dst[3]) * src[3] + dst[3]

            if dst[3] >= 0.95:
                break

        P = P + PsmallStep
        t = t + tSmallStep

    outColor = [dst[0] * dst[3], dst[1] * dst[3], dst[2] * dst[3], dst[3]]
    return outColor, outDepth

def local2tex(P):
    inv_vol_size = [1.0 / voxel_size, 1.0 / voxel_size, 1.0 / voxel_size]
    uv = [P[0] * inv_vol_size[0] + 0.5, P[1] * inv_vol_size[1] + 0.5, P[2] * inv_vol_size[2] + 0.5]
    uv[1] = 1.0 - uv[1]
    return uv

def transferFunction(density, density_range):
    denom = density_range[1] - density_range[0]
    if denom == 0:
        opacity = 0.0
    else:
        opacity = (density - density_range[0]) / denom
    p2 = opacity * opacity + 0.02
    p4 = p2 * p2
    return p4 * 0.3 + p2 * 0.1 + opacity * 0.15
```

### Parameters
*   `tSmallStep`: `0.8 * VOXEL_SIZE` [S2, unofficial].
*   Early Termination Threshold: `0.95` for accumulated opacity `dst.a` [S2, unofficial].
*   Transfer Function Scaling: Output is multiplied by `0.25` before blending [S2, unofficial].

### Edge Cases and Pitfalls
*   **Zero Division**: Ray direction components set to `0.0` are replaced with `1e-15` [S2, unofficial].
*   **Depth Scaling**: The depth output is divided by `10.0`, which is a specific implementation detail that may require adjustment for different scene scales [S2, unofficial].
*   **Density Range Division**: The transfer function divides by the density range difference; a zero denominator must be guarded against [G].

## Operating characteristics
*   **Time Complexity**: Linear with respect to the number of steps along the ray, which depends on the volume thickness and step size [S2, unofficial].
*   **Memory Complexity**: O(N) for the volume texture, where N is the number of voxels [S2, unofficial].
*   **Performance**: Performance is significantly impacted by the volume data size due to the rasterization of support primitives required for the four-pass structure [S1, unofficial].
*   **Scalability**: The method does not scale well with large volume data sizes [S1, unofficial].
*   **Strengths**: Supports dynamic volumes, single-pass accumulation, and correct compositing with surface geometry [S1, unofficial].
*   **Limitations**: Poor scalability with data volume and reliance on Shader Model 3.0 dynamic branching [S1, unofficial].

## Background
The method was introduced by Scharsach in 2005 as an extension of Krüger’s raycasting method [S1, unofficial]. It leverages Shader Model 3.0 features, specifically dynamic branching, to perform accumulation in a single pass within the fragment shader [S1, unofficial]. The technique is designed for interactive exploration of procedural volumes and allows navigation within the volume data [S1, unofficial].

## Sources
[S1] Représentation et algorithmes pour l'exploration interactive de volumes procéduraux étendus et détaillés, https://inria.hal.science/inria-00598406v1, fetched 2026-10-26 (unofficial)
[S2] pengliu916/DynamicVolumeRayCasting, https://github.com/pengliu916/DynamicVolumeRayCasting, fetched 2026-10-26 (unofficial)
