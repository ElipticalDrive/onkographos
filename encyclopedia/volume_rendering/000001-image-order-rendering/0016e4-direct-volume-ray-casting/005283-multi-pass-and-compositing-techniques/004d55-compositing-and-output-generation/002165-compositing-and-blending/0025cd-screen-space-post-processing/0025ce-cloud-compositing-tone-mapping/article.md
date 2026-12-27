# Cloud Compositing & Tone Mapping

Also called: ACES tone mapping, ACES-like Tone Mapping and Gamma Encoding, sky/ground/cloud blending

## Overview
Cloud Compositing & Tone Mapping is a screen-space post-processing pass that blends pre-resolved volumetric cloud radiance and transmittance with sky and ground backgrounds, applies ACES tone mapping, and converts the result to sRGB gamma for display [S1, unofficial]. It differs from its sibling [Frustum Raycasting and Blending](3465-frustum-raycasting-and-blending.md) by operating on a fully resolved cloud texture rather than performing ray marching in the post-pass, and from [HDR Post-Processing Pipeline](4633-hdr-post-processing-pipeline.md) by specifically handling the cloud-specific background synthesis and appearance encoding [S1, S2, unofficial].

## How it works
**Inputs and Outputs:**
The method takes a full-screen quad as input [G]. The primary input texture is `uClouds` (a `sampler2D`) containing resolved cloud radiance in the RGB channels and transmittance in the Alpha channel [S1, unofficial]. Additional inputs include `uCloudDepth` (a `sampler2D`) for ray reconstruction, `uInvViewProj` (a `mat4` inverse view-projection matrix), `uCamPos` (camera position), `uSunDir` (sun direction), and `uShape` (a debug-only `sampler3D`) [S1, unofficial]. The output is `outColor` (a `vec4` at location 0) [S1, unofficial].

**Data Structures:**
- `uClouds`: `sampler2D`. Layout: RGB = Cloud Radiance, A = Cloud Transmittance (opacity) [S1, unofficial].
- `uCloudDepth`: `sampler2D`. Layout: Used for ray reconstruction [S1, unofficial].
- `uInvViewProj`: `mat4`. Column-major inverse view-projection matrix [S1, unofficial].
- `uCamPos`: `vec3`. Camera world position [S1, unofficial].
- `uSunDir`: `vec3`. Normalized sun direction vector [S1, unofficial].
- `uShape`: `sampler3D`. Debug texture only [S1, unofficial].

**Steps:**

1.  **Ray Direction Reconstruction:**
    Compute the view ray direction in world space using the inverse view-projection matrix and the current fragment's normalized device coordinates (NDC) [S1, unofficial].
    Let $vUv$ be the texture coordinate in $[0, 1]$ [S1, unofficial].
    $$ ndc = 2.0 \cdot vUv - 1.0 $$
    $$ p_{near} = uInvViewProj \cdot [ndc.x, ndc.y, -1.0, 1.0]^T $$
    $$ p_{far} = uInvViewProj \cdot [ndc.x, ndc.y, 1.0, 1.0]^T $$
    $$ rd = \text{normalize}\left(\frac{p_{far}.xyz}{p_{far}.w} - \frac{p_{near}.xyz}{p_{near}.w}\right) $$
    [S1, unofficial]

2.  **Background Synthesis:**
    Determine if the ray points below the horizon [S1, unofficial]. If the camera is above ground and the ray points below the horizon, compute the ground color [S1, unofficial]. Otherwise, compute the sky color [S1, unofficial].
    -   **Ground Color:** Computed using a checkerboard pattern and exponential fog [S1, unofficial].
    -   **Sky Color:** Computed using a sunset gradient and a sun disc/glow model [S1, unofficial].
    Let $C_{bg}$ be the resulting background color [S1, unofficial].

3.  **Cloud Sampling and Compositing:**
    Sample the cloud texture at the current UV coordinate [S1, unofficial].
    $$ C_{cloud} = \text{texture}(uClouds, vUv) $$
    Composite the cloud radiance with the background using the cloud's alpha (transmittance/opacity) [S1, unofficial]. The formula provided in the source is:
    $$ C_{final} = C_{bg} \cdot C_{cloud}.a + C_{cloud}.rgb $$
    [S1, unofficial]

4.  **Tone Mapping and Gamma Encoding:**
    Apply ACES tone mapping as defined by the method's appearance encoding functions [S2, unofficial]. The provided code snippet applies a gamma correction step for the final output:
    $$ outColor = \text{pow}(C_{final}, \frac{1}{2.2}) $$
    [S1, unofficial]

**Formulas for Appearance Decode/Encode:**
The method uses a piecewise function to approximate appearance encoding/decoding [S2, unofficial].

*   **Decode (Linear Light from Display-Encoded):**
    Let $d$ be the display-encoded value.
    $$ L = \begin{cases} \frac{d}{12.92} & \text{if } d < 0.04045 \\ \left(\frac{d + 0.055}{1.055}\right)^{2.4} & \text{otherwise} \end{cases} $$
    Combined form: $L = \text{mix}\left(\left(\frac{d + 0.055}{1.055}\right)^{2.4}, \frac{d}{12.92}, d \le 0.04045\right)$ [S2, unofficial].

*   **Encode (Display-Encoded from Linear Light):**
    Let $c$ be the linear light value.
    $$ D = \begin{cases} 12.92 \cdot c & \text{if } c \le 0.0031308 \\ 1.055 \cdot c^{1/2.4} - 0.055 & \text{otherwise} \end{cases} $$
    Combined form: $D = \text{mix}(1.055 c^{1/2.4} - 0.055, 12.92 c, c \le 0.0031308)$, clamped to $[0, 1]$ [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Inputs: vUv (vec2), uClouds (sampler2D), uInvViewProj (mat4), uCamPos (vec3), uSunDir (vec3)
# Outputs: outColor (vec4)
# Standard operations: vec4, vec3, normalize, texture, pow, mix are assumed standard graphics/math primitives [G]

def main(vUv, uClouds, uInvViewProj, uCamPos, uSunDir):
    # 1. Ray Direction Reconstruction
    ndc = vUv * 2.0 - 1.0
    p_near = uInvViewProj * vec4(ndc.x, ndc.y, -1.0, 1.0)
    p_far = uInvViewProj * vec4(ndc.x, ndc.y, 1.0, 1.0)
    ray_dir = normalize((p_far.xyz / p_far.w) - (p_near.xyz / p_near.w))

    # 2. Background Synthesis
    # Determine if ray points below horizon and camera is above ground [S1, unofficial]
    # Exact horizon check logic not provided in sources [G]
    is_below_horizon = ray_dir.y < 0.0  # Simplified condition [G]

    if is_below_horizon:
        # Compute ground color with checkerboard and exponential fog [S1, unofficial]
        # Exact math not provided in sources [G]
        bg_color = vec3(0.0)
    else:
        # Compute sky color with sunset gradient and sun disc/glow [S1, unofficial]
        # Exact math not provided in sources [G]
        bg_color = vec3(0.0)

    # 3. Cloud Sampling and Compositing
    clouds = texture(uClouds, vUv)
    final_color = bg_color * clouds.a + clouds.rgb

    # 4. Tone Mapping and Gamma Encoding
    # Apply ACES tone mapping per definition [S2, unofficial]
    # Apply gamma correction step from code snippet [S1, unofficial]
    out_color = pow(final_color, vec3(1.0 / 2.2))

    return vec4(out_color, 1.0)
```

**Parameters:**
-   `uClouds`: `sampler2D` containing resolved cloud radiance (RGB) and transmittance (A) [S1, unofficial].
-   `uCloudDepth`: `sampler2D` containing cloud pass depth for ray reconstruction [S1, unofficial].
-   `uInvViewProj`: `mat4` inverse view-projection matrix [S1, unofficial].
-   `uCamPos`: `vec3` camera position [S1, unofficial].
-   `uSunDir`: `vec3` sun direction [S1, unofficial].
-   `uShape`: `sampler3D` debug-only texture [S1, unofficial].
-   Threshold for linear segment in decode: $0.04045$ [S2, unofficial].
-   Exponent for power segment in decode: $2.4$ [S2, unofficial].
-   Threshold for power segment in encode: $0.0031308$ [S2, unofficial].
-   Exponent for power segment in encode: $1/2.4$ [S2, unofficial].

**Edge Cases and Pitfalls:**
-   **Debug Mode:** In debug mode, the 3D shape texture `uShape` is sliced through using the camera's X position as the Z-slice: `texture(uShape, vec3(vUv, fract(uCamPos.x * 0.0001)))` [S1, unofficial].
-   **Precision:** The appearance encoding uses specific thresholds ($0.04045$, $0.0031308$) and exponents ($2.4$, $1/2.4$) which must be implemented precisely to avoid banding or incorrect color mapping [S2, unofficial].
-   **Horizon Detection:** The exact logic for determining if a ray points "below horizon" is not explicitly defined in the source notes beyond the condition check, requiring implementation based on camera orientation and world space definitions [S1, unofficial].

## Subtopics

### [ACES Filmic Tone Mapping](4228-aces-filmic-tone-mapping.md)
ACES Filmic Tone Mapping is a filmic tone mapping function that compresses HDR color into $[0, 1]$ using a characteristic shoulder curve to prevent highlight clipping. It differs from simple Reinhard tonemapping by providing a non-linear highlight roll-off rather than a basic division. It builds on [Cloud Compositing & Tone Mapping](3628-cloud-compositing-tone-mapping.md).

### [Tonemapping and Gamma Correction](5076-tonemapping-and-gamma-correction.md)
Tonemapping and Gamma Correction is the final image processing stage that converts high dynamic range (HDR) linear radiance values into a low dynamic range (LDR) image suitable for display. It differs from its sibling [ACES Filmic Tone Mapping](4228-aces-filmic-tone-mapping.md) by using a parameterized pipeline of exposure scaling, exponential compression, and gamma encoding rather than a perceptual filmic curve. This method ensures the final image fits within the displayable range while correcting for monitor gamma and shadow purity.

### Temporal Reprojection
A post-processing pass that performs temporal reprojection on the half-resolution cloud result [S3, unofficial].
**Inputs:** Color buffer and velocity buffer from the previous two frames [S3, unofficial].
**Outputs:** Color, emission (for bloom), and god rays [S3, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
The method is a screen-space post-processing pass, implying $O(N)$ complexity with respect to the number of pixels, where $N$ is the screen resolution [G]. It involves texture sampling, basic arithmetic, and matrix multiplication for ray reconstruction [G]. The use of temporal reprojection in variants suggests a half-resolution input for the cloud pass, reducing computational cost by a factor of 4 for the cloud sampling step [S3, unofficial].

**Measured Performance:**
Specific performance metrics are not provided in the sources, though benchmark timings for "clouds" and "resolve" passes indicate the compositing step is part of the overall pipeline's performance profile [S1, unofficial].

**Scaling:**
The method scales with screen resolution [G]. The temporal reprojection variant operates on half-resolution, offering a performance benefit at the cost of potential temporal artifacts if not properly handled [S3, unofficial].

**Strengths and Limitations:**
Not given in the sources.

**When to Use:**
Not given in the sources.

**When Not to Use:**
Not given in the sources.

## Background
The method originates from implementations of volumetric cloud rendering in real-time graphics, specifically those involving screen-space post-processing techniques [S1, S3, unofficial]. It is part of a broader pipeline that includes cloud resolution, shadow casting, and temporal reprojection [S3, unofficial]. The appearance encoding/decoding uses a piecewise function approximating standard transfer characteristics [S2, unofficial].

## Sources
[S1] harkawataryan/Volumetric-Cloud-Renderer, https://github.com/harkawataryan/Volumetric-Cloud-Renderer, fetched 2026-10-27 (unofficial)
[S2] aivv73/bend-voxel, https://github.com/aivv73/bend-voxel, fetched 2026-10-28 (unofficial)
[S3] [volumetric-clouds-v2][RenderEngine] 1:1 复刻 NadirRoGue/RenderEngine 体积云, https://github.com/ruochenhua/AetherEngine/issues/139, fetched 2026-10-28 (unofficial)
