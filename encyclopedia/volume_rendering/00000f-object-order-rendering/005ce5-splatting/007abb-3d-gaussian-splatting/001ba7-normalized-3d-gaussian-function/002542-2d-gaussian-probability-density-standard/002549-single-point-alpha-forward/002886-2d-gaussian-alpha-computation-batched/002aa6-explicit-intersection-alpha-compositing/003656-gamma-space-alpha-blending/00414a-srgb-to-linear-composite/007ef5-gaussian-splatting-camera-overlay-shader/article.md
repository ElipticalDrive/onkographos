# Gaussian Splatting Camera Overlay Shader

Also called: Full-screen compositing pass for Gaussian splatting

## Overview
This method is a full-screen compositing pass that blends pre-rendered Gaussian splatting color and depth buffers onto the main camera's background, supporting stereo VR rendering [S1, unofficial]. It differs from standard alpha blending by using a depth comparison against the main camera's depth buffer to determine occlusion, ensuring splats are correctly hidden behind scene geometry [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** `_MainTex` (2D background color texture), `_GaussianSplattingTexLeftEye` and `_GaussianSplattingTexRightEye` (2D splat color textures), `_GaussianSplattingDepthTexLeftEye` and `_GaussianSplattingDepthTexRightEye` (2D splat depth textures), `_CameraDepthTexture` (2D camera depth texture), `_Scale` (float multiplier, default 1.0), and `unity_StereoEyeIndex` (integer eye selector) [S1, unofficial].
*   **Outputs:** Final color buffer (RGBA) for the current eye [S1, unofficial].

**Data Structures:**
The shader defines properties for `_MainTex`, `_Scale`, and four stereo texture samplers for color and depth per eye [S1, unofficial]. No custom data structures are defined beyond standard texture samplers [G].

**Steps:**
1. Vertex shader maps a full-screen quad to clip space and initializes stereo vertex output [S1, unofficial].
2. Fragment shader reads `unity_StereoEyeIndex` to select left or right eye textures [S1, unofficial].
3. Fragment shader samples the corresponding Gaussian splatting color texture into `gcol` and depth texture into `gdepth` [S1, unofficial].
4. Fragment shader multiplies `gdepth` by the `_Scale` parameter [S1, unofficial].
5. Fragment shader samples the main camera depth texture and converts it to linear eye space depth using `LinearEyeDepth`, storing it as `cam_depth` [S1, unofficial].
6. Fragment shader samples the background texture using `UNITY_SAMPLE_SCREENSPACE_TEXTURE` with stereo UV adjustment to get `col` [S1, unofficial].
7. Fragment shader compares `gdepth` against `cam_depth`; if `gdepth < cam_depth`, returns alpha-blended color, else returns background `col` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def gaussian_splatting_overlay_shader(uv, unity_stereo_eye_index, scale,
                                     splat_color_left, splat_color_right,
                                     splat_depth_left, splat_depth_right,
                                     camera_depth_texture, main_tex):
    # 1. Select eye textures
    if unity_stereo_eye_index == 0:
        splat_color_tex = splat_color_left
        splat_depth_tex = splat_depth_left
    else:
        splat_color_tex = splat_color_right
        splat_depth_tex = splat_depth_right

    # 2. Sample splat color and depth
    # Unity-specific texture sampling not given in sources
    gcol = splat_color_tex[uv]
    gdepth = splat_depth_tex[uv][0]

    # 3. Scale splat depth
    gdepth *= scale

    # 4. Sample camera depth and convert to linear eye space
    # Unity-specific texture sampling and depth conversion not given in sources
    cam_depth_raw = camera_depth_texture[uv][0]
    cam_depth = cam_depth_raw  # LinearEyeDepth conversion not given in sources

    # 5. Sample background color
    # Unity-specific screen-space sampling with stereo UV adjustment not given in sources
    col = main_tex[uv]

    # 6. Depth comparison and blending
    if gdepth < cam_depth:
        return gcol * gcol.a + col * (1.0 - gcol.a)
    else:
        return col
```

**Parameters:**
*   `_Scale`: Float multiplier for splatting depth. Default: 1.0 [S1, unofficial].

**Edge Cases and Pitfalls:**
*   Depth comparison assumes `gdepth < cam_depth` means the splat is closer to the camera, consistent with Unity's linear eye depth convention [S1, unofficial].
*   Stereo UV adjustment is required for `UNITY_SAMPLE_SCREENSPACE_TEXTURE`, but the exact adjustment formula is not given in the sources.
*   Splat alpha blending uses `gcol.a` as implied by the source notes [G].

## Operating characteristics
Not given in the sources.

## Background
This method is part of the Gaussian Splatting VR Viewer Unity plugin, which integrates 3D Gaussian Splatting rendering into the Unity engine for VR applications [S1, unofficial].

## Sources
[S1] clarte53/GaussianSplattingVRViewerUnity, https://github.com/clarte53/GaussianSplattingVRViewerUnity, fetched 2026-11-03 (unofficial)
