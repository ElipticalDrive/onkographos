# Cloud-Scene Occlusion Blending

Also called: AlphaBlendWithDepthDiff, Mix Cloud With Scenes

## Overview
Cloud-Scene Occlusion Blending is a post-processing technique that blends rendered clouds with the scene by using depth information from opaque objects and the cloud layer to determine visibility and occlusion, preventing clouds from appearing in front of opaque objects incorrectly [S1, unofficial]. It addresses the artifacts of standard alpha blending (incorrect transparency order) and alpha testing (hard edges) by performing a screen-space depth-difference check during the final compositing pass [S1, unofficial].

## How it works
The method operates in three phases: buffer preparation, cloud rendering, and screen-space compositing [S1, unofficial].

### Inputs and Outputs
**Inputs:**
*   Scene color and depth from opaque objects (rendered before clouds) [S1, unofficial].
*   Cloud color and depth (rendered after opaque objects) [S1, unofficial].
*   Parameters: `occludeeVisibility` (default 0.35f) and `occludeeVisibleRange` (default 0.6f) [S1, unofficial].

**Outputs:**
*   Final screen image with correctly occluded clouds [S1, unofficial].

### Data Structures
Six `RenderTexture` objects are required [S1, unofficial]. The specific formats are:
1.  `ZBuffer`: Depth, 24-bit [S1, unofficial].
2.  `ColorBuffer`: RGB111110Float [S1, unofficial].
3.  `CT_opaque`: RGB111110Float (stores opaque scene color) [S1, unofficial].
4.  `CT_cloud`: RGB111110Float (stores cloud color) [S1, unofficial].
5.  `DT_opaque`: RHalf (stores opaque scene depth) [S1, unofficial].
6.  `DT_cloud`: RHalf (stores cloud depth) [S1, unofficial].

### Steps
1.  **Buffer Allocation**: Create the six `RenderTexture` instances with the formats specified above [S1, unofficial].
2.  **Pre-Alpha Capture**: Add a `CommandBuffer` (`CB_BeforeAlpha`) at `CameraEvent.BeforeForwardAlpha` [S1, unofficial]. This buffer blits the current `ColorBuffer` to `CT_opaque` and `ZBuffer` to `DT_opaque` [S1, unofficial].
3.  **Cloud Rendering Setup**: In `OnPreRender`, set the camera's target buffers to `ColorBuffer.colorBuffer` and `ZBuffer.depthBuffer` [S1, unofficial]. Render the cloud geometry [S1, unofficial].
4.  **Post-Alpha Capture**: Add a `CommandBuffer` (`CB_AfterAlpha`) at `CameraEvent.AfterForwardAlpha` [S1, unofficial]. This buffer blits the current `ColorBuffer` (now containing clouds) to `CT_cloud` and `ZBuffer` (now containing cloud depth) to `DT_cloud` [S1, unofficial].
5.  **Compositing**: In `OnPostRender`, set the shader properties for the mix material: `_OpaqueColorTex` = `CT_opaque`, `_OpaqueDepthTex` = `DT_opaque`, `_AllDepthTex` = `DT_cloud`, `_OccludeeVisibility` = `occludeeVisibility`, `_OccludeeVisibleRange` = `occludeeVisibleRange` [S1, unofficial]. Blit `CT_cloud` to the screen using the mix shader material [S1, unofficial].

### Shader Logic
The exact blending formula is not provided in the sources [S1, unofficial]. The logic uses the depth difference $\Delta D = D_{cloud} - D_{opaque}$ to compute a visibility factor $\alpha_{blend}$ [S1, unofficial]. If $\Delta D \le 0$, the cloud is fully visible ($\alpha_{blend} = 1$) [S1, unofficial]. If $\Delta D > 0$, visibility transitions from $1$ down to `occludeeVisibility` over the range `occludeeVisibleRange` [S1, unofficial]. The final color is computed as $C_{final} = C_{scene} \times (1 - \alpha_{blend}) + C_{cloud} \times \alpha_{blend}$ [G].

### Pseudocode (Integration)
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def setup_buffers(width, height):
    ZBuffer = allocate_texture(width, height, format="DEPTH24")
    ColorBuffer = allocate_texture(width, height, format="RGB111110FLOAT")
    CT_opaque = allocate_texture(width, height, format="RGB111110FLOAT")
    CT_cloud = allocate_texture(width, height, format="RGB111110FLOAT")
    DT_opaque = allocate_texture(width, height, format="R16FLOAT")
    DT_cloud = allocate_texture(width, height, format="R16FLOAT")
    return ZBuffer, ColorBuffer, CT_opaque, CT_cloud, DT_opaque, DT_cloud

def register_command_buffers(camera):
    CB_BeforeAlpha = create_command_buffer()
    CB_BeforeAlpha.blit(ColorBuffer, CT_opaque)
    CB_BeforeAlpha.blit(ZBuffer, DT_opaque)
    camera.add_command_buffer(CB_BeforeAlpha, CameraEvent.BeforeForwardAlpha)

    CB_AfterAlpha = create_command_buffer()
    CB_AfterAlpha.blit(ColorBuffer, CT_cloud)
    CB_AfterAlpha.blit(ZBuffer, DT_cloud)
    camera.add_command_buffer(CB_AfterAlpha, CameraEvent.AfterForwardAlpha)

def render_clouds(camera, ZBuffer, ColorBuffer):
    camera.set_target_buffers(ColorBuffer, ZBuffer)
    # Render cloud geometry here
    camera.set_target_buffers(default_color_buffer, default_depth_buffer)

def composite_clouds(material, CT_opaque, DT_opaque, DT_cloud, CT_cloud, occludeeVisibility, occludeeVisibleRange):
    material.set_texture("_OpaqueColorTex", CT_opaque)
    material.set_texture("_OpaqueDepthTex", DT_opaque)
    material.set_texture("_AllDepthTex", DT_cloud)
    material.set_float("_OccludeeVisibility", occludeeVisibility)
    material.set_float("_OccludeeVisibleRange", occludeeVisibleRange)
    screen = blit(CT_cloud, material)
    return screen
```

### Parameters
*   `occludeeVisibility`: Minimum visibility of the occluded object (cloud). Range: $[0.01, 1]$. Default: $0.35$ [S1, unofficial].
*   `occludeeVisibleRange`: Range of depth difference for visibility transition. Range: $[0, 1]$. Default: $0.6$ [S1, unofficial].

### Edge Cases and Pitfalls
*   **Cloud-Cloud Occlusion**: The method handles cloud-scene occlusion, but does not resolve inter-cloud occlusion artifacts [S1, unofficial]. When multiple cloud layers are rendered with ZWrite On, later clouds may fail ZTest against earlier clouds, causing incorrect transparency at cloud boundaries [S1, unofficial].
*   **Depth Precision**: Using `RHalf` for depth may introduce precision issues at large distances or small depth differences, affecting the smoothness of the occlusion transition [S1, unofficial].

## Operating characteristics
Time and memory complexity are not explicitly quantified in the sources [S1, unofficial]. The method requires six render textures and two command buffer blits per frame, plus one final compositing blit [S1, unofficial]. Strengths include soft edges at cloud-object boundaries and correct occlusion of clouds by opaque geometry [S1, unofficial]. Limitations include the inability to resolve inter-cloud occlusion artifacts without CPU sorting, which breaks GPU instancing, and the performance cost of multiple frame buffer copies [S1, unofficial]. When to use: when soft cloud edges against opaque geometry are required and the rendering pipeline supports custom command buffers and render textures [S1, unofficial]. When not to use: when inter-cloud occlusion is critical and CPU sorting is undesirable, or when the overhead of multiple render target copies exceeds the budget [S1, unofficial].

## Background
This technique is described in the context of Unity's Built-in Render Pipeline for rendering volume clouds [S1, unofficial]. It is presented as an improvement over simple Alpha Blend (ZWrite Off) and Alpha Test (ZWrite On) methods to handle the visual artifacts of transparent cloud rendering against opaque scene geometry [S1, unofficial].

## Sources
[S1] ShuchangXu/VolumeCloud, https://github.com/ShuchangXu/VolumeCloud, fetched 2026-10-26 (unofficial)
