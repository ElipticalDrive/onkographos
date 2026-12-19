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

### Shader Logic (Pseudocode)
The mix shader performs the blending [S1, unofficial]. Let $D_{opaque}$ be the depth from `_OpaqueDepthTex`, $D_{cloud}$ be the depth from `_AllDepthTex`, and $C_{cloud}$ be the color from `CT_cloud` [S1, unofficial]. The scene color is sampled from `_OpaqueColorTex` [S1, unofficial]. The visibility factor $\alpha_{blend}$ is determined by the depth difference [S1, unofficial]. Let $\Delta D = D_{cloud} - D_{opaque}$ [S1, unofficial]. If $D_{cloud} \le D_{opaque}$ (cloud is in front of opaque object), the cloud is fully visible ($\alpha_{blend} = 1$) [S1, unofficial]. If $D_{cloud} > D_{opaque}$ (cloud is behind opaque object), the cloud is occluded [S1, unofficial]. The visibility transitions based on `occludeeVisibleRange` [S1, unofficial].

$$
\alpha_{blend} = \begin{cases} 
1 & \text{if } \Delta D \le 0 \\
\text{lerp}(1, \text{occludeeVisibility}, \min(1, \Delta D / \text{occludeeVisibleRange})) & \text{if } 0 < \Delta D < \text{occludeeVisibleRange} \\
\text{occludeeVisibility} & \text{if } \Delta D \ge \text{occludeeVisibleRange}
\end{cases}
$$

*Note: The exact formula for the transition is inferred from the parameter names `occludeeVisibility` (min alpha) and `occludeeVisibleRange` (transition width) [S1, unofficial]. Standard linear interpolation between 1 and the minimum visibility over the range is assumed [G].*

Final Color $C_{final}$:
$$
C_{final} = C_{scene} \times (1 - \alpha_{blend}) + C_{cloud} \times \alpha_{blend}
$$

[G] The depth values in `RHalf` textures must be read and compared correctly [G]. The comparison $D_{cloud} - D_{opaque}$ assumes linear depth or consistent projection space [G]. If non-linear, depth decoding is required before subtraction [G].

### Pseudocode (Integration)
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def setup_buffers(width, height):
    # Allocate six render targets with specified formats
    ZBuffer = allocate_texture(width, height, format="DEPTH24")
    ColorBuffer = allocate_texture(width, height, format="RGB111110FLOAT")
    CT_opaque = allocate_texture(width, height, format="RGB111110FLOAT")
    CT_cloud = allocate_texture(width, height, format="RGB111110FLOAT")
    DT_opaque = allocate_texture(width, height, format="R16FLOAT")
    DT_cloud = allocate_texture(width, height, format="R16FLOAT")
    return ZBuffer, ColorBuffer, CT_opaque, CT_cloud, DT_opaque, DT_cloud

def register_command_buffers(camera):
    # Pre-Alpha Capture: save opaque scene color and depth
    CB_BeforeAlpha = create_command_buffer()
    CB_BeforeAlpha.blit(current_color_buffer, CT_opaque)
    CB_BeforeAlpha.blit(current_depth_buffer, DT_opaque)
    camera.add_command_buffer(CB_BeforeAlpha, CameraEvent.BeforeForwardAlpha)

    # Post-Alpha Capture: save cloud color and depth
    CB_AfterAlpha = create_command_buffer()
    CB_AfterAlpha.blit(current_color_buffer, CT_cloud)
    CB_AfterAlpha.blit(current_depth_buffer, DT_cloud)
    camera.add_command_buffer(CB_AfterAlpha, CameraEvent.AfterForwardAlpha)

def render_clouds(camera, ZBuffer, ColorBuffer):
    # Set camera targets to cloud render targets
    camera.set_target_buffers(ColorBuffer, ZBuffer)
    # Render cloud geometry here
    camera.set_target_buffers(default_color_buffer, default_depth_buffer)

def composite_clouds(material, CT_opaque, DT_opaque, DT_cloud, CT_cloud, occludeeVisibility, occludeeVisibleRange):
    # Set shader properties
    material.set_texture("_OpaqueColorTex", CT_opaque)
    material.set_texture("_OpaqueDepthTex", DT_opaque)
    material.set_texture("_AllDepthTex", DT_cloud)
    material.set_float("_OccludeeVisibility", occludeeVisibility)
    material.set_float("_OccludeeVisibleRange", occludeeVisibleRange)
    # Blit cloud texture to screen using mix shader
    screen = material.pass(CT_cloud)
    return screen
```

### Parameters
*   `occludeeVisibility`: Minimum visibility of the occluded object (cloud). Range: $[0.01, 1]$. Default: $0.35$ [S1, unofficial].
*   `occludeeVisibleRange`: Range of depth difference for visibility transition. Range: $[0, 1]$. Default: $0.6$ [S1, unofficial].

### Edge Cases and Pitfalls
*   **Cloud-Cloud Occlusion**: The method primarily handles cloud-scene occlusion [S1, unofficial]. If multiple cloud layers are rendered, ZWrite On may cause later clouds to fail ZTest against earlier clouds, leading to incorrect transparency at cloud boundaries ("showing background color") [S1, unofficial].
*   **Performance**: Creating multiple RenderTextures and CommandBuffers adds overhead [S1, unofficial]. GrabPass-like operations (blitting entire frames) are expensive on mobile platforms [S1, unofficial].
*   **Depth Precision**: Using `RHalf` for depth may introduce precision issues at large distances or small depth differences, affecting the smoothness of the occlusion transition [S1, unofficial].

## Operating characteristics
*   **Time Complexity**: Linear with respect to screen resolution and number of render passes (3 passes: opaque, cloud, post-process) [S1, unofficial].
*   **Memory Complexity**: Proportional to screen resolution $\times$ 6 textures [S1, unofficial].
*   **Strengths**: Soft edges at cloud-object boundaries; correct occlusion of clouds by opaque objects [S1, unofficial].
*   **Limitations**: Does not solve inter-cloud occlusion artifacts without CPU sorting (which breaks GPU instancing); expensive due to multiple frame buffer copies; sensitive to depth precision [S1, unofficial].
*   **When to use**: When soft cloud edges against opaque geometry are required and performance budget allows for post-processing [S1, unofficial].
*   **When not to use**: On mobile devices with limited memory/bandwidth; when strict cloud-to-cloud occlusion is needed without CPU sorting [S1, unofficial].

## Background
This technique is described in the context of Unity's Built-in Render Pipeline for rendering volume clouds [S1, unofficial]. It is presented as an improvement over simple Alpha Blend (ZWrite Off) and Alpha Test (ZWrite On) methods to handle the visual artifacts of transparent cloud rendering against opaque scene geometry [S1, unofficial].

## Sources
[S1] ShuchangXu/VolumeCloud, https://github.com/ShuchangXu/VolumeCloud, fetched 2026-10-26 (unofficial)
