# Slice Plane Rendering via Shader Interception
## Overview
Slice Plane Rendering via Shader Interception is a technique to render orthogonal slice planes inside a 3D volume by intercepting the volume rendering draw call, swapping the shader to a dedicated slice shader, and disabling depth testing to ensure visibility [S1, unofficial]. It builds on [Slicing Plane Volume Rendering](18772-slicing-plane-volume-rendering.md) by injecting a secondary rendering pass for slice planes without altering the underlying geometry generation logic [S1, unofficial].
## How it works
**Inputs and Outputs:** Inputs are the volume rendering context object (`nv`), voxel data, volume scale, and slice configuration flags (`enabled`, `volumes`, `mouseDepthPicker`) [S1, unofficial]. The output is a rendered frame where orthogonal slice planes are composited over the volume rendering [S1, unofficial].
**Data Structures:** The `nv` context object holds the WebGL 2 context (`nv.gl`), the original volume rendering function (`nv.drawImage3D`), the dedicated slice shader program (`nv.renderSliceShader`), the current volume shader (`nv.renderShader`), the gradient texture amount uniform (`nv.gradientTextureAmount`), and a scale retrieval function (`nv.sliceScale(enabled)`) [S1, unofficial].
**Parameters:** `backOpacity` is set to `0.65` [S1, unofficial]. `overlays` and `renderOverlayBlend` are set to `0` to prevent the native shader from drawing difference overlays, as those are handled by the preceding volume pass [S1, unofficial]. `clipPlaneColor` is set to `[0, 0, 0, 0]` [S1, unofficial].
**Steps:**
1. Store the original `drawImage3D` method.
2. Override `nv.drawImage3D` to call the original method first.
3. Check if `enabled` is true, `volumes.length > 0`, and `mouseDepthPicker` is false. If any condition fails, skip the slice rendering [S1, unofficial].
4. Save current GL state: `renderShader`, `gradientTextureAmount`, `CURRENT_PROGRAM`, `DEPTH_TEST`, `DEPTH_WRITEMASK` [S1, unofficial].
5. Get voxel scale and volume scale via `nv.sliceScale(true)` [S1, unofficial].
6. Activate `nv.renderSliceShader` [S1, unofficial].
7. Set uniforms: `texVox` (voxel size), `volScale` (volume scale), `backOpacity` (0.65), `overlays` (0), `renderOverlayBlend` (0), `clipPlaneColor` ([0,0,0,0]) [S1, unofficial].
8. Disable `DEPTH_TEST` and set `depthMask(false)` [S1, unofficial].
9. Call the original `drawImage3D` to render slices [S1, unofficial].
10. Restore all saved GL state in a finally block [S1, unofficial].
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Context definitions for self-contained implementation
class WebGLContext:
    def getParameter(self, param): pass
    def isEnabled(self, param): pass
    def useProgram(self, program): pass
    def uniform1f(self, loc, value): pass
    def uniform1i(self, loc, value): pass
    def uniform4fv(self, loc, value): pass
    def disable(self, cap): pass
    def enable(self, cap): pass
    def depthMask(self, flag): pass

class VolumeContext:
    gl = WebGLContext()
    drawImage3D = None
    renderSliceShader = None
    renderShader = None
    gradientTextureAmount = 0.0
    volumes = []
    enabled = False
    mouseDepthPicker = False
    def sliceScale(self, enabled): return 1.0, 1.0

def override_draw_image_3d(nv: VolumeContext):
    original_draw_image_3d = nv.drawImage3D

    def new_draw_image_3d():
        # Step 2: Call original volume rendering first
        original_draw_image_3d()

        # Step 3: Check conditions
        if not nv.enabled or len(nv.volumes) == 0 or nv.mouseDepthPicker:
            return

        gl = nv.gl

        # Step 4: Save current GL state
        previous_shader = nv.renderShader
        previous_gradient = nv.gradientTextureAmount
        previous_program = gl.getParameter(gl.CURRENT_PROGRAM)
        depth_test = gl.isEnabled(gl.DEPTH_TEST)
        depth_write = gl.getParameter(gl.DEPTH_WRITEMASK)

        try:
            # Step 5: Get scales
            voxel_scale, volume_scale = nv.sliceScale(True)

            # Step 6: Activate slice shader
            gl.useProgram(nv.renderSliceShader)

            # Step 7: Set uniforms
            gl.uniform1f(nv.renderSliceShader.uniforms.texVox, voxel_scale)
            gl.uniform1f(nv.renderSliceShader.uniforms.volScale, volume_scale)
            gl.uniform1f(nv.renderSliceShader.uniforms.backOpacity, 0.65)
            gl.uniform1i(nv.renderSliceShader.uniforms.overlays, 0)
            gl.uniform1i(nv.renderSliceShader.uniforms.renderOverlayBlend, 0)
            gl.uniform4fv(nv.renderSliceShader.uniforms.clipPlaneColor, [0, 0, 0, 0])

            # Step 8: Disable depth testing and writing
            gl.disable(gl.DEPTH_TEST)
            gl.depthMask(False)

            # Step 9: Call the original drawImage3D to render slices
            original_draw_image_3d()

        finally:
            # Step 10: Restore GL state
            gl.useProgram(previous_program)
            nv.renderShader = previous_shader
            nv.gradientTextureAmount = previous_gradient
            if depth_test:
                gl.enable(gl.DEPTH_TEST)
            else:
                gl.disable(gl.DEPTH_TEST)
            gl.depthMask(depth_write)

    nv.drawImage3D = new_draw_image_3d
```
**Edge Cases and Pitfalls:** If `mouseDepthPicker` is active, slice planes are not drawn to avoid interfering with depth picking [S1, unofficial].
## Operating characteristics
- **Time Complexity:** Not given in the sources [S1, unofficial].
- **Memory Complexity:** Not given in the sources [S1, unofficial].
- **Measured Performance:** Not given in the sources [S1, unofficial].
- **Scaling:** Not given in the sources [S1, unofficial].
- **Strengths:** Allows slice planes to be rendered over volume data without depth conflicts by disabling depth testing [S1, unofficial].
- **Limitations:** Relies on intercepting the volume rendering function, which may not be portable across different rendering engines [G].
- **When to use:** When orthogonal slice planes need to be visualized over a volume rendering in a WebGL-based application [G].
- **When not to use:** When depth picking is required, as slice planes are disabled in that case [S1, unofficial].
## Background
This technique is used in OpenMRI, a visualization tool for medical imaging [S1, unofficial]. The method is specific to the OpenMRI implementation and is not a general-purpose algorithm [S1, unofficial].
## Sources
[S1] lev1nson/OpenMRI, https://github.com/lev1nson/OpenMRI, fetched 2026-10-26 (unofficial)
