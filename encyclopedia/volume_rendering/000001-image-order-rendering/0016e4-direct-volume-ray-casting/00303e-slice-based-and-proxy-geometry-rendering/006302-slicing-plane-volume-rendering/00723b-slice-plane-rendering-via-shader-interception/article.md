# Slice Plane Rendering via Shader Interception
## Overview
Slice Plane Rendering via Shader Interception is a technique to render orthogonal slice planes inside a 3D volume by intercepting the volume rendering draw call, swapping the shader to a dedicated slice shader, and disabling depth testing to ensure visibility [S1, unofficial].
## How it works
**Inputs and Outputs:** The method operates on a volume rendering context object (`nv`) containing the WebGL 2 context, shader programs, and configuration flags (`enabled`, `volumes`, `mouseDepthPicker`) [S1, unofficial]. The output is a rendered frame where orthogonal slice planes are composited over the volume rendering [S1, unofficial].
**Data Structures:** The `nv` context holds `nv.gl` (WebGL 2 context), `nv.drawImage3D` (original draw function), `nv.renderSliceShader` (dedicated slice shader), `nv.renderShader` (current volume shader), `nv.gradientTextureAmount`, and `nv.sliceScale(enabled)` for scale retrieval [S1, unofficial].
**Parameters:** `backOpacity` is set to `0.65` [S1, unofficial]. `overlays` and `renderOverlayBlend` are set to `0` to prevent the native shader from drawing difference overlays, as those are handled by the preceding volume pass [S1, unofficial]. `clipPlaneColor` is set to `[0, 0, 0, 0]` [S1, unofficial].
**Steps:**
1. Store the original `drawImage3D` method [S1, unofficial].
2. Override `nv.drawImage3D` to call the original method first [S1, unofficial].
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
# Minimal WebGL 2 mock for self-contained implementation
class MockGL:
    DEPTH_TEST = 0x0B71
    DEPTH_WRITEMASK = 0x0B72
    CURRENT_PROGRAM = 0x8B8D
    def getParameter(self, p): return 0
    def isEnabled(self, p): return True
    def useProgram(self, p): pass
    def uniform1f(self, loc, v): pass
    def uniform1i(self, loc, v): pass
    def uniform4fv(self, loc, v): pass
    def disable(self, c): pass
    def enable(self, c): pass
    def depthMask(self, f): pass

class MockNV:
    gl = MockGL()
    drawImage3D = None
    renderSliceShader = None
    renderShader = None
    gradientTextureAmount = 0.0
    volumes = []
    enabled = False
    mouseDepthPicker = False
    def sliceScale(self, enabled): return 1.0, 1.0

def override_draw_image_3d(nv: MockNV):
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
            gl.uniform1f(0, voxel_scale)
            gl.uniform1f(1, volume_scale)
            gl.uniform1f(2, 0.65)
            gl.uniform1i(3, 0)
            gl.uniform1i(4, 0)
            gl.uniform4fv(5, [0, 0, 0, 0])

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
- **Memory Complexity:** Memory usage is limited to saved GL state variables and shader uniforms [S1, unofficial].
- **Measured Performance:** Not given in the sources [S1, unofficial].
- **Scaling:** Voxel scale and volume scale are retrieved via `nv.sliceScale(true)` and passed as `texVox` and `volScale` uniforms [S1, unofficial].
- **Strengths:** Allows slice planes to be rendered over volume data without depth conflicts by disabling depth testing [S1, unofficial].
- **Limitations:** Relies on intercepting the volume rendering function, which may not be portable across different rendering engines [G].
- **When to use:** When orthogonal slice planes need to be visualized over a volume rendering in a WebGL-based application [G].
- **When not to use:** When depth picking is required, as slice planes are disabled in that case [S1, unofficial].
## Background
This technique is used in OpenMRI, a visualization tool for medical imaging [S1, unofficial]. The method is specific to the OpenMRI implementation and is not a general-purpose algorithm [S1, unofficial].
## Sources
[S1] lev1nson/OpenMRI, https://github.com/lev1nson/OpenMRI, fetched 2026-10-26 (unofficial)
