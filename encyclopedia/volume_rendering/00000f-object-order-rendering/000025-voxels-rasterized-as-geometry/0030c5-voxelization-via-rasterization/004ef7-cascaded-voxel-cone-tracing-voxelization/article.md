# Cascaded Voxel Cone Tracing Voxelization
Also called: Geometry Volume (GV) Voxelization

## Overview
Cascaded Voxel Cone Tracing Voxelization is a technique that renders scene geometry into a 3D texture (Geometry Volume, GV) using an orthographic camera aligned with the light direction, organized into cascades to handle varying distances and resolutions [S1, unofficial]. It differs from sibling methods by explicitly managing spatial coherence through a cascade hierarchy where each level covers a volume twice as large as the previous one, enabling efficient indirect lighting computation via cone tracing [S1, unofficial].

## How it works
**Inputs:**
- Scene geometry (meshes) [S1, unofficial].
- Directional light transform (position and rotation) [S1, unofficial].
- Culling mask for the projection camera [S1, unofficial].

**Outputs:**
- `_tex3d_gv`: A 3D RenderTexture representing the Geometry Volume [S1, unofficial].
- `_world_to_light_local_matrix`: A transformation matrix mapping world coordinates to light-local space [S1, unofficial].

**Data Structures:**
- `CVCT_gv`: A `RWStructuredBuffer<int>` of size `gridResolution^3` [S1, unofficial]. Used as an intermediate buffer during rasterization before packing into the 3D texture [S1, unofficial].
- `_tex3d_gv`: A 3D RenderTexture (`Tex3D`) with dimensions:
  - Width: `gridResolution` [S1, unofficial].
  - Height: `gridResolution * gridCascades` [S1, unofficial].
  - Depth: `gridResolution` [S1, unofficial].
  - Format: `R8` [S1, unofficial].
  - WrapMode: `Clamp` [S1, unofficial].
  - FilterMode: `Bilinear` [S1, unofficial].
  - No mipmaps [S1, unofficial].

**Steps:**
1. **Initialize Projection Camera:** Create or reuse an orthographic camera (`_projectCam`) with `aspect = 1`, `clearFlags = Nothing`, and `stereoTargetEye = None` [S1, unofficial]. Align its position and rotation with the directional light's transform [S1, unofficial]. Set its culling mask [S1, unofficial].
2. **Allocate Buffers:** Allocate `cb_gv` as a `ComputeBuffer` of type `RWStructuredBuffer<int>` with size `gridResolution * gridResolution * gridResolution` [S1, unofficial]. Allocate `dummy_target` as a temporary `RenderTexture` with dimensions `gridResolution x gridResolution`, format `R8`, and no depth buffer [S1, unofficial].
3. **Configure Compute Shaders:** Identify kernels: `ClearKernel`, `RepackLvl0Kernel`, `RepackAndUpscaleKernel` [S1, unofficial]. Set global shader integer `_CVCT_GridResolutionI` to `gridResolution` [S1, unofficial]. Set compute shader integers: `GridResolution` and `GridHalfResolution` (`gridResolution / 2`) [S1, unofficial]. Bind `cb_gv` to `CVCT_gv` in the voxelization kernels (`ClearKernel`, `RepackLvl0Kernel`, `RepackAndUpscaleKernel`) [S1, unofficial]. Bind `_tex3d_gv` to `CVCT_tex3d` in repack kernels [S1, unofficial].
4. **Iterate Over Cascades (i from 0 to gridCascades-1):**
   a. **Calculate Cascade Bounds:** Compute `half_size` [S1, unofficial].
   b. **Clear Intermediate Buffer:** Calculate thread group count for clearing [S1, unofficial]. Dispatch `ClearKernel` with `(thread_groups, 1, 1)` [S1, unofficial]. This zeros out `cb_gv` [S1, unofficial].
   c. **Render Geometry:** Configure the projection camera: `orthographicSize = half_size`, `nearClipPlane = -half_size`, `farClipPlane = half_size`, `targetTexture = dummy_target` [S1, unofficial]. Set random write target to `cb_gv` at slot 1 [S1, unofficial]. Render the scene using `gvShader` [S1, unofficial]. The fragment shader writes voxel occupancy data into `cb_gv` [S1, unofficial].
   d. **Repack into 3D Texture:** Calculate thread group count for repacking [S1, unofficial]. If `i > 0`: Set compute shader integer array `GridCascadeBase` to `(i * gridResolution, (i - 1) * gridResolution)` [S1, unofficial]. Dispatch the appropriate repack kernel: if `i == 0` dispatch `RepackLvl0Kernel`, else dispatch `RepackAndUpscaleKernel`, both with `(thread_groups, thread_groups, thread_groups)` [S1, unofficial].
5. **Compute World-to-Light Matrix:** After processing all cascades, release `dummy_target` and `cb_gv` [S1, unofficial]. Calculate the scale factor `sz` [S1, unofficial]. Construct the matrix `_world_to_light_local_matrix` [S1, unofficial]. This matrix maps world coordinates such that cascade 0 spans the box from $(-1, -1, -1)$ to $(+1, +1, +1)$ [S1, unofficial].

**Formulas:**
- Cascade half-size: $$ \text{half\_size} = 0.5 \times \text{gridResolution} \times \text{gridPixelSize} \times 2^i $$
- Clear thread groups: $$ \text{thread\_groups} = \left\lfloor \frac{\text{gridResolution}^3 \times 63}{64} \right\rfloor $$
- Repack thread groups: $$ \text{thread\_groups} = \left\lceil \frac{\text{gridResolution} + 3}{4} \right\rceil $$
- World-to-light scale: $$ \text{sz} = 0.5 \times \text{gridResolution} \times \text{gridPixelSize} $$
- World-to-light matrix: $$ \text{mat} = \text{Scale}\left(\frac{1}{\text{sz}}\right) \times \text{cam.transform.worldToLocalMatrix} $$

**Parameters:**
- `gridResolution`: The resolution of the voxel grid in each dimension (X, Y, Z) [S1, unofficial]. Typical value: integer, e.g., 64 or 128 [S1, unofficial].
- `gridPixelSize`: The physical size of one voxel in world units [S1, unofficial]. Used to calculate cascade half-sizes [S1, unofficial].
- `gridCascades`: The number of cascades (levels) in the voxel grid [S1, unofficial]. Each cascade covers a volume twice as large as the previous one [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Stereo Rendering:** If the main camera is stereo, the projection camera must explicitly disable stereo (`stereoTargetEye = None`) to avoid confusion in `SetTargetBuffers` mode [S1, unofficial].
- **Precision:** The use of `R8` format for the geometry volume limits occupancy data to 8-bit integers [S1, unofficial].
- **Boundary Conditions:** The `Clamp` wrap mode on `_tex3d_gv` ensures out-of-bounds accesses do not wrap around [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Self-contained helper definitions
class ComputeBuffer:
    def __init__(self, count, element_size): self.count = count; self.element_size = element_size
class RenderTexture:
    @staticmethod
    def get_temporary(w, h, d, fmt): return {"w": w, "h": h, "d": d, "fmt": fmt}
    @staticmethod
    def release_temporary(rt): pass
class Camera:
    def __init__(self): self.aspect=1.0; self.clearFlags="Nothing"; self.stereoTargetEye="None"; self.orthographicSize=0; self.nearClipPlane=0; self.farClipPlane=0; self.targetTexture=None
    class Transform:
        def __init__(self): self.position=None; self.rotation=None
        @property
        def worldToLocalMatrix(self): return "worldToLocalMatrix"
    transform = Transform()
class Matrix4x4:
    @staticmethod
    def scale(v): return "ScaleMatrix"
class Vector3:
    one = (1.0, 1.0, 1.0)
class Graphics:
    @staticmethod
    def set_random_write_target(slot, buffer): pass
def set_global_int(name, value): pass
class ComputeShader:
    def findKernel(self, name): return name
    def setInt(self, name, val): pass
    def setInts(self, name, v1, v2): pass
    def setBuffer(self, kernel, name, buf): pass
    def setTexture(self, kernel, name, tex): pass
    def dispatch(self, kernel, x, y, z): pass
def render_with_shader(cam, shader, pass_name): pass

def update_voxelization(gridResolution, gridPixelSize, gridCascades, directionalLight, gvShader, gvCompute, _tex3d_gv):
    # 1. Initialize Camera
    cam = Camera()
    cam.transform.position = directionalLight.transform.position
    cam.transform.rotation = directionalLight.transform.rotation

    # 2. Allocate Buffers
    cb_gv = ComputeBuffer(count=gridResolution ** 3, element_size=4)
    dummy_target = RenderTexture.get_temporary(gridResolution, gridResolution, 0, "R8")

    # 3. Configure Compute Shaders
    clear_kernel = gvCompute.findKernel("ClearKernel")
    repack_lvl0_kernel = gvCompute.findKernel("RepackLvl0Kernel")
    repack_upscale_kernel = gvCompute.findKernel("RepackAndUpscaleKernel")

    gvCompute.setInt("GridResolution", gridResolution)
    gvCompute.setInt("GridHalfResolution", gridResolution // 2)

    gvCompute.setBuffer(clear_kernel, "CVCT_gv", cb_gv)
    gvCompute.setBuffer(repack_lvl0_kernel, "CVCT_gv", cb_gv)
    gvCompute.setTexture(repack_lvl0_kernel, "CVCT_tex3d", _tex3d_gv)
    gvCompute.setBuffer(repack_upscale_kernel, "CVCT_gv", cb_gv)
    gvCompute.setTexture(repack_upscale_kernel, "CVCT_tex3d", _tex3d_gv)

    set_global_int("_CVCT_GridResolutionI", gridResolution)

    # 4. Iterate Cascades
    for i in range(gridCascades):
        half_size = 0.5 * gridResolution * gridPixelSize * (2.0 ** i)

        # Clear
        thread_groups_clear = (gridResolution ** 3 * 63) // 64
        gvCompute.dispatch(clear_kernel, thread_groups_clear, 1, 1)

        # Render
        cam.orthographicSize = half_size
        cam.nearClipPlane = -half_size
        cam.farClipPlane = half_size
        cam.targetTexture = dummy_target
        Graphics.set_random_write_target(1, cb_gv)
        render_with_shader(cam, gvShader, "RenderType")

        # Repack
        thread_groups_repack = (gridResolution + 3) // 4
        if i > 0:
            gvCompute.setInts("GridCascadeBase", i * gridResolution, (i - 1) * gridResolution)

        kernel = repack_lvl0_kernel if i == 0 else repack_upscale_kernel
        gvCompute.dispatch(kernel, thread_groups_repack, thread_groups_repack, thread_groups_repack)

    # 5. Cleanup and Matrix
    RenderTexture.release_temporary(dummy_target)

    sz = 0.5 * gridResolution * gridPixelSize
    scale_matrix = Matrix4x4.scale(Vector3.one[0] / sz)
    _world_to_light_local_matrix = scale_matrix * cam.transform.worldToLocalMatrix

    return _world_to_light_local_matrix
```

## Subtopics

### Cascaded Voxel Cone Tracing (CVCT) Tracing
A tracing technique that samples the Light Volume (`LightTex3d`) to compute indirect lighting for each voxel in the scene [S1, unofficial]. It operates on the same 3D texture layout as the Geometry Volume but reads from `LightTex3d` instead [S1, unofficial]. For each cascade `i`, it dispatches `TracingKernel` with thread groups `((gridResolution+3)/4, (gridResolution+3)/4, (gridResolution+3)/4)` and sets `GridCascadeBase` to `(i * gridResolution, (gridCascades - 1) * gridResolution)` [S1, unofficial]. It is chosen when indirect lighting approximation via cone tracing is required, building on the voxelized geometry [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1, unofficial].
- **Memory Complexity:** Not given in the sources [S1, unofficial].
- **Performance:** Depends heavily on `gridResolution` and `gridCascades` [G]. Higher resolutions increase memory bandwidth pressure during repacking [G].
- **Strengths:** Handles large scenes efficiently by varying resolution with distance [G]. Orthographic projection ensures no perspective distortion in the light space [G].
- **Limitations:** Requires multiple render passes (one per cascade) [G]. The intermediate buffer allocation and deallocation can be costly if not pooled [G].
- **When to Use:** Real-time global illumination approximations where performance is critical and scene geometry is static or changes slowly [G].
- **When Not to Use:** Dynamic scenes with high-frequency geometry changes may suffer from aliasing or require frequent re-voxelization [G].

## Background
Originated in the "Cascaded Voxel Cone Tracing" implementation by arigo, shared as an unofficial GitHub repository [S1, unofficial]. It is part of the broader family of voxel-based global illumination techniques, specifically those using rasterization to build the initial geometry volume [S1, unofficial].

## Sources
[S1] arigo/CascatedVoxelConeTracing, https://github.com/arigo/CascatedVoxelConeTracing, fetched 2026-10-26 (unofficial)
