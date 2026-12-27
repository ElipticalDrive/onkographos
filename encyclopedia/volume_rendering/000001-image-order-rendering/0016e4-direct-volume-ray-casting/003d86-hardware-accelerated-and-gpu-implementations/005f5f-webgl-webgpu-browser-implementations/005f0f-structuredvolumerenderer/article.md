# StructuredVolumeRenderer


## Overview
StructuredVolumeRenderer is a reusable, graph-native GPU renderer for scalar, vector, and hybrid volume data in WebGPU environments [S1, unofficial]. It consumes storage buffers or 3D textures and exposes scene renderer facades for forward, deferred, raytrace, and raymarch passes [S1, unofficial]. It distinguishes itself from sibling WebGL implementations by leveraging WebGPU's compute and render pipeline capabilities for fixed-step jittered ray marching with manual trilinear interpolation, supporting both buffer and texture backends with construction-time invariant dimensions [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:** Float32 scalar buffers, WGSL-aligned float32x4 vector buffers, or matching float 3D textures [S1, unofficial]. Camera parameters (position, UV, projection matrices), model-to-volume transformation matrix, local bounds, and viewport/scissor rectangles [S1, unofficial].
- **Outputs:** Rendered 2D image (color/opacity) and optional 3D glyph overlays (arrows) [S1, unofficial].

**Data Structures:**
- **Scalar/Vector Data:** Stored in `StorageBuffer` (read-only) or `Texture` (3D view) [S1, unofficial].
- **Texture Binding:** For 32-bit float textures (`r32float`, `rgba32float`), the binding layout must explicitly specify `sampleType: 'unfilterable-float'` to avoid pipeline creation failure on adapters lacking the `float32-filterable` feature [S1, unofficial].
- **Buffer Binding:** Storage buffer bindings include an `offset` and `size` [S1, unofficial].

**Numbered Steps:**
1. **Initialization:** Construct the renderer with fixed dimensions, backing type (buffer/texture), and channel format [S1, unofficial]. Compatible sources can be rebound later [S1, unofficial].
2. **Ray Origin and Direction Calculation:**
   - Unproject the pixel's UV coordinates to world space at near ($z=0$) and far ($z=1$) clip planes to get `nearWorld` and `farWorld` [S1, unofficial].
   - Transform `nearWorld` using the `worldToVolumeMatrix` to get `rayOrigin` in volume space [S1, unofficial].
   - Transform `farWorld` using the `worldToVolumeMatrix` to get `rayTarget` in volume space [S1, unofficial].
   - Compute `rayDirection = normalize(rayTarget - rayOrigin)` [S1, unofficial].
   - *Note:* Using a single camera position for all rays in orthographic projection causes convergence; using near/far unprojected points preserves parallel rays and near-plane clipping [S1, unofficial].
3. **Ray Marching:**
   - Iterate along the ray with a fixed step size [S1, unofficial].
   - Apply jittering to the step to reduce aliasing [S1, unofficial].
   - Sample the volume data at the current ray position using manual eight-corner trilinear interpolation [S1, unofficial].
   - Apply transfer functions: sequential/signed scalar functions for opacity/color, direction/constant vector colors [S1, unofficial].
   - Composite using premultiplied front-to-back transparency [S1, unofficial].
   - Terminate early if accumulated opacity exceeds a threshold (early opacity termination) [S1, unofficial].
4. **Rendering:**
   - Call `prepare(commandEncoder, options)` to set up bindings and state [S1, unofficial].
   - Call `draw(renderPass)` to issue draw commands [S1, unofficial].
   - *Note:* These methods do not submit the command buffer internally; submission is handled by the caller [S1, unofficial].
5. **Optional Glyphs:** Render 3D arrows using solid shaft-plus-cone SDFs if enabled [S1, unofficial].

**Formulas:**
- **Ray Origin:** $\mathbf{r}_o = \mathbf{M}_{w2v} \cdot \mathbf{p}_{near}$, where $\mathbf{p}_{near}$ is the unprojected near-plane point in world space [S1, unofficial].
- **Ray Direction:** $\mathbf{r}_d = \frac{\mathbf{M}_{w2v} \cdot \mathbf{p}_{far} - \mathbf{r}_o}{\|\mathbf{M}_{w2v} \cdot \mathbf{p}_{far} - \mathbf{r}_o\|}$, where $\mathbf{p}_{far}$ is the unprojected far-plane point [S1, unofficial].
- **Trilinear Interpolation:** Manual interpolation from eight corners of the voxel grid [S1, unofficial].
- **Front-to-Back Compositing:** $C_{out} = C_{in} + c \cdot \alpha \cdot (1 - \alpha_{in})$ and $\alpha_{out} = \alpha_{in} + \alpha \cdot (1 - \alpha_{in})$, where $c$ is the sampled color and $\alpha$ is the sampled opacity [S1, unofficial].

**Parameters:**
- **Step Size:** Fixed step size per sample; the showcase uses 72 ray samples per selected view [S1, unofficial].
- **Resolution:** 40³ volume in the showcase [S1, unofficial].
- **Update Rate:** 30 Hz field/derivative updates without volume readback [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Texture Binding:** On adapters without `float32-filterable`, omitting `sampleType` defaults to `float`, causing bind-group creation failure for 32-bit formats [S1, unofficial]. Must use `unfilterable-float` [S1, unofficial].
- **Buffer Offset Alignment:** WebGPU requires storage buffer offsets to be multiples of `device.limits.minStorageBufferOffsetAlignment` (commonly 256 bytes) [S1, unofficial]. Non-aligned offsets cause bind-group failure [S1, unofficial]. Either enforce alignment or add a shader-side element offset [S1, unofficial].
- **Ray Origin:** Using a single camera position for orthographic projections causes rays to converge [S1, unofficial]. Use unprojected near/far points [S1, unofficial].
- **Near-Plane Clipping:** Perspective cameras close to/inside the volume may ignore near-plane clipping if ray origin is not derived from the unprojected near plane [S1, unofficial].
- **Degenerate Rays:** Zero-length direction vectors or zero step sizes cause division-by-zero errors in normalization or marching loops [G]. Guard against `length(rayDirection) < epsilon` and `step_size <= 0` [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
from typing import Tuple, List, Any

def unproject(uv: Tuple[float, float], clip_z: float, inv_view_proj: List[List[float]]) -> Tuple[float, float, float]:
    ndc_x = 2.0 * uv[0] - 1.0
    ndc_y = 1.0 - 2.0 * uv[1]
    ndc_z = 2.0 * clip_z - 1.0
    w = inv_view_proj[3][0]*ndc_x + inv_view_proj[3][1]*ndc_y + inv_view_proj[3][2]*ndc_z + inv_view_proj[3][3]
    if abs(w) < 1e-9:
        return (0.0, 0.0, 0.0)
    x = (inv_view_proj[0][0]*ndc_x + inv_view_proj[0][1]*ndc_y + inv_view_proj[0][2]*ndc_z + inv_view_proj[0][3]) / w
    y = (inv_view_proj[1][0]*ndc_x + inv_view_proj[1][1]*ndc_y + inv_view_proj[1][2]*ndc_z + inv_view_proj[1][3]) / w
    z = (inv_view_proj[2][0]*ndc_x + inv_view_proj[2][1]*ndc_y + inv_view_proj[2][2]*ndc_z + inv_view_proj[2][3]) / w
    return (x, y, z)

def transform_point(matrix: List[List[float]], point: Tuple[float, float, float]) -> Tuple[float, float, float]:
    w = matrix[3][0]*point[0] + matrix[3][1]*point[1] + matrix[3][2]*point[2] + matrix[3][3]
    if abs(w) < 1e-9:
        return (0.0, 0.0, 0.0)
    x = (matrix[0][0]*point[0] + matrix[0][1]*point[1] + matrix[0][2]*point[2] + matrix[0][3]) / w
    y = (matrix[1][0]*point[0] + matrix[1][1]*point[1] + matrix[1][2]*point[2] + matrix[1][3]) / w
    z = (matrix[2][0]*point[0] + matrix[2][1]*point[1] + matrix[2][2]*point[2] + matrix[2][3]) / w
    return (x, y, z)

def normalize(v: Tuple[float, float, float]) -> Tuple[float, float, float]:
    length = math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)
    if length < 1e-9:
        return (0.0, 0.0, 0.0)
    return (v[0]/length, v[1]/length, v[2]/length)

def trilinear_sample(data: List[List[List[float]]], pos: Tuple[float, float, float], dims: Tuple[int, int, int], spacing: Tuple[float, float, float]) -> float:
    gx = pos[0] / spacing[0]
    gy = pos[1] / spacing[1]
    gz = pos[2] / spacing[2]
    gx = max(0.0, min(gx, float(dims[0] - 1)))
    gy = max(0.0, min(gy, float(dims[1] - 1)))
    gz = max(0.0, min(gz, float(dims[2] - 1)))
    x0, y0, z0 = int(gx), int(gy), int(gz)
    x1, y1, z1 = min(x0 + 1, dims[0] - 1), min(y0 + 1, dims[1] - 1), min(z0 + 1, dims[2] - 1)
    fx, fy, fz = gx - x0, gy - y0, gz - z0
    c000 = data[z0][y0][x0]; c100 = data[z0][y0][x1]
    c010 = data[z0][y1][x0]; c110 = data[z0][y1][x1]
    c001 = data[z1][y0][x0]; c101 = data[z1][y0][x1]
    c011 = data[z1][y1][x0]; c111 = data[z1][y1][x1]
    c00 = c000 * (1-fx) + c100 * fx
    c01 = c001 * (1-fx) + c101 * fx
    c10 = c010 * (1-fx) + c110 * fx
    c11 = c011 * (1-fx) + c111 * fx
    v0 = c00 * (1-fy) + c10 * fy
    v1 = c01 * (1-fy) + c11 * fy
    return v0 * (1-fz) + v1 * fz

def apply_transfer_function(scalar_val: float, vector_val: Tuple[float, float, float] = None) -> Tuple[Tuple[float, float, float], float]:
    if vector_val is not None:
        color = vector_val
        opacity = 1.0
    else:
        color = (scalar_val, scalar_val, scalar_val)
        opacity = max(0.0, min(1.0, scalar_val))
    return (color, opacity)

def check_buffer_offset_alignment(offset: int, bytes_per_element: int, min_alignment: int) -> None:
    if not isinstance(offset, int) or offset < 0 or offset % bytes_per_element != 0:
        raise ValueError('Structured volume buffer offset is not aligned to its element format.')
    if offset % min_alignment != 0:
        raise ValueError('Storage buffer offset must be a multiple of device.limits.minStorageBufferOffsetAlignment.')

class StructuredVolumeRenderer:
    def __init__(self, device, scalar_source, vector_source, dimensions, channel_format):
        self.device = device
        self.scalar_source = scalar_source
        self.vector_source = vector_source
        self.dimensions = dimensions
        self.channel_format = channel_format
        self.setup_bindings()

    def setup_bindings(self):
        if self.scalar_source.type == 'texture':
            self.scalar_binding = {
                'type': 'texture', 'group': 0, 'location': 0,
                'viewDimension': '3d', 'sampleType': 'unfilterable-float'
            }
        else:
            self.scalar_binding = {
                'type': 'read-only-storage', 'group': 0, 'location': 0
            }

    def prepare(self, command_encoder, options):
        pass

    def draw(self, render_pass):
        pass

    def render(self, camera, volume_transform, command_encoder, render_pass, num_samples=72, step_size=0.5):
        if step_size <= 0:
            raise ValueError('Step size must be positive.')
        near_world = unproject(camera.uv, 0.0, camera.inv_view_proj)
        far_world = unproject(camera.uv, 1.0, camera.inv_view_proj)
        ray_origin = transform_point(volume_transform.world_to_volume_matrix, near_world)
        ray_target = transform_point(volume_transform.world_to_volume_matrix, far_world)
        ray_direction = normalize(ray_target - ray_origin)
        accumulated_color = (0.0, 0.0, 0.0)
        accumulated_opacity = 0.0
        for i in range(num_samples):
            jitter = (i + 0.5) * step_size
            current_pos = (
                ray_origin[0] + jitter * ray_direction[0],
                ray_origin[1] + jitter * ray_direction[1],
                ray_origin[2] + jitter * ray_direction[2]
            )
            if not (0 <= current_pos[0] < self.dimensions[0] and 
                    0 <= current_pos[1] < self.dimensions[1] and 
                    0 <= current_pos[2] < self.dimensions[2]):
                break
            scalar_value = trilinear_sample(self.scalar_source, current_pos, self.dimensions, (1.0, 1.0, 1.0))
            vector_value = trilinear_sample(self.vector_source, current_pos, self.dimensions, (1.0, 1.0, 1.0)) if self.vector_source else None
            color, opacity = apply_transfer_function(scalar_value, vector_value)
            alpha = opacity * (1.0 - accumulated_opacity)
            accumulated_color = (
                accumulated_color[0] + color[0] * alpha,
                accumulated_color[1] + color[1] * alpha,
                accumulated_color[2] + color[2] * alpha
            )
            accumulated_opacity += alpha
            if accumulated_opacity > 0.99:
                break
        self.prepare(command_encoder, options)
        self.draw(render_pass)
```

## Operating characteristics
- **Performance:** 30 Hz updates for field/derivative calculations in the 40³ showcase with 72 samples per view [S1, unofficial].
- **Strengths:** Reusable, supports scalar/vector/hybrid data, manual interpolation for precision, early termination for speed [S1, unofficial].
- **Limitations:** Requires WebGPU; buffer offset alignment issues [S1, unofficial].
- **When to Use:** WebGPU environments requiring scalar/vector volume rendering [S1, unofficial].

## Background
StructuredVolumeRenderer was introduced as part of the luma.gl library to provide a reusable, graph-native GPU renderer for WebGPU [S1, unofficial]. It was developed to support the Vector Field Lab showcase, which includes animated Taylor–Green fields and sparse 3D glyphs [S1, unofficial]. The renderer was merged into the master branch in August 2026 [S1, unofficial].

## Sources
[S1] feat(gpgpu): add Vector Field Lab differential operators showcase, https://github.com/visgl/luma.gl/pull/3104, fetched 2026-10-27 (unofficial)
