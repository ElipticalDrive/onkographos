# Voxel Volume Configuration

Also called: VXGI Voxel Volume Configuration & Resolution Management, VoxelVolumeConfig, octant configuration, volume octant, volume octant / volume ~octant

## Overview
Voxel Volume Configuration defines the spatial domain, resolution, and data layout for a voxelized volume, serving as the bridge between abstract scene geometry and the discrete storage required for rendering [S3, unofficial]. Unlike [Voxelization](12-voxelization.md), which focuses on the algorithmic conversion of primitives to voxels, this method focuses on the container setup: determining voxel count, world-space location, and memory layout [S3, unofficial].

## How it works
The method initializes the voxel volume parameters, allocates the necessary GPU buffers and textures, and sets up the transformation matrices required to map world coordinates to voxel grid indices [S3, unofficial].

### Inputs and Outputs
**Inputs:**
- Scene bounding box or explicit center/bound parameters [S3, unofficial].
- Target resolution (e.g., Low, Medium, High, VeryHigh) [S3, unofficial].
- Anti-aliasing and filtering modes [S3, unofficial].
- Light source data (for indirect illumination passes) [S3, unofficial].

**Outputs:**
- A configured voxel grid with defined resolution and spacing [S1, unofficial][S3, unofficial].
- Allocated GPU resources (ComputeBuffers, RenderTextures) [S3, unofficial].
- Shader uniforms (matrices, floats) for the rendering pipeline [S3, unofficial].

### Data Structures and Layout
*   **Resolution ($N$):** Enum with values Low=32, Medium=64, High=128, VeryHigh=256 [S3, unofficial]. Specific implementations may adjust this to the closest power of two plus 3, ranging from 67 to 131 [S1, unofficial].
*   **Voxel Spacing ($s$):** The physical distance between voxel centers [S1, unofficial][S3, unofficial]. Calculated as $s = \frac{B}{N'}$, where $B$ is the bound and $N' = N - (N \mod 2)$ [S3, unofficial].
*   **Bounding Box:** Defined by a center point $C_{world}$ and a bound size $B$ [S3, unofficial]. The volume occupies the region $[C_{world}.x - B/2, C_{world}.x + B/2] \times [C_{world}.y - B/2, C_{world}.y + B/2] \times [C_{world}.z - B/2, C_{world}.z + B/2]$ [G].
*   **Voxel Buffer (`_voxelBuffer`):** Type `ComputeBuffer` (Append) [S3, unofficial]. Element size `VoxelData.size`. Size: $\lfloor \frac{64}{N'} \times N^3 \rfloor$ elements [S3, unofficial].
*   **Radiance Mipmaps (`_radiances`):** Array of `RenderTexture` (3D, `Tex3D`), format `ARGBHalf`, `enableRandomWrite=true`, `msaaSamples=1`, `sRGB=false` [S3, unofficial]. Count: $\lfloor \log_2(N) \rfloor$ [S3, unofficial]. Mipmap level $i$ resolution $R_i$ is calculated iteratively: $R_0 = N$, $R_{i+1} = \lfloor \frac{R_i - M}{2} \rfloor + M$, where $M$ is `resolutionModifier` [S3, unofficial].

### Coordinate Transformation
Translate to voxel space: $P_{voxel} = P_{world} - C_{world}$ [G].
Normalize to voxel units: $P_{unit} = \frac{P_{voxel}}{s}$ [G].
Floor to integer index: $I_{grid} = \lfloor P_{unit} \rfloor$ [G].

### Numbered Steps
1.  **Initialize Parameters:**
    *   Set `bound` ($B$) and `center` ($C_{world}$) [S3, unofficial].
    *   Set `resolution` based on preset (Low=32, Medium=64, High=128, VeryHigh=256) [S3, unofficial].
    *   Set `voxelSpacing` ($s$) or calculate from $B$ and $N$ [S1, unofficial][S3, unofficial].
    *   If `followCamera` is true, $C_{world}$ updates to the camera position each frame [S3, unofficial].
2.  **Calculate Effective Resolution:**
    *   Compute $N' = N - (N \mod 2)$ [S3, unofficial].
    *   If `mipmapFilterMode` is `Gaussian3x3x3`, increment $N$ by 1 before this step [S3, unofficial].
3.  **Allocate Buffers:**
    *   Calculate buffer size: $\lfloor \frac{64}{N'} \times N^3 \rfloor$ [S3, unofficial].
    *   Create `_voxelBuffer` with size and element type `VoxelData` [S3, unofficial].
4.  **Create Mipmap Textures:**
    *   Initialize `_radiances` array of length $\lfloor \log_2(N) \rfloor$ [S3, unofficial].
    *   For $i$ from $0$ to $L-1$: determine current resolution $R_i$ iteratively, create `RenderTexture` with dimensions $R_i \times R_i \times R_i$, format `ARGBHalf`, `enableRandomWrite=true`, assign to `ShaderIDs.Radiance[i]` [S3, unofficial].
5.  **Setup Shader Uniforms:**
    *   Compute `WorldToVoxel` matrix: $M_{w2v} = \text{Translate}(-C_{world}) \times \text{Scale}(1/s)$ [S3, unofficial].
    *   Set global shader variables: `LightSources` buffer, `IndirectDiffuseModifier`, `IndirectSpecularModifier`, `LightCount`, `Resolution`, `WorldToVoxel` [S3, unofficial].
6.  **Runtime Update:**
    *   If resolution changes, call `ResizeBuffers()` and `ResizeTextures()` [S3, unofficial].
    *   If `followCamera` is enabled and camera moves significantly, shift the voxel grid or re-voxelize [S3, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class VoxelVolumeConfig:
    def __init__(self, bound=10.0, center=(0.0, 0.0, 0.0), resolution_preset="Medium", 
                 follow_camera=False, mipmap_filter="Box", resolution_modifier=1):
        self.bound = bound
        self.center = list(center)
        self.resolution_preset = resolution_preset
        self.follow_camera = follow_camera
        self.mipmap_filter = mipmap_filter
        self.resolution_modifier = resolution_modifier
        
        presets = {"Low": 32, "Medium": 64, "High": 128, "VeryHigh": 256}
        self.resolution = presets.get(resolution_preset, 64)
        
        self.effective_resolution = self.resolution - (self.resolution % 2)
        self.voxel_size = self.bound / self.effective_resolution
        
        self.voxel_buffer = None
        self.radiances = []
        self.last_voxel_space_center = None
        self._setup_resources()

    def _setup_resources(self):
        volume = self.resolution ** 3
        buffer_scale = 64.0 / self.effective_resolution
        buffer_size = int(buffer_scale * volume)
        
        self.voxel_buffer = {"type": "ComputeBuffer", "size": buffer_size, "element_size": 16}
        
        num_mipmaps = int(math.log2(self.resolution))
        self.radiances = []
        
        current_res = self.resolution
        for i in range(num_mipmaps):
            tex = {
                "type": "RenderTexture", "width": current_res, "height": current_res, "depth": current_res,
                "format": "ARGBHalf", "enable_random_write": True, "msaa_samples": 1, "srgb": False
            }
            self.radiances.append(tex)
            
            current_res = (current_res - self.resolution_modifier) // 2 + self.resolution_modifier

    def update_resolution(self, new_preset):
        presets = {"Low": 32, "Medium": 64, "High": 128, "VeryHigh": 256}
        new_res = presets.get(new_preset, 64)
        
        if self.mipmap_filter == "Gaussian3x3x3":
            new_res += 1
            
        if new_res != self.resolution:
            self.resolution = new_res
            self.effective_resolution = self.resolution - (self.resolution % 2)
            self.voxel_size = self.bound / self.effective_resolution
            self._setup_resources()

    def setup_shader_uniforms(self, uniforms):
        translation = {"op": "Translate", "x": -self.center[0], "y": -self.center[1], "z": -self.center[2]}
        scaling = {"op": "Scale", "x": 1.0 / self.voxel_size, "y": 1.0 / self.voxel_size, "z": 1.0 / self.voxel_size}
        world_to_voxel = {"op": "Multiply", "left": translation, "right": scaling}
        
        uniforms["WorldToVoxel"] = world_to_voxel
        uniforms["Resolution"] = self.resolution

    def get_voxel_space_center(self):
        position = [self.center[i] / self.voxel_size for i in range(3)]
        position = [math.floor(position[i]) for i in range(3)]
        return [position[i] * self.voxel_size for i in range(3)]

    def pre_pass(self, camera_position):
        if self.follow_camera:
            self.center = list(camera_position)
            
        voxel_space_center = self.get_voxel_space_center()
        
        if self.last_voxel_space_center is None:
            self.last_voxel_space_center = voxel_space_center
            return
            
        displacement = [(voxel_space_center[i] - self.last_voxel_space_center[i]) / self.voxel_size for i in range(3)]
        displacement_sq = sum(d * d for d in displacement)
        
        if displacement_sq > 0:
            # _mipmapper.Shift()
            pass
            
        # _voxelizer.Voxelize(), _voxelShader.Render(), _mipmapper.Filter()
        
        self.last_voxel_space_center = voxel_space_center
```

### Parameters and Typical Values

| Parameter | Type | Description | Typical Values |
| :--- | :--- | :--- | :--- |
| `bound` | Float | World space size of the voxel volume. | `10.0` [S3, unofficial] |
| `center` | Vector3 | World space center of the volume. | `(0,0,0)` [S3, unofficial] |
| `resolution` | Enum | Base voxel count per axis. | `Low=32`, `Medium=64`, `High=128`, `VeryHigh=256` [S3, unofficial] |
| `voxelSpacing` | Float | Physical distance between voxel centers. | `1.0` (Min `0.25`) [S1, unofficial] |
| `followCamera` | Bool | If true, volume center tracks camera. | `false` [S3, unofficial] |
| `mipmapFilterMode` | Enum | Filter used for generating mipmaps. | `Box`, `Gaussian 3x3x3`, `Gaussian 4x4x4` [S3, unofficial] |
| `refreshRate` | Float | Max updates per second for dynamic volumes. | `30.0` [S3, unofficial] |
| `indirectDiffuseModifier` | Float | Strength of diffuse GI contribution. | `1.0` (Min `0.0`) [S3, unofficial] |
| `indirectSpecularModifier` | Float | Strength of specular GI contribution. | `1.0` (Min `0.0`) [S3, unofficial] |
| `diffuseResolutionScale` | Float | Downscale factor for diffuse cone tracing. | `0.1` to `1.0` [S3, unofficial] |

### Edge Cases and Pitfalls
*   **Resolution Parity:** The effective resolution is forced to be even ($N - N \mod 2$) to simplify mipmap generation and indexing [S3, unofficial]. If `Gaussian3x3x3` filtering is used, the resolution is incremented by 1, potentially making it odd, which must be handled by the filter kernel [S3, unofficial].
*   **Memory Scaling:** The voxel buffer size formula includes a factor of $64/N'$ [S3, unofficial].
*   **Camera Following:** If `followCamera` is enabled, the volume center updates to the camera position each frame [S3, unofficial]. If displacement exceeds a threshold, a shift operation is called [S3, unofficial].
*   **Octant Configuration:** In some contexts (e.g., UCSF ChimeraX), "octant configuration" refers to erasing values inside or outside a positive octant defined by a center point, with a `fillValue` for erased regions [S2]. This is a data manipulation step that may occur during or after configuration, affecting the scalar range and contour appearance [S2].

## Subtopics

### [Scene Geometry and Scalar Range Initialization](1679-scene-geometry-and-scalar-range-initialization.md)
Constructs the scene geometry and scalar ranges for volume rendering by aggregating Adaptive Mesh Refinement (AMR) box data, computing global bounding boxes via MPI, applying normalization scaling, and determining scalar value ranges (original and processed) including optional logarithmic scaling. It solves the problem of initializing a consistent spatial and coordinate system for distributed AMR datasets, ensuring that all ranks agree on the global extent and value distribution before rendering.

### [Voxel Block Grid Initialization](15429-voxel-block-grid-initialization.md)
Voxel Block Grid Initialization prepares the data structures and GPU resources required for voxel-based volume rendering and light injection. It establishes the 3D voxel grid, allocates textures for voxel channels (Albedo, Normal, Radiance), and sets up depth buffers and compute shaders for directional and point light injection.

### [General Volume Pipeline](21590-general-volume-pipeline.md)
The General Volume Pipeline is a voxel data management architecture designed to solve the rigidity of monolithic voxel formats by enabling dynamic attribute addition and format conversion. It allows engines to utilize multiple voxel formats tailored to specific tasks, analogous to how graphics engines handle 3D model imports and shader conversions. Unlike systems bound to a single static layout, this pipeline separates data allocation, attribute definition, and format transformation into distinct stages.

## Operating characteristics
*   **Time Complexity:** Initialization allocates buffers and textures based on resolution [S3, unofficial]. Runtime updates depend on refresh rate and voxelization pass cost [S3, unofficial].
*   **Memory Complexity:** The voxel buffer size scales proportionally to $N^3$ [S3, unofficial].
*   **Performance:** High resolutions (e.g., 256) require significant VRAM and bandwidth [S3, unofficial].
*   **Strengths:** Provides a consistent, GPU-friendly data structure for ray marching and cone tracing [S3, unofficial]. Mipmap hierarchy enables efficient multi-resolution rendering [S3, unofficial].
*   **Limitations:** Dynamic updates can be costly if not optimized [S3, unofficial].

## Background
Voxel Volume Configuration is a core component of voxel-based rendering pipelines, particularly in the context of Virtual Voxel Global Illumination (VXGI) [S3, unofficial]. The method is implemented in various engines, often as a pre-processing step before the actual voxelization and rendering passes [S3, unofficial]. In scientific visualization (e.g., UCSF ChimeraX), similar concepts are used to configure volume data for molecular visualization, focusing on octant-based data management [S2].

## Sources
[S1] Tantenfisch/Voxels, https://github.com/Tantenfisch/Voxels, fetched 2026-10-26 (unofficial)
[S2] Command: volume, https://www.rbvi.ucsf.edu/chimerax/docs/user/commands/volume.html, fetched 2026-10-27
[S3] Looooong/Unity-SRP-VXGI, https://github.com/Looooong/Unity-SRP-VXGI, fetched 2026-10-28 (unofficial)
