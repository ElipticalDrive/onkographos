# Texture Uniting (Multi-Channel Packing)

Also called: Multi-Channel Packing, Multi-Channel Volume Texture Optimization, Texture Packing/Unpacking Scheme

## Overview
Texture Uniting combines multiple separate 3D textures (e.g., noise, detail, light, mask) into a single multi-channel 3D texture (typically RGBA) to optimize GPU memory bandwidth and sampling performance [S1, unofficial]. It solves the problem of inefficient cache locality and high bandwidth usage when sampling from multiple independent volume textures [S2, unofficial].

## How it works
**Inputs:**
- $N$ source 3D textures $T_1, T_2, \dots, T_N$, where $N \le 4$ for standard RGBA packing [S1, unofficial].
- Dimensions $D_i = (W_i, H_i, D_i)$ for each source texture $T_i$ [S1, unofficial].
- Target unified texture dimension $U$ (assumed cubic, $U \times U \times U$) [S1, unofficial].

**Outputs:**
- A single unified 3D texture $T_{\text{united}}$ with format RGBA32 (8 bits per channel) [S3].

**Data Structures:**
- $T_{\text{united}}$: 3D texture array of size $U^3$. Each voxel stores a `float4` $(r, g, b, a)$ [S1, unofficial].

**Steps:**
1. **Initialize Unified Texture:** Create $T_{\text{united}}$ with dimensions $U \times U \times U$ and format RGBA32 [S3].
2. **Iterate Voxels:** For each voxel coordinate $(x, y, z)$ in $T_{\text{united}}$:
   a. **Normalize Coordinates:** Compute normalized coordinates for sampling source textures:
      $$coord = \left( \frac{x}{U}, \frac{y}{U}, \frac{z}{U} \right)$$
      [S1, unofficial]
   b. **Sample Source Textures:** For each source texture $T_i$ with dimension $D_i$:
      $$v_i = T_i.\text{SampleLevel}(\text{sampler\_linear\_clamp}, coord, 0)$$
      Use linear clamping to handle resolution differences between source textures and the unified texture [S1, unofficial].
   c. **Assign Channels:** Map the sampled values to the RGBA channels of $T_{\text{united}}[x,y,z]$ [S1, unofficial].
      - Example mapping [S1, unofficial]:
        - $r \leftarrow v_{\text{noise}}$
        - $g \leftarrow v_{\text{detail}}$
        - $b \leftarrow v_{\text{light}}$
        - $a \leftarrow v_{\text{mask}} / 32.0$ (normalized) [S1, unofficial]
   d. **Write:** Store the `float4` result in $T_{\text{united}}[x,y,z]$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Helper types and constants
class float3:
    def __init__(self, x, y, z): self.x, self.y, self.z = x, y, z
class float4:
    def __init__(self, r, g, b, a): self.r, self.g, self.b, self.a = r, g, b, a
sampler_linear_clamp = "linear_clamp" # Bilinear filtering with edge clamping [G]
RGBA32 = "RGBA32" # 8 bits per channel internal format [S3]

def create_3d_texture(width, height, depth, format):
    """Allocates a 3D texture array with the specified dimensions and format."""
    return Texture3D(width, height, depth, format)

class Texture3D:
    def __init__(self, w, h, d, fmt):
        self.w, self.h, self.d, self.fmt = w, h, d, fmt
        self.pixels = {}
    def sample_level(self, coord, mip_level, sampler):
        """Performs trilinear sampling with the given sampler state at mip_level 0."""
        # Standard hardware sampling logic [G]
        return 0.0
    def set_pixel(self, x, y, z, value):
        self.pixels[(x, y, z)] = value
    def commit(self):
        """Uploads the pixel data to GPU memory."""
        pass

def unite_textures(source_textures, unified_size):
    united_texture = create_3d_texture(unified_size, unified_size, unified_size, RGBA32)
    for x in range(unified_size):
        for y in range(unified_size):
            for z in range(unified_size):
                coord = float3(x / unified_size, y / unified_size, z / unified_size)
                samples = []
                for src_tex in source_textures:
                    val = src_tex.sample_level(coord, 0, sampler_linear_clamp)
                    samples.append(val)
                r, g, b, a = samples[0], samples[1], samples[2], samples[3] / 32.0
                united_texture.set_pixel(x, y, z, float4(r, g, b, a))
    united_texture.commit()
    return united_texture
```

**Parameters:**
- `unified_texture_size`: Integer dimension of the output unified texture (assumed cubic) [S1, unofficial].
- `noise_texture_size`, `detail_texture_size`, `light_texture_size`, `mask_texture_size`: Integer dimensions of the respective source textures [S1, unofficial].
- `Texture Format`: RGBA32 (8 bits per channel) [S3].

**Edge Cases and Pitfalls:**
- **2-Channel Performance:** A 2-channel volume texture is significantly slower on multiple GPU vendors and should be avoided [S2, unofficial].
- **Padding:** If only 2 channels are needed, pack them into a 3-channel texture with a zero-padded extra channel, or use two 1-channel textures if the padded channel consumes too much texture RAM [S2, unofficial].
- **Resolution Mismatch:** Using normalized coordinates with linear clamping allows filtering across resolution boundaries, but may introduce blurring if source textures have vastly different resolutions [S1, unofficial].

## Subtopics

### [Texture Packing Strategy](3196-texture-packing-strategy.md)
This method reduces GPU memory bandwidth usage by storing volume attributes in separate scalar textures instead of packing them into a single multi-channel texture. It prevents unnecessary memory transfer when only a subset of attributes is required for a specific computation, such as pressure solving. It differs from Texture Uniting by avoiding RGBA aggregation, thereby preventing the transfer of unused channels.

### PBR Material Channel Packing
Packs PBR material properties into standard texture formats: BaseColor and Alpha into RGBA, Metallic and Roughness into RGB (R=0, G=Roughness, B=Metallic) [S4, unofficial].
- **Step:** Pack BaseColor/Alpha: `np.concatenate([base_color, alpha], axis=-1)` [S4, unofficial].
- **Step:** Pack Metallic/Roughness: `np.concatenate([np.zeros_like(metallic), roughness, metallic], axis=-1)` [S4, unofficial].
- **Parameters:** `alphaMode: 'OPAQUE'`, `doubleSided: True` if not remesh else False [S4, unofficial].

## Operating characteristics
- **Time Complexity:** $O(U^3)$ for packing, where $U$ is the unified texture dimension [G]. Sampling is $O(1)$ per voxel [G].
- **Memory Complexity:** $O(U^3)$ for the unified texture [G]. Reduces overhead from multiple texture objects [S2, unofficial].
- **Performance:** Texture sampling a single multi-channel texture is faster than sampling multiple independent textures due to better cache locality [S2, unofficial].
- **Limitations:** Cannot combine more than 4 channels in a single RGBA texture [S2, unofficial]. Cannot handle different resolution grids or storage types for different channels within the same unified texture [S2, unofficial].
- **When to Use:** When all channels are coincident in the same 3D box and voxel grid [S2, unofficial].
- **When Not to Use:** When channels have different resolutions, different precisions, or are accessed sparsely/independently [S2, unofficial].

## Background
Texture Uniting is a technique used in custom volume rendering applications and procedural noise generation to optimize memory bandwidth and sampling performance [S1, unofficial][S3]. The technique is often implemented in shader code or texture generation pipelines [S3].

## Sources
[S1] furkanunsal42/VolumetricSmoke, https://github.com/furkanunsal42/VolumetricSmoke, fetched 2026-10-26 (unofficial)
[S2] Showing multiple volumes in a single volume rendering, https://github.com/vispy/vispy/issues/1156, fetched 2026-10-26 (unofficial)
[S3] Noise Textures, https://github.com/TylerDodds/VolumetricCloudsTutorial/blob/master/Assets/VolumetricCloudsTutorial/CloudDensity/NoiseTextures/NoiseTextures.md, fetched 2026-10-29
[S4] quantaji/o-voxel-gpu, https://github.com/quantaji/o-voxel-gpu, fetched 2026-10-29 (unofficial)
