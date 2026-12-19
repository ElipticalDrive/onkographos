# GPU Instancing with Layered Offset for Volume Clouds

Also called: DrawMeshInstanced Cloud Rendering, Multi-layer Offset Clouds

## Overview
This method renders volumetric cloud appearance by using GPU instancing to draw multiple vertically offset layers of a base mesh, where each layer uses distinct noise sampling parameters to simulate depth and thickness [S1, unofficial]. It differs from ray-marching or parallax mapping by relying on discrete geometric layers with per-instance shader property variations to create a 3D noise-based volume effect [S1, unofficial].

## How it works
**Inputs:**
- Base mesh representing a cloud slice [S1, unofficial].
- Material with a shader supporting 3D Perlin noise sampling and instanced properties [S1, unofficial].
- Parameters: `layers` (count, range [1, 50], default 20), `thickness` (total vertical extent, range [0, 0.2f], default 0.1f), `clipThresPower` (exponent for alpha clipping, range [0.1f, 10], default 2f), `noiseTiling` (noise scale, range [0.1f, 10], default 4.0f) [S1, unofficial].

**Outputs:**
- Rendered cloud volume with perceived depth and volumetric texture [S1, unofficial].

**Data Structures:**
- **Instance Matrices:** Array of $N$ transformation matrices (where $N = \text{layers}$), set to the object's local-to-world matrix for all instances [S1, unofficial].
- **MaterialPropertyBlock (MPB) Arrays:** Three float arrays of size $N$, passed to the shader via `SetFloatArray`: `_PosOffset` (vertical offset), `_ClipThres` (alpha clip threshold), and `_NoiseTiling` (noise tiling scale) [S1, unofficial].

**Steps:**
1. **Initialize Arrays:** Create three arrays of size `layers` [S1, unofficial].
2. **Calculate Layer Parameters:** For each layer index $i$ from $0$ to `layers` - 1:
   a. Calculate normalized offset: $\text{offset} = \frac{i}{\text{layers}}$ [S1, unofficial].
   b. Calculate vertical position offset: $\text{PosOffset}[i] = \text{offset} \times \text{thickness}$ [S1, unofficial].
   c. Calculate clip threshold: $\text{ClipThres}[i] = \text{offset}^{\text{clipThresPower}}$ [S1, unofficial].
   d. Set noise tiling (constant across layers): $\text{NoiseTiling}[i] = \text{noiseTiling}$ [S1, unofficial].
3. **Assign to MPB:** Set the arrays into the MaterialPropertyBlock using keys `"_PosOffset"`, `"_ClipThres"`, and `"_NoiseTiling"` [S1, unofficial].
4. **Prepare Matrices:** Create an array of `layers` transformation matrices, all set to the object's local-to-world matrix [S1, unofficial].
5. **Draw Instanced Mesh:** Call the instanced draw function with the base mesh, material, matrices array, instance count (`layers`), MaterialPropertyBlock, `ShadowCastingMode` set to `Off`, and `receiveShadows` set to the component's setting [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class MaterialPropertyBlock:
    def __init__(self):
        self.arrays = {}
    def SetFloatArray(self, key, values):
        self.arrays[key] = values

class ShadowCastingMode:
    Off = "Off"

def draw_instanced(mesh, material, matrices, count, mpb, shadow_casting_mode, receive_shadows):
    # GPU instanced draw call implementation
    pass

def render_cloud_layers(base_mesh, material, transform_matrix, layers, thickness, clip_thres_power, noise_tiling):
    pos_offsets = [0.0] * layers
    clip_thres = [0.0] * layers
    noise_tiling_arr = [0.0] * layers

    for i in range(layers):
        offset = i / layers
        pos_offsets[i] = offset * thickness
        clip_thres[i] = offset ** clip_thres_power
        noise_tiling_arr[i] = noise_tiling

    mpb = MaterialPropertyBlock()
    mpb.SetFloatArray("_PosOffset", pos_offsets)
    mpb.SetFloatArray("_ClipThres", clip_thres)
    mpb.SetFloatArray("_NoiseTiling", noise_tiling_arr)

    matrices = [transform_matrix] * layers

    draw_instanced(
        mesh=base_mesh,
        material=material,
        matrices=matrices,
        count=layers,
        mpb=mpb,
        shadow_casting_mode=ShadowCastingMode.Off,
        receive_shadows=True
    )
```

**Edge Cases and Pitfalls:**
- **Shadow Casting:** If vertex offset is applied in the main pass, the default ShadowCaster pass may not apply the same offset, causing incorrect shadows [S1, unofficial]. Solution: Write a custom ShadowCaster pass that replicates the vertex offset logic [S1, unofficial].
- **iOS Shadow Aliasing:** Traditional shadow mapping on iOS may exhibit aliasing due to lack of shadow cascades [S1, unofficial].
- **Shader Requirements:** The shader must use 3D Perlin noise sampled against vertex coordinates (not 2D UVs) to achieve volumetric depth [S1, unofficial].
- **Shadow Receiving:** For PC (SS Shadow Mapping), ensure render queue $\le 2500$, include a ShadowCaster pass, enable receive shadows, and use shadow receiving macros in the shader [S1, unofficial]. For iOS, similar conditions apply but with traditional shadow mapping constraints [S1, unofficial].

## Operating characteristics
- **Time Complexity:** $O(L)$ for parameter setup where $L$ is the number of layers, followed by a single instanced draw call [G].
- **Memory Complexity:** $O(L)$ for storing instance matrices and MPB arrays [G].
- **Performance:** Efficient for moderate layer counts (default 20, range 1-50) as it leverages GPU instancing [S1, unofficial]. Performance degrades if layer count is very high due to increased draw overhead or fragment shader load [G].
- **Strengths:** Simple implementation, good volumetric appearance with 3D noise, easy parameter tuning [S1, unofficial].
- **Limitations:** Discrete layers may show artifacts if not blended properly; shadow casting requires custom passes; iOS shadow quality may be poor [S1, unofficial].
- **When to Use:** Real-time cloud rendering where performance is critical and high-fidelity volumetric ray-marching is not feasible [G].
- **When Not to Use:** When high-quality shadows with cascades are required, or when continuous volumetric effects are needed without layering artifacts [G].

## Background
This technique is based on GPU instancing and procedural noise rendering, as described in unofficial sources [S1, unofficial]. It builds on the principles of hardware instancing via draw calls [16221-hardware-instancing-via-draw-calls.md], extending them with layered offset and per-instance shader properties to simulate volume clouds [S1, unofficial]. The approach references 3D Perlin noise for texture generation [S1, unofficial] and draws inspiration from community implementations [S1, unofficial].

## Sources
[S1] ShuchangXu/VolumeCloud, https://github.com/ShuchangXu/VolumeCloud, fetched 2026-10-26 (unofficial)
