# GPU Instancing with Per-Instance Arrays

Also called: DrawMeshInstanced Arrays, MaterialPropertyBlock Instancing

## Overview
This method enables GPU instancing by passing fixed-size per-instance data arrays via `MaterialPropertyBlock` (MPB) rather than standard vertex buffers [S1, unofficial]. It differs from [Per-Instance Attribute Buffering](12563-per-instance-attribute-buffering.md) by using engine-specific property blocks instead of SSBOs/UBOs, and from [GPU Instancing with Texture Buffer Objects](22065-gpu-instancing-with-texture-buffer-objects.md) by relying on MPB flattening rather than raw texture buffers [S1, unofficial].

## How it works
**Inputs:** A mesh, a material, and a list of per-instance data arrays (e.g., `float[]` of size $K$) [S1, unofficial].
**Outputs:** Rendered instances with unique per-instance attributes [S1, unofficial].

**Data Structures:**
1. **Instance Data Buffer:** A flattened 1D array of floats. If each instance requires $K$ values, the buffer size is $K \times I$, where $I$ is the instance count [S1, unofficial].
2. **MaterialPropertyBlock:** Holds the flattened array as a property (e.g., `FloatArray`) [S1, unofficial].

**Steps:**
1. **Flatten Data:** For $I$ instances, each needing $K$ values, create a single array `data` of size $I \times K$. For instance $i$ and value index $j$ ($0 \le j < K$), the value $v_{i,j}$ is stored at index $i \times K + j$ [S1, unofficial].
2. **Assign to MPB:** Use the engine's API (e.g., `MaterialPropertyBlock.SetFloatArray`) to assign the flattened array to a named property on the material [S1, unofficial].
3. **Draw Instanced:** Call the instanced draw command passing the MPB and instance count $I$ [S1, unofficial].
4. **Shader Access:** In the vertex/fragment shader, use engine-specific macros (e.g., `UNITY_ACCESS_INSTANCED_PROP`) to read the property [S1, unofficial].
5. **Indexing:** Calculate the specific value for instance $i$ and component $j$ using manual indexing: `index = i * K + j` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def prepare_and_render(mesh, material, instance_count, per_instance_data):
    # per_instance_data is a list of lists, each inner list has K floats
    K = len(per_instance_data[0])
    # Flatten 2D data into 1D array of size I * K
    flattened_data = []
    for i in range(instance_count):
        for j in range(K):
            flattened_data.append(per_instance_data[i][j])
    # Assign to MPB
    mpb = MaterialPropertyBlock()
    mpb.SetFloatArray("_PerInstanceArray", flattened_data)
    # Engine API: submit instanced draw call with MPB
    # engine_draw_instanced(mesh, material, mpb, instance_count)

def compute_shader_index(instance_id, K, array_property):
    # Manual indexing for per-instance array
    base_index = instance_id * K
    val0 = array_property[base_index + 0]
    val1 = array_property[base_index + 1]
    return val0, val1
```

**Edge Cases and Pitfalls:**
* **Fixed Size Requirement:** GPU instancing does not natively support different array sizes per instance; all instances must use the same fixed size $K$ [S1, unofficial].
* **Manual Indexing:** Accessing flattened array data requires manual indexing (`ID * 8`) in the shader, which is noted as a problem to solve [S1, unofficial].
* **Render Queue:** Changing the Render Queue to control draw order breaks instancing. There is no documented solution for per-object render queue in instanced rendering [S1, unofficial].

## Subtopics

### [GPU Instancing with Texture Buffer Objects](22065-gpu-instancing-with-texture-buffer-objects.md)
This technique stores instance-specific attributes in a Texture Buffer Object (TBO) and reads them in a vertex shader. It sets itself apart from standard instancing by leveraging the texture memory hierarchy for instance data, which offers different caching characteristics or compatibility with specific shader models compared to standard uniform buffers. Choose it when texture memory caching benefits outweigh the overhead of TBO binding, or when targeting shader models that optimize texture buffer access. See [GPU Instancing with Texture Buffer Objects](22065-gpu-instancing-with-texture-buffer-objects.md).

## Operating characteristics
MPB updates can be slower than SSBO/UBO updates for large datasets due to engine overhead [S1, unofficial]. The method is suitable for moderate $K$ and $I$ [S1, unofficial]. Not given in the sources for exact time and memory complexity metrics.

## Background
Originated from Unity's `MaterialPropertyBlock` system and `Graphics.DrawMeshInstanced` API [S1, unofficial]. Used in real-time rendering for effects like volume clouds, particles, and dynamic objects with unique per-instance parameters [S1, unofficial].

## Sources
[S1] ShuchangXu/VolumeCloud, https://github.com/ShuchangXu/VolumeCloud, fetched 2026-10-26 (unofficial)
