# Hardware Instancing (Instance ID Lookup)

Also called: Hardware Instancing Pipeline, Hardware-controlled geometry instancing, Instancing Pipeline, Instancing with Instance ID, SV_InstanceID Lookup

## Overview
Hardware Instancing with Instance ID Lookup is a technique to draw many instances of a geometry using a single draw call by utilizing a system-provided Instance ID to look up instance-specific data (such as matrices) from a buffer or constant buffer within the vertex shader [S1, unofficial]. Unlike the standard instancing method which uses a second vertex buffer attached to the draw context containing unique data like world translation matrices, this single-buffer version using `SV_InstanceID` is less efficient because the driver cannot inline the data and hardware precaching is wasted [S1, unofficial]. It differs from Geometry Shader instancing by not requiring programmatic description of the template and having no restrictions on template geometry complexity [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A single vertex buffer containing template geometry, a buffer containing per-instance attributes (e.g., transformation matrices), and an instance count [S1, S2, unofficial].
*   **Output:** Transformed vertex positions for all instances [S2, unofficial].

**Data Structures:**
1.  **Input Layout:** Must include an element for the system value `SV_InstanceID` [S1, unofficial].
    *   Semantic Name: `"SV_InstanceID"`
    *   Format: `DXGI_FORMAT_R32_UINT` [S1, unofficial]
    *   Classification: `D3D11_INPUT_CLASSIFICATION_PER_VERTEX_DATA` [S1, unofficial]
    *   Aligned Element Offset: `D3D11_APPEND_ALIGNED_ELEMENT` [S1, unofficial]
2.  **Vertex Shader Input Structure:** Must include a `uint` field with the `SV_InstanceID` semantic [S1, unofficial].
    ```hlsl
    struct VS_INPUT
    {
        float4 Pos : POSITION;
        float3 Normal : NORMAL;
        uint Instance : SV_InstanceID;
    };
    ```
3.  **Per-Instance Attribute Buffer:** A buffer (e.g., Uniform Buffer, Texture Buffer, or Constant Buffer) storing instance-specific data indexed by the Instance ID [S2, unofficial].

**Steps:**
1.  **Configure Input Layout:** Add the `SV_InstanceID` element to the input layout description with format `DXGI_FORMAT_R32_UINT` and classification `PER_VERTEX_DATA` [S1, unofficial].
2.  **Modify Vertex Shader:** Update the vertex shader input structure to include a `uint` field with the `SV_InstanceID` semantic [S1, unofficial].
3.  **Execute Draw Call:** Call `DrawIndexedInstanced` specifying the index count, instance count, base vertex index, base instance index, and vertex buffer increment [S1, unofficial].
    *   Example: `pImmCtx->DrawIndexedInstanced(24, YOUR_INSTANCE_COUNT, 0, 0, 0);` [S1, unofficial]
4.  **GPU Reissue Geometry:** The GPU reissues the same template geometry repeatedly [S2, unofficial].
5.  **Increment Instance Identifier:** For each instance, a special register, the instance identifier, is incremented and exposed to the Vertex Shader [S2, unofficial].
6.  **Lookup Attributes:** The Vertex Shader uses the instance identifier to explicitly index per-instance attributes from a buffer [S2, unofficial].
    *   *Note:* If using Uniform Buffers, the maximum size is typically 64KB [S2, unofficial].
7.  **Transform Vertices:** After retrieving the correct attributes, the Vertex Shader performs coordinate transformations (object, world, view, projection) [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Constants matching the evidence
APPENDED_OFFSET = "D3D11_APPEND_ALIGNED_ELEMENT"
PER_VERTEX_CLASS = "D3D11_INPUT_CLASSIFICATION_PER_VERTEX_DATA"

# Input Layout Configuration
input_layout = [
    {"semantic": "POSITION", "format": "DXGI_FORMAT_R32G32B32_FLOAT", "class": PER_VERTEX_CLASS, "offset": 0},
    {"semantic": "NORMAL", "format": "DXGI_FORMAT_R32G32B32_FLOAT", "class": PER_VERTEX_CLASS, "offset": APPENDED_OFFSET},
    {"semantic": "SV_InstanceID", "format": "DXGI_FORMAT_R32_UINT", "class": PER_VERTEX_CLASS, "offset": APPENDED_OFFSET}
]

# Vertex Shader Input Structure
class VS_INPUT:
    def __init__(self, pos, normal, instance_id):
        self.Pos = pos
        self.Normal = normal
        self.Instance = instance_id

# Vertex Shader Logic
def vertex_shader(input: VS_INPUT, per_instance_buffer):
    # Lookup instance-specific data (e.g., world matrix) using Instance ID
    # This lookup is less efficient than using a second vertex buffer because the driver cannot inline the data and hardware precaching is wasted [S1, unofficial]
    instance_data = per_instance_buffer[input.Instance]
    # Perform coordinate transformations
    transformed_pos = instance_data.world_matrix * input.Pos
    return transformed_pos

# Draw Call Execution
def render(template_vertices, instance_count, per_instance_buffer):
    # GPU reissues the same template geometry repeatedly [S2, unofficial]
    for instance_id in range(instance_count):
        # Instance identifier register is incremented and exposed to the Vertex Shader [S2, unofficial]
        for vertex in template_vertices:
            vs_input = VS_INPUT(vertex.Pos, vertex.Normal, instance_id)
            vertex_shader(vs_input, per_instance_buffer)
```

**Parameters:**
*   **Uniform Buffer Max Size:** Typically 64KB [S2, unofficial].
*   **Instance Count:** Specified in the draw call [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Efficiency:** Using `SV_InstanceID` to look up data in a vertex shader is less efficient than using a second vertex buffer because the driver cannot inline the data, and hardware precaching/setup on the GPU wave front is wasted as the hardware must look up the related array entry for each vertex [S1, unofficial].
*   **System Value Limit:** The `SV_InstanceID` can be added to the input layout of any shader except the Pixel Shader, and only once in a draw call [S1, unofficial].
*   **Buffer Size Limits:** If using Uniform Buffers, the 64KB limit may require multiple draw calls or subregions of a larger buffer [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, S2, unofficial].
*   **Memory Complexity:** Limited to typically 64KB for uniform buffers, requiring multiple draw calls or subregions for larger datasets [S2, unofficial].
*   **Performance:** Less efficient than standard instancing with a second vertex buffer due to the inability to inline data and wasted hardware precaching [S1, unofficial].
*   **Strengths:** No restrictions on template geometry complexity; does not require programmatic description of the template [S2, unofficial].
*   **Limitations:** Limited by uniform buffer size (typically 64KB) if used for attribute storage; lookup overhead per vertex adds overhead compared to standard instancing [S1, S2, unofficial].
*   **When to Use:** Not given in the sources [S1, S2, unofficial].
*   **When Not to Use:** Standard instancing with a second vertex buffer is preferred when maximum performance is required, as the SV_InstanceID lookup method is less efficient [S1, unofficial].

## Background
Hardware instancing was introduced as a hardware-controlled pipeline for rendering identical objects in large quantities using a single draw call, without involving the Geometry Shader [S2, unofficial]. It was primarily intended for rendering multiple instances of relatively dense polygonal meshes with different attributes, but has been used for surfel and voxel rendering [S2, unofficial]. The technique allows the GPU to reissue the same template geometry repeatedly, with the instance identifier incremented and exposed to the Vertex Shader for each instance [S2, unofficial].

## Sources
[S1] Instancing with Directx11, https://gamedev.stackexchange.com/questions/170192/instancing-with-directx11, fetched 2026-10-26 (unofficial)
[S2] Hardware-accelerated geometry instancing for surfel and voxel rendering of scanned 4d media, http://133.5.19.150/papers/2010_2013/1-1-36.pdf, fetched 2026-10-31 (unofficial)
