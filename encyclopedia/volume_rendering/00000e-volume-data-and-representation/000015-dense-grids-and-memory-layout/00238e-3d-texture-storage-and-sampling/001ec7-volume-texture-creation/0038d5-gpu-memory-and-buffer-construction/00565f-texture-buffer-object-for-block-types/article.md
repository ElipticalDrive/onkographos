# Texture Buffer Object for Block Types

Also called: Buffer Texture, TBO, TBO color lookup

## Overview
A technique to reinterpret a buffer object as a texture using `glTexBuffer`, allowing direct memory access via texture sampling functions [S1, unofficial]. It stores block type colors or indices in a Texture Buffer Object (TBO) and binds it as a texture so shaders can look up values based on block type indices [S2, unofficial]. This method avoids the padding overhead of Uniform Buffer Objects (UBOs) or Shader Storage Buffer Objects (SSBOs) when dealing with small integer types like `uint8_t` [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** A host-side array of block type identifiers (e.g., `uint8_t`) or color values [S1, unofficial].
- **Output:** A GPU-accessible texture sampler bound to a texture unit, returning the value at a specific 1D index derived from 3D coordinates [S1, unofficial].

**Data Structures:**
1. **Host Data:** An array of `uint8_t` values representing block types [S1, unofficial]. Layout follows standard C array conventions `data[z][y][x]` [S1, unofficial].
2. **Shader Uniform:** A buffer sampler (`usamplerBuffer` or `samplerBuffer`) [S1, unofficial].
3. **GPU Buffer:** A buffer object bound to `GL_TEXTURE_BUFFER` [S1, unofficial].
4. **GPU Texture:** A texture object bound to `GL_TEXTURE_BUFFER`, linked to the buffer via `glTexBuffer` [S1, unofficial].

**Steps:**
1. **Define Shader Uniform:** In GLSL, declare a uniform buffer sampler [S1, unofficial].
2. **Generate Buffer:** Create a buffer object and bind it to `GL_TEXTURE_BUFFER` [S1, unofficial].
3. **Upload Data:** Upload the host data to the buffer [S1, unofficial].
4. **Generate Texture:** Create a texture object and bind it to `GL_TEXTURE_BUFFER` [S1, unofficial].
5. **Link Buffer to Texture:** Use `glTexBuffer` to reinterpret the buffer's memory as a texture with a specific internal format [S1, unofficial]. For `uint8_t` data, use `GL_R8UI` [S1, unofficial].
6. **Bind to Texture Unit:** Bind the texture to a texture unit (e.g., unit 0) and set the uniform location [S2, unofficial].
7. **Sample in Shader:** Calculate the 1D index from 3D voxel coordinates and fetch the value [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Host side: define struct with uint8_t elements
struct terrain_data:
    data: array[16][16][16] of uint8_t
terrain_data = get_terrain_data()
tbo = glGenBuffers(1)
glBindBuffer(GL_TEXTURE_BUFFER, tbo)
glBufferData(GL_TEXTURE_BUFFER, sizeof(terrain_data), terrain_data.data, GL_STATIC_DRAW)
tex = glGenTextures(1)
glBindTexture(GL_TEXTURE_BUFFER, tex)
glTexBuffer(GL_TEXTURE_BUFFER, GL_R8UI, tbo)
glActiveTexture(GL_TEXTURE0)
glBindTexture(GL_TEXTURE_BUFFER, tex)
glUniform1i(texture_uniform_id, 0)

# Shader side
uniform usamplerBuffer terrainData
def main():
    # Index calculation assumes C-style layout: data[z][y][x]
    index = voxel.z * 256 + voxel.y * 16 + voxel.x
    terrainType = texelFetch(terrainData, int(index)).r
    # Use terrainType to lookup color or set block type
```

**Formulas:**
- **1D Index Calculation:**
  $$ \text{index} = z \times (Y \times X) + y \times X + x $$
  Where $X, Y, Z$ are the dimensions of the grid [S1, unofficial]. For a 16x16x16 grid:
  $$ \text{index} = z \times 256 + y \times 16 + x $$

**Parameters:**
- **OpenGL Version:** 3.1 or higher [S1, unofficial].
- **Internal Format:** `GL_R8UI` for `uint8_t` data [S1, unofficial]. For float colors, `GL_R32F` or `GL_RGBA32F` may be used, but `GL_R8UI` is sufficient for block type indices [S2, unofficial].

**Edge Cases and Pitfalls:**
- **Coordinate Mapping:** The 3D to 1D coordinate mapping assumes standard C array conventions (`data[z][y][x]`) [S1, unofficial]. If the host uses `data[x][y][z]`, the calculation must be flipped [S1, unofficial].
- **Data Type Mismatch:** Ensure the internal format in `glTexBuffer` matches the host data type [S1, unofficial].
- **Buffer Updates:** To update data, bind the buffer and call `glBufferData` or `glBufferSubData` [S1, unofficial].

## Subtopics

### Shader Storage Buffer Object (SSBO)
A mechanism to send large arrays of data (like voxel block types) to shaders, treating the data like texture data rather than uniform data [S1, unofficial]. It is available in OpenGL 4.3 or higher [S1, unofficial]. Unlike TBOs, SSBOs do not require texture sampling functions; data is accessed directly via array indexing in the shader [S1, unofficial]. However, updating data requires rebinding the SSBO and calling `glBufferData` or similar update methods [S1, unofficial]. SSBOs handle larger datasets that exceed the 65kb limit of Uniform Buffers, but require newer OpenGL versions [S1, unofficial].

## Operating characteristics
- **Time Complexity:** $O(1)$ for data access in the shader, as texture sampling is a constant-time operation [G].
- **Memory Complexity:** $O(N)$ where $N$ is the number of elements in the buffer [G]. No additional padding is required for `uint8_t` data, unlike UBOs/SSBOs which may pad to 4-byte boundaries [S1, unofficial].
- **Performance:** Efficient for small to medium-sized datasets [G].
- **Strengths:** Avoids padding overhead, available since OpenGL 3.1, simple implementation [S1, unofficial].
- **Limitations:** Limited to 1D indexing, requires texture sampling functions [S1, unofficial].
- **When to Use:** When dealing with small integer types like `uint8_t` and needing efficient, padding-free data transfer to shaders [S1, unofficial].
- **When Not to Use:** When using OpenGL versions older than 3.1 or when complex data structures are required [S1, unofficial].

## Background
The Texture Buffer Object (TBO) technique was introduced in OpenGL 3.1 as a way to efficiently transfer data to shaders without the padding overhead of uniform buffers [S1, unofficial]. It is particularly useful in voxel-based rendering where block types are stored as small integers [S1, unofficial]. The method has been widely adopted in game development and real-time rendering applications for its simplicity and efficiency [G].

## Sources
[S1] How to send an array of int to my shader, https://stackoverflow.com/questions/50476631/how-to-send-an-array-of-int-to-my-shader, fetched 2026-10-26 (unofficial)
[S2] jshrake/lexov, https://github.com/jshrake/lexov, fetched 2026-10-27 (unofficial)
