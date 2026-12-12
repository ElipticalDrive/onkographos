# 3D Texture Representation (CPU/GPU Indexing)

Also called: 3D Texture Voxel Storage, Volume Header, Voxel Data Structure and Indexing, Voxel Data in 3D Texture, Voxel Grid Volumes

## Overview
3D Texture Representation stores voxel data in a dense 3D texture (`GL_TEXTURE_3D` or equivalent), mapping the voxel grid dimensions directly to the texture dimensions [S2, unofficial][S4]. It solves the problem of efficiently accessing volumetric data on the GPU by leveraging hardware-accelerated caching and filtering, serving as an alternative to instancing or chunked vertex buffers [S1, unofficial][S2, unofficial]. Unlike sparse structures like octrees, it fully utilizes hardware texture units but allocates memory for the entire bounding box, regardless of sparsity [S2, unofficial].

## How it works
**Inputs:** Voxel grid dimensions ($W, H, D$), and voxel data values [S2, unofficial][S4].
**Outputs:** A 3D texture object populated with voxel data, accessible via linear indexing on CPU and GPU [S1, unofficial][S4].

**Data Structures:**
The CPU-side representation uses a header and a flat array [S4].
*   `Int3`: A struct containing three integer fields `X`, `Y`, `Z` [S4].
*   `VolumeHeader`: Contains a `Size` field of type `Int3` representing the volume dimensions $(Size.X, Size.Y, Size.Z)$ [S4].
*   `VolumeBuffer<T>`: Contains a `Header` (`VolumeHeader`) and a `DataArray` of type `T[]` (flat 1D array) [S4].

**Indexing Formulas:**
The core mechanism converts 3D cubic coordinates $(X, Y, Z)$ to a 1D linear index [S3, unofficial][S4].

1.  **Cubic to Linear Index:**
    $$index = X + (Y \times Size.X) + (Z \times Size.X \times Size.Y)$$
    Where $X, Y, Z$ are the voxel coordinates and $Size.X$ is the volume width [S3, unofficial][S4].

2.  **Linear to Cubic Index:**
    $$X = index \mod Size.X$$
    $$Y = (index / Size.X) \mod Size.Y$$
    $$Z = (index / (Size.X \times Size.Y)) \mod Size.Z$$
    Integer division applies to `/` [S4].

**GPU Coordinate Conversion:**
On the GPU, normalized texture coordinates $(coord.x, coord.y, coord.z) \in [0, 1]$ convert to linear indices [S4]:
1.  Convert to integer 3D coordinates:
    $$intIndex3 = \lfloor coord \times _VolBufferSize \rfloor$$
    Where `_VolBufferSize` is the volume dimensions $(W, H, D)$ [S4].
2.  Compute linear index:
    $$index1D = intIndex3.x + (intIndex3.y \times size.x) + (intIndex3.z \times (size.x \times size.y))$$
    Where $size.x = W$ [S4].

**Population and Access:**
During voxelization, the voxel cell index is calculated and data is written directly into the texture or buffer [S2, unofficial]. No tree traversals or extra steps are required [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Int3:
    def __init__(self, x, y, z):
        self.X = x
        self.Y = y
        self.Z = z

class VolumeHeader:
    def __init__(self, size: Int3):
        self.Size = size

    def cubic_to_linear_index(self, index: Int3) -> int:
        return index.X + (index.Y * self.Size.X) + (index.Z * (self.Size.X * self.Size.Y))

    def linear_to_cubic_index(self, linear_index: int) -> Int3:
        w = self.Size.X
        h = self.Size.Y
        d = self.Size.Z
        x = linear_index % w
        y = (linear_index // w) % h
        z = (linear_index // (w * h)) % d
        return Int3(x, y, z)

class VolumeBuffer:
    def __init__(self, header: VolumeHeader, data_array):
        self.Header = header
        self.DataArray = data_array

    def get_voxel(self, pos: Int3):
        return self.DataArray[self.Header.cubic_to_linear_index(pos)]

    def set_voxel(self, pos: Int3, val):
        self.DataArray[self.Header.cubic_to_linear_index(pos)] = val

def sample_vol_gpu(coord_normalized, vol_buffer_size):
    # coord_normalized: (x, y, z) in [0, 1]
    # vol_buffer_size: (W, H, D)
    int_x = int(coord_normalized[0] * vol_buffer_size[0])
    int_y = int(coord_normalized[1] * vol_buffer_size[1])
    int_z = int(coord_normalized[2] * vol_buffer_size[2])
    # Clamp to valid range [G]
    int_x = max(0, min(int_x, vol_buffer_size[0] - 1))
    int_y = max(0, min(int_y, vol_buffer_size[1] - 1))
    int_z = max(0, min(int_z, vol_buffer_size[2] - 1))
    w = vol_buffer_size[0]
    h = vol_buffer_size[1]
    index1d = int_x + (int_y * w) + (int_z * (w * h))
    return index1d
```

**Edge Cases and Pitfalls:**
*   **Negative Coordinates:** If coordinates can be negative, wrapping is required: `if (x < 0) x += dim; x = x % dim;` [S3, unofficial].
*   **Sparse Memory:** The structure allocates memory for the entire grid volume ($W \times H \times D$) [S2, unofficial]. If the grid is sparse, a significant portion is empty but still allocated, limiting achievable image quality on memory-limited platforms [S2, unofficial].
*   **Texture Compression:** While compression (BC1-7) can reduce memory impact, it adds a runtime performance cost to all pipeline stages, not just voxelization [S2, unofficial].

## Subtopics

### [3D Texture Population for Gradient and Intensity](15390-3d-texture-population-for-gradient-and-intensity.md)
Encodes voxel gradients and normalized intensities into a 3D RGBA texture for GPU raycasting. It updates a volume texture by iterating over all voxels, calculating a linear index, and storing gradient components and intensity values into texture channels. The two referenced implementations diverge on channel packing: Source stores gradients in RGB and intensity in Alpha, while Source stores the raw voxel value in Alpha and gradients in RGB.

## Operating characteristics
*   **Time Complexity:** $O(1)$ for voxel access (index calculation) [S2, unofficial][S4].
*   **Memory Complexity:** $O(W \times H \times D)$, allocating memory for the entire bounding box [S2, unofficial].
*   **Performance:** High runtime performance due to hardware acceleration (caching, filtering) [S2, unofficial].
*   **Limitations:** Low memory efficiency for sparse volumes [S2, unofficial]. Texture compression mitigates memory but hurts performance [S2, unofficial].
*   **When to use:** When runtime performance is critical, the volume is dense, or hardware filtering is desired [S2, unofficial].
*   **When not to use:** When memory is limited and the volume is sparse [S2, unofficial].

## Background
This method is presented as a simple alternative to instancing for storing voxel data [S1, unofficial]. It is described as the simplest way to store voxel data, leveraging the fact that 3D textures have width, height, and depth equal to the voxel grid dimensions [S2, unofficial]. It was used in implementations prioritizing runtime performance and simplicity over memory optimization [S2, unofficial].

## Sources
[S1] How do I create a cube made out of smaller cubes (voxels)?, https://stackoverflow.com/questions/53039647/how-do-i-create-a-cube-made-out-of-smaller-cubes-voxels, fetched 2026-10-26 (unofficial)
[S2] Real-Time Ray Traced Voxel Global Illumination, https://doi.org/10.34626/0vdq-7m27, fetched 2026-10-26 (unofficial)
[S3] jaafersheriff/Cloud-Renderer, https://github.com/jaafersheriff/Cloud-Renderer, fetched 2026-10-27 (unofficial)
[S4] Volume rendering - Mixed Reality | Microsoft Learn, https://learn.microsoft.com/en-us/windows/mixed-reality/develop/native/volume-rendering, fetched 2026-10-27
