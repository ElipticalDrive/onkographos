# Atomic Color Averaging in Voxelization

Also called: Atomic Averaging for Voxel Compositing, Atomic RGBA8 average voxelization, Atomic Running Average Voxelization, Atomic Voxel Color Update, Integer Atomic Color Averaging

## Overview
Atomic Color Averaging is a GPU-based technique for compositing multiple fragment colors into a single voxel during parallel voxelization [S1, unofficial]. It solves the write-ordering problem where multiple triangles rasterize fragments into the same destination voxel in arbitrary order, which would otherwise cause flickering and non-time-coherent results during dynamic revoxelization [S2, unofficial]. Unlike standard rasterization where the ROP ensures ordered composition, this method uses integer atomic compare-and-swap operations to incrementally compute a running average of all incoming fragment colors [S1, S2, unofficial].

## How it works
**Inputs and Outputs:**
- Input: fragment shader outputs a 3D coordinate (`voxelCoord`) and a 3-component color (`color.rgb`) for each triangle fragment [S1, unofficial].
- Output: a 3D texture (`voxel3DData`) storing the averaged color and sample count per voxel [S1, unofficial].

**Data Structures:**
The voxel texture uses an unsigned integer format to store packed RGBA8 data [S1, unofficial]. Each voxel texel is a 32-bit unsigned integer (`uint`) packed as follows: bits 0-7 store the red component, bits 8-15 store green, bits 16-23 store blue, and bits 24-31 store the sample count in the alpha channel position [S2, unofficial]. The color components are stored as normalized unsigned integers (0-255) [S1, unofficial]. The sample count is stored as an 8-bit integer (0-255) [S1, unofficial]. This packing allows the entire state to be swapped atomically in a single 32-bit operation [S1, S2, unofficial].

**Algorithm Steps:**
1. **Initialization:** The voxel texture is initialized to zero [G].
2. **Fragment Processing:** For each fragment intersecting a voxel:
   a. Pack the current fragment color and an initial count of 1 into a `uint` [S1, unofficial]. The count is represented as $1/255.0$ in the alpha channel position, which corresponds to the integer value 1 when multiplied by 255 [S1, unofficial].
   b. Perform an atomic compare-and-swap on the voxel texture at `voxelCoord` [S1, unofficial]. The compare value (`prevUint`) is initialized to 0; the desired value (`nextUint`) is the packed data [S1, unofficial].
   c. If the swap fails (the returned `curUint` differs from `prevUint`), a race condition occurred [S1, unofficial]. The thread must:
      i. Unpack `curUint` to retrieve the current average color (`avg.rgb`) and the current sample count (`count`) [S1, unofficial].
      ii. Compute the new incremental moving average using the formula: $C_{i+1} = \frac{iC_i + x_{i+1}}{i+1}$, where $C_i$ is the current average, $x_{i+1}$ is the new value, and $i$ is the count of previous values [S2, unofficial].
      iii. Update the count to $count + 1$ [S1, unofficial].
      iv. Pack the new average color and the new count into `nextUint` [S1, unofficial].
      v. Retry the atomic compare-and-swap with the new `nextUint` and the updated `prevUint` (which is now `curUint`) [S1, unofficial].
   d. Repeat step 2c until the compare-and-swap succeeds (i.e., `curUint == prevUint`) [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def pack_unorm4x8(r, g, b, a):
    """Packs four normalized floats [0,1] into a uint.
    Layout matches convVec4ToRGBA8 from [S2, unofficial]:
    w(a) -> bits 24-31, z(b) -> 16-23, y(g) -> 8-15, x(r) -> 0-7."""
    return (int(a * 255.0) << 24) | (int(b * 255.0) << 16) | (int(g * 255.0) << 8) | int(r * 255.0)

def unpack_unorm4x8(val):
    """Unpacks a uint into four normalized floats [0,1]."""
    r = (val & 0xFF) / 255.0
    g = ((val >> 8) & 0xFF) / 255.0
    b = ((val >> 16) & 0xFF) / 255.0
    a = ((val >> 24) & 0xFF) / 255.0
    return r, g, b, a

def atomic_color_averaging(voxel3DData, voxelCoord, fragColor):
    # Initial pack: color + count of 1
    # Alpha channel holds the count. 1/255.0f represents count=1.
    nextUint = pack_unorm4x8(fragColor[0], fragColor[1], fragColor[2], 1.0 / 255.0)
    prevUint = 0
    # Hardware intrinsic: imageAtomicCompSwap(voxel3DData, voxelCoord, prevUint, nextUint)
    curUint = atomic_comp_swap(voxel3DData, voxelCoord, prevUint, nextUint)

    # Loop until no conflict
    while curUint != prevUint:
        prevUint = curUint

        # Unpack current value
        avg_r, avg_g, avg_b, avg_a = unpack_unorm4x8(curUint)

        # Extract count from alpha channel
        count = int(avg_a * 255.0)

        # Calculate new average: (avg.rgb * count + fragColor.rgb) / (count + 1)
        new_avg_r = (avg_r * count + fragColor[0]) / float(count + 1)
        new_avg_g = (avg_g * count + fragColor[1]) / float(count + 1)
        new_avg_b = (avg_b * count + fragColor[2]) / float(count + 1)

        # Update count
        new_count = count + 1

        # Pack new average and count
        nextUint = pack_unorm4x8(new_avg_r, new_avg_g, new_avg_b, new_count / 255.0)

        # Retry atomic compare-and-swap
        curUint = atomic_comp_swap(voxel3DData, voxelCoord, prevUint, nextUint)

    return unpack_unorm4x8(curUint)

def atomic_comp_swap(texture, coord, expected, desired):
    """Represents the GPU intrinsic imageAtomicCompSwap.
    Atomically compares texture[coord] with expected.
    If equal, writes desired and returns expected.
    If not equal, leaves texture unchanged and returns current value."""
    pass
```

**Parameters:**
- **Combination Scheme:** Simple arithmetic averaging is the default [S2, unofficial]. Coverage-based combination is mentioned as a sophisticated alternative but is not implemented [S2, unofficial].
- **Texture Format:** OpenGL 4.2 restricts image-atomic operations to 32-bit signed/unsigned integer types, which rarely match the RGBA8 or floating-point formats used for voxel grids [S2, unofficial].

**Edge Cases and Pitfalls:**
- **Overflow:** Using RGBA8 format causes overflow problems when summing values directly because only 8 bits are available per color component, necessitating incremental averaging [S2, unofficial].
- **Precision:** The 8-bit color components limit color precision, and incremental averaging is used to avoid direct summation overflow [S2, unofficial].
- **Performance:** Emulating atomic operations with compare-and-swap loops is significantly slower than native atomic add operations, dropping up to 25 times slower when many collisions occur [S2, unofficial].
- **Resolution Paradox:** Lower resolution voxelization can be slower than higher resolution because the number of collisions per voxel increases as voxel size grows [S2, unofficial].
- **API Restrictions:** OpenGL 4.2 restricts image atomic operations to 32-bit signed/unsigned integers, preventing direct use of `imageAtomicAdd` on floating-point textures [S2, unofficial].

## Subtopics

### [Sparse Voxel List and Indirect Commands](5682-sparse-voxel-list-and-indirect-commands.md)
This method fills a sparse voxel list during GPU-based voxelization to track occupied voxels. It uses the list to populate an indirect command buffer that restricts compute shader reads and writes to only occupied voxels, thereby reducing thread usage. It also leverages the list to unpack the final texture into RGBA8 format.

### [Non-Atomic Voxel Texture Update](12738-non-atomic-voxel-texture-update.md)
This method updates a voxel texture by averaging incoming fragment colors to reduce flickering artifacts, explicitly avoiding floating-point atomic operations. It differs from [Atomic Color Averaging in Voxelization](3529-atomic-color-averaging-in-voxelization.md) by performing a direct read-modify-write sequence instead of relying on hardware atomics.

### Temporal Synchronization for Voxel Coloring
This variant enables voxel-by-voxel coloring by temporally synchronizing the spatial position of generated voxels with the switching state of an LC color filter [S3]. It sets the femtosecond laser repetition frequency to 1 kHz and switches the LC color filter to different single colors (e.g., cyan, magenta, yellow) synchronized with the laser pulses [S3]. The filter refresh rate is 60 Hz, with a color switching interval of 17 pulses per color change [S3]. In demonstrations, a sphere with 472 voxels used seven different color values, and a flower with 1206 voxels used different colors for the stem, petals, and center [S3].

## Operating characteristics
**Time and Memory Complexity:**
- **Time:** The method involves a loop with atomic compare-and-swap operations [S1, unofficial]. The number of iterations depends on the collision rate [S2, unofficial]. In cases of high collisions, the emulation is up to 25 times slower than native atomic operations [S2, unofficial].
- **Memory:** The voxel texture stores one 32-bit integer per voxel [S1, S2, unofficial]. No additional dynamic memory is required for linked lists or buffers [S1, S2, unofficial].

**Measured Performance:**
Performance data from the Stanford Dragon mesh [S2, unofficial]:
- **RGBA8 Format:**
  - Resolution 128: 69.80 ms (Rasterization Merge)
  - Resolution 512: 31.40 ms (Rasterization Merge)
- **R32F Format (FP32 AtomicAdd Emulation):**
  - Resolution 128: 62.1 ms (Rasterization Merge)
  - Resolution 512: 30.74 ms (Rasterization Merge)
- **Comparison:** Native hardware atomic operations are significantly faster [S2, unofficial]. For example, at Resolution 128, R32F native atomic add takes 1.40 ms vs 62.1 ms for emulation [S2, unofficial].

**Strengths and Limitations:**
- **Strengths:** Simple implementation; no dynamic memory allocation; handles arbitrary write order; works with standard OpenGL 4.2 features [S1, S2, unofficial].
- **Limitations:** Slow under high collision rates; limited to 255 samples per voxel due to 8-bit alpha; precision loss from incremental averaging and 8-bit color storage [S2, unofficial].

**When to Use:**
- Suitable for real-time voxelization where collision rates are moderate and memory bandwidth is a constraint [S2, unofficial].
- Useful when floating-point atomics are not available or supported by the hardware/driver [S1, unofficial].

**When Not to Use:**
- High-resolution scenes with high triangle density leading to frequent voxel collisions [S2, unofficial].
- Applications where high collision rates would cause severe performance degradation [S2, unofficial].

## Background
The method was described in the context of real-time voxel cone tracing rendering [S1, unofficial]. It is based on techniques presented in "OpenGL Insights: Octree-Based Sparse Voxelization Using the GPU Hardware Rasterizer" by Cyril Crassin and Simon Green [S1, S2, unofficial]. The approach addresses the limitations of OpenGL 4.2's atomic operation support, which is restricted to 32-bit integers [S2, unofficial]. It is commonly used in GPU-based voxelization pipelines that require color compositing without external libraries or extensions like `NV_shader_atomic_float` [S1, unofficial].

## Sources
[S1] Voxel Cone Tracing Renderer - Graphics Programming Portfolio, https://otaviopeixoto1.github.io/portfolio/vctgi/, fetched 2026-10-27 (unofficial)
[S2] PDF K14190_text - Icare3D, https://icare3d.org/research/OpenGLInsights-SparseVoxelization.pdf, fetched 2026-10-29 (unofficial)
[S3] Colour volumetric display based on holographic-laser-excited graphics using drawing space separation, https://www.youtube.com/watch?v=W-CbMq23NKk, fetched 2026-10-28
