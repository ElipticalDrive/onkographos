# Hardware-Filtered Data Textures

Also called: GPU Texture Format Selection for Sampling

## Overview
Hardware-Filtered Data Textures enable efficient single-fetch filtered lookups by mapping volume data to specific GPU texture formats that match the sampling kernel, avoiding the high cost of manual interpolation on integer textures [S1, unofficial]. Separate optimizations address host-to-device transfer bandwidth by selecting formats that avoid driver swizzling overhead [S2].

## How it works
**Inputs and Outputs:**
*   **Input:** Scalar volume data (uint8, uint16) or raw pixel buffers [S1, unofficial][S2].
*   **Output:** A GPU 3D texture configured for hardware-filtered sampling [S1, unofficial][S2].

**Data Structures:**
The method relies on OpenGL texture specifications to define how data is stored and interpreted [S1, unofficial][S2]. The critical fields are the internal format (determining bits per pixel and hardware interpretation) and the external format (determining the layout of components in memory) [S1, unofficial][S2].

**Steps:**
1.  **Select Format for uint8 Data:**
    *   Use the `R8` internal format [S1, unofficial].
    *   This maps 8-bit unsigned integers directly to the texture unit, enabling hardware trilinear filtering with a single fetch [S1, unofficial].
2.  **Select Format for uint16 Data:**
    *   Check for the `EXT_texture_norm16` extension support [S1, unofficial].
    *   If supported, use the `R16` internal format [S1, unofficial].
    *   This allows 16-bit unsigned integers to be sampled with hardware filtering [S1, unofficial].
    *   If the extension is missing, fall back to the integer path (manual interpolation) [S1, unofficial].
3.  **Optimize Transfer Bandwidth (NVIDIA Specific):**
    *   When loading data into graphics memory, use the `GL_BGRA` external format with `GL_RGBA8` internal format [S2].
    *   This avoids driver-side swizzling overhead because NVIDIA hardware internally stores 8-bit pixels in BGRA layout, matching Microsoft GDI pixel layout [S2].
    *   Target a texture size of 256 KB for optimal loading bandwidth on NVIDIA GeForce 6800 Ultra hardware [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def create_hardware_filtered_texture(data, data_type, hardware_vendor):
    # Step 1 & 2: Determine internal format based on data type
    if data_type == 'uint8':
        internal_format = 'R8'
    elif data_type == 'uint16':
        # Check for EXT_texture_norm16 extension support
        # Implementation detail not specified in sources [G]
        ext_supported = True
        if ext_supported:
            internal_format = 'R16'
        else:
            raise RuntimeError("EXT_texture_norm16 missing; use integer path")
    else:
        raise ValueError("Unsupported data type for hardware filtering")

    # Step 3: Determine external format for host-to-device transfer
    if hardware_vendor == 'nvidia' and data_type == 'uint8':
        external_format = 'BGRA'
        upload_internal_format = 'RGBA8'
    else:
        external_format = 'RED'
        upload_internal_format = internal_format

    # Allocate texture object and upload data to GPU memory
    # Driver handles pixel swizzling if external format mismatches hardware layout [G]
    texture_id = create_texture_id()
    bind_active_texture(texture_id)
    transfer_host_to_gpu(data, upload_internal_format, external_format)

    # Configure hardware trilinear filtering for single-fetch lookups
    configure_sampling_filters(texture_id, 'LINEAR_MIPMAP_LINEAR', 'LINEAR')
    return texture_id

def create_texture_id():
    """Allocate a new texture identifier in GPU memory [G]."""
    return 1

def bind_active_texture(tex_id):
    """Activate the texture for subsequent configuration [G]."""
    pass

def transfer_host_to_gpu(data, internal_fmt, external_fmt):
    """Transfer host memory to GPU texture storage with format conversion [G]."""
    pass

def configure_sampling_filters(tex_id, min_filter, mag_filter):
    """Set sampling behavior for the active texture [G]."""
    pass
```

**Parameters:**
*   `EXT_texture_norm16`: Required for uint16 hardware filtering [S1, unofficial].
*   Texture Size: 256 KB yields peak bandwidth on NVIDIA GeForce 6800 Ultra [S2].

**Edge Cases:**
*   **Missing Extension:** If `EXT_texture_norm16` is not available, uint16 data cannot use hardware filtering and must fall back to manual interpolation, which is 3–4× slower [S1, unofficial].
*   **Precision:** Filtered textures match the integer path to within one 8-bit step [S1, unofficial].
*   **Hardware Dependency:** Transfer bandwidth optimizations are highly hardware-dependent (specifically NVIDIA GeForce 6800 Ultra results cited) [S2].

## Subtopics

### Texture Format Optimization for Loading
This variant focuses on the host-to-device transfer phase [S2]. It identifies that NVIDIA graphics cards match Microsoft GDI pixel layout (BGRA) internally [S2]. Transferring non-BGRA data requires driver swizzling, which reduces bandwidth [S2]. The optimal texture format for loading is `GL_BGRA` external format with `GL_RGBA8` internal format [S2]. This optimization is specific to 8-bit textures and NVIDIA hardware [S2].

## Operating characteristics
**Time and Memory Complexity:**
*   **Sampling:** O(1) per sample with hardware filtering, as it performs one filtered fetch instead of eight manual fetches [S1, unofficial].
*   **Loading:** Bandwidth is maximized at specific texture sizes (256 KB on NVIDIA GeForce 6800 Ultra) [S2].

**Measured Performance:**
*   Manual trilinear filtering on integer textures is approximately 3–4× the GPU time per frame compared to hardware-filtered textures [S1, unofficial].
*   Hardware-filtered textures allow the kernel's cost to "mostly disappear" [S1, unofficial].

**Strengths and Limitations:**
*   **Strengths:** Significant performance gain for uint8 and uint16 data; images match integer path precision to within one 8-bit step [S1, unofficial].
*   **Limitations:** Requires specific extensions (`EXT_texture_norm16`) for uint16; transfer optimizations are hardware-specific (NVIDIA) [S1, unofficial][S2]. 32- and 64-bit integers remain on the exact integer path [S1, unofficial].

**When to Use:**
*   Use for uint8 and uint16 volume data when `EXT_texture_norm16` is supported and performance is critical [S1, unofficial].
*   Use BGRA upload format for 8-bit data on NVIDIA hardware to maximize load bandwidth [S2].

## Background
The method originates from GPU volume rendering optimizations for integer data [S1, unofficial], with transfer bandwidth optimizations detailed in research on large volume loading [S2].

## Sources
[S1] Volume rendering: progressive multiscale loading, sorted compositing, lighting and more from a histotomography fork (2.8 TB volume @ 16bits) - what, if anything, would be worth upstreaming?, https://github.com/google/neuroglancer/issues/1134, fetched 2026-10-26 (unofficial)
[S2] Distributed Shared Memory for Roaming Large Volumes, https://doi.org/10.1109/tvcg.2006.135, fetched 2026-10-26
