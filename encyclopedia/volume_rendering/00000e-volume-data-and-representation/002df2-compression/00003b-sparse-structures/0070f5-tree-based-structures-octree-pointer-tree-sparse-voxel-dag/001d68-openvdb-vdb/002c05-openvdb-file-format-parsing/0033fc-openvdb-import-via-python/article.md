# OpenVDB Import via Python

Also called: OpenVDB Python Import, VDB Import

## Overview
This method converts seismic SEG-Y data into the OpenVDB format using Python, and imports the resulting VDB file into a rendering engine (specifically Unreal Engine 5) for sparse voxel texture (SVT) rendering [S1, unofficial]. It addresses handling massive datasets (e.g., 4.4 GB) that exceed standard 32-bit integer limits for memory addressing and buffer sizes, which causes import crashes and rendering artifacts [S1, unofficial]. It is distinguished from generic VDB loading by its specific focus on the Python-side conversion pipeline and the subsequent engine-side integer overflow fixes required for large-scale sparse volumes [S1, unofficial].

## How it works
The process involves two distinct phases: Python-based conversion to VDB and engine-side import with overflow corrections [S1, unofficial].

**Inputs:** SEG-Y formatted seismic data files [S1, unofficial].
**Outputs:** OpenVDB 14 file (e.g., `Kolumbo.vdb`) [S1, unofficial].

**Data Structures:**
*   **SEG-Y Data:** Raw seismic traces [S1, unofficial].
*   **OpenVDB Grid:** Sparse voxel grid using hierarchical tree structures (Octree) [S1, unofficial].
*   **Precision:** 8-bit per voxel value is specified for the target dataset [S1, unofficial].
*   **CPU Representation:** Internal compression scheme using occupancy bits, storing only non-empty voxels (~2.6 billion in the Kolumbo dataset) [S1, unofficial].
*   **GPU Upload Buffer:** Contains compressed tile data padded for interpolation and mip levels [S1, unofficial].

**Steps:**
1. Initialize a Python environment with `segyio` for SEG-Y parsing and OpenVDB Python bindings [S1, unofficial].
2. Load the SEG-Y data using `segyio` [S1, unofficial].
3. Map the seismic data to voxel coordinates [S1, unofficial].
4. Construct the OpenVDB grid, ensuring sparse storage (occupancy bits) to handle non-empty voxels efficiently [S1, unofficial].
5. Save the grid to an OpenVDB 14 file [S1, unofficial].
6. If the initial import crashes, chunk the VDB data into at least four chunks [S1, unofficial].
7. Identify integer types in the import function `SVT::FResources::CompressTiles(...)` that cause access violations [S1, unofficial].
8. Change index types from `int32` (signed) to `uint32` (unsigned) to support the full range of non-empty voxel counts (~2.6 billion) [S1, unofficial].
9. Identify integer overflows in the upload buffer calculations [S1, unofficial].
10. Modify the return type of the Render Hardware Interface (RHI) function to `uint64` and compute the total buffer size correctly [S1, unofficial].

**Formulas:**
Total upload buffer size calculation:
$$ \text{Total Size} = N_{\text{voxels}} \times \text{Padding Factor} \times \text{Mip Factor} $$
Where:
*   $N_{\text{voxels}} = 2.6 \times 10^9$ bytes (compressed size of non-empty voxels) [S1, unofficial].
*   $\text{Padding Factor} = (18/16)^3 \approx 1.424$ (padding $16^3$ tiles to $18^3$ voxels for trilinear interpolation) [S1, unofficial].
*   $\text{Mip Factor} = \sum_{n=0}^{\infty} (1/2)^{3n} = \frac{1}{1 - (1/2)^3} \approx 1.143$ (sum of all 3D mip levels) [S1, unofficial].
*   $\text{Total Size} \approx 2.6 \times 10^9 \times 1.424 \times 1.143 = 4.2318432 \times 10^9$ bytes [S1, unofficial].
*   Limit: $2^{32} = 4.294 \times 10^9$ bytes [S1, unofficial].

**Parameters:**
*   $N_{\text{voxels}}$: 2.6 billion non-empty voxels [S1, unofficial].
*   Tile base size: $16^3$ voxels [S1, unofficial].
*   Padded tile size: $18^3$ voxels [S1, unofficial].
*   Mip level decay: $(1/2)^3$ per level [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Rendering Artifacts:** After fixing the CPU import crash, lower parts of the dataset may still display incorrectly due to a second `int32` overflow during GPU upload [S1, unofficial]. Approximately 2.1 billion of 2.6 billion voxels upload correctly, leaving one-fifth incorrect [S1, unofficial].
*   **Shader Types:** The compute shader (`UpdateSparseVolumeTexture.usf`) uses `uint32` for upload, expecting 4GB support [S1, unofficial]. The overflow occurs in the CPU-side upload-buffer size calculations and the RHI memory size function [S1, unofficial].
*   **Performance:** Correct implementation achieves ~20 fps for the Kolumbo dataset without artifacts [S1, unofficial]. Initial import without fixes crashes; with chunking but without overflow fixes, ~10 fps with artifacts [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def calculate_upload_buffer_size(num_voxels: int) -> int:
    """Calculate total GPU upload buffer size, preventing 32-bit integer overflow."""
    padding_factor = (18 / 16) ** 3
    mip_factor = 1.0 / (1.0 - (1.0 / 2.0) ** 3)
    total_size = num_voxels * padding_factor * mip_factor
    return int(total_size)  # Must be stored as uint64 in C++/RHI

def fix_rhi_memory_size() -> int:
    """Modify RHI return type to uint64 and return calculated buffer size.
    Source specifies modifying: virtual uint64 FDynamicRHI::RHIComputeMemorySize(FRHITexture* TextureRHI) [S1, unofficial]."""
    return calculate_upload_buffer_size(2600000000)
```
[S1, unofficial]

## Subtopics

### GPU Upload Buffer Overflow Fix
A specific variant of the import process focusing on the GPU-side memory allocation [S1, unofficial]. It addresses the issue where the upload buffer size calculation overflows a 32-bit integer, causing incorrect indexing of lower tiles [S1, unofficial]. It requires modifying the RHI function `RHIComputeMemorySize` to return `uint64` and ensuring the total buffer size ($4.23 \times 10^9$ bytes) is correctly computed and allocated [S1, unofficial]. This fix is critical for datasets with ~2.6 billion non-empty voxels where the padded and mip-mapped size approaches the 4GB limit [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not explicitly given, but rendering performance is measured at ~20 fps for the full Kolumbo dataset [S1, unofficial].
*   **Memory Complexity:** The dataset uses sparse storage with occupancy bits, storing only non-empty voxels (~2.6 billion) [S1, unofficial]. The upload buffer size is ~4.23 GB [S1, unofficial].
*   **Performance:** ~20 fps for the Kolumbo dataset after fixes [S1, unofficial]. Initial import without fixes crashes; with chunking but without overflow fixes, ~10 fps with artifacts [S1, unofficial].
*   **Strengths:** Handles massive datasets (4.4 GB) that exceed standard 32-bit limits [S1, unofficial]. Efficient sparse storage [S1, unofficial].
*   **Limitations:** Requires specific engine-side code modifications (RHI return type, index types) [S1, unofficial]. Chunking is still required (at least 4 chunks), which is less ideal than loading the entire dataset in one go [S1, unofficial].
*   **When to use:** When rendering large-scale seismic or scientific data in Unreal Engine 5 using OpenVDB [S1, unofficial].

## Background
The method originates from the challenge of rendering large volume datasets in Unreal Engine 5, specifically the Kolumbo seismic dataset [S1, unofficial]. The conversion from SEG-Y to VDB was performed using a Jupyter Notebook with `segyio` and OpenVDB Python bindings [S1, unofficial]. The import issues and fixes were documented in a survey on rendering large volume datasets in UE5 [S1, unofficial]. The OpenVDB format version used is 14 [S1, unofficial].

## Sources
[S1] Rendering Large Volume Datasets in Unreal Engine 5: A Survey, https://arxiv.org/abs/2504.07485, fetched 2026-10-27 (unofficial)
