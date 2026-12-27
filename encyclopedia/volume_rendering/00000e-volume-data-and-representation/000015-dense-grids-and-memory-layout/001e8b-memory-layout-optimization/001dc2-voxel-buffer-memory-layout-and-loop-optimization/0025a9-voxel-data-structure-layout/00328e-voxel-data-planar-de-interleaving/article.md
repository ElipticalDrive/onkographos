# Voxel Data Planar De-interleaving

Also called: Data Reduction with Reuse, DeInterleave, Planar Format, ReInterleave, Struct of Arrays (SoA) for Global Memory, Structs of Arrays, Voxel Data Planar Re-interleaving

## Overview
Voxel Data Planar De-interleaving converts an Array of Structures (AoS) layout into a Structure of Arrays (SoA) planar format to optimize global memory access patterns on GPUs and reduce storage overhead [S1, unofficial][S2, unofficial][S3]. While [Parent](3584-voxel-data-structure-layout.md) defines the general need for efficient memory layouts, this method specifically addresses the inefficiency of AoS where loading a single field (e.g., coordinate) into a cache line wastes significant bandwidth on unused sibling fields [S1, unofficial].

## How it works
### Inputs and Outputs
*   **De-interleaving Input:** An Array of Structures (AoS) containing voxel data, typically `TArray<FVoxelData>` or a linear buffer of interleaved fields [S2, unofficial].
*   **De-interleaving Output:** A planar Structure of Arrays (SoA) buffer (`TArray<uint8> OutPlanes`) where all values for a single attribute are stored contiguously [S2, unofficial].
*   **Re-interleaving Input:** A planar SoA buffer containing contiguous blocks for each attribute [S2, unofficial].
*   **Re-interleaving Output:** An Array of Structures (AoS) `TArray<FVoxelData>` named `OutData` [S2, unofficial].

### Data Structures
The core data structure for the planar format is a `VoxelList` struct containing parallel arrays [S1, unofficial]:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```cpp
struct VoxelList {
    ushort x[SIZE];
    ushort y[SIZE];
    ushort z[SIZE];
    ushort v[SIZE];
};
```
For the specific implementation in [S2, unofficial], the planar output `OutPlanes` is a single `uint8` buffer of size $N \times 4$, where $N$ is the number of voxels. The layout is strictly sequential: bytes $0$ to $N-1$ store MaterialID, bytes $N$ to $2N-1$ store Density, bytes $2N$ to $3N-1$ store BiomeID, and bytes $3N$ to $4N-1$ store Metadata [S2, unofficial].

### Algorithm Steps
1. **De-interleaving (AoS to SoA):** Converts interleaved voxel data into planar blocks [S2, unofficial].
    1. Let $N$ be the number of voxels (`Data.Num()`) [S2, unofficial].
    2. Allocate `OutPlanes` of size $N \times 4$ bytes [S2, unofficial].
    3. Obtain pointers to the four contiguous planes within `OutPlanes`: `Mat` points to `OutPlanes[0]`, `Den` points to `OutPlanes[N]`, `Bio` points to `OutPlanes[2N]`, `Meta` points to `OutPlanes[3N]` [S2, unofficial].
    4. Reinterpret the input `Data` buffer as a `uint8*` pointer `Src` [S2, unofficial].
    5. Iterate $i$ from $0$ to $N-1$: `Mat[i] = Src[i * 4 + 0]`, `Den[i] = Src[i * 4 + 1]`, `Bio[i] = Src[i * 4 + 2]`, `Meta[i] = Src[i * 4 + 3]` [S2, unofficial].
2. **Re-interleaving (SoA to AoS):** Converts planar blocks back into interleaved voxel structures [S2, unofficial].
    1. Let $N$ be the number of voxels (`NumVoxels`) [S2, unofficial].
    2. Allocate `OutData` of type `TArray<FVoxelData>` with size $N$ [S2, unofficial].
    3. Obtain pointers to the four contiguous planes from the input `Planes` buffer: `Mat`, `Den`, `Bio`, `Meta` [S2, unofficial].
    4. Reinterpret the output `OutData` buffer as a `uint8*` pointer `Dst` [S2, unofficial].
    5. Iterate $i$ from $0$ to $N-1$: `Dst[i * 4 + 0] = Mat[i]`, `Dst[i * 4 + 1] = Den[i]`, `Dst[i * 4 + 2] = Bio[i]`, `Dst[i * 4 + 3] = Meta[i]` [S2, unofficial].
3. **Data Reduction and Reuse (Variant Logic):** In swept-volume displays, data reduction is applied to save activated voxels and reuse slice data [S3].
    1. Define loop bounds: Slice $s$ from $0$ to $(N_{slice}/2 - 1)$, Radius $r$ from $1$ to $96$, Height $h$ from $1$ to $256$ [S3].
    2. Query memory based on panel coordinates [S3].
    3. If the query matches a termination condition, assign the corresponding color data from memory; otherwise, assign 0 [S3].
    4. Assign data for slices $(N_{slice}/2 + 1)$ to $N_{slice}$ by copying data from slices $0$ to $(N_{slice}/2 - 1)$ [S3].

### Parameters
*   **Global Memory Cache Line Size:** Typically 128 bytes on most hardware [S1, unofficial]. This can be queried via `CL_DEVICE_GLOBAL_MEM_CACHE_TYPE` [S1, unofficial].
*   **Maximum Struct Size:** To avoid AoS inefficiencies, the implementation limits structs inside an array to a maximum size of 8 bytes [S1, unofficial].
*   **Alignment Constraint:** An array of 2-byte values followed by an array of 4-byte values must contain an even number of entries to ensure the 4-byte array starts at a 4-byte aligned position [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def deinterleave_aos_to_soa(src_data: list, num_voxels: int) -> dict:
    mat = [0] * num_voxels
    den = [0] * num_voxels
    bio = [0] * num_voxels
    meta = [0] * num_voxels
    for i in range(num_voxels):
        base_index = i * 4
        mat[i] = src_data[base_index + 0]
        den[i] = src_data[base_index + 1]
        bio[i] = src_data[base_index + 2]
        meta[i] = src_data[base_index + 3]
    return {'Mat': mat, 'Den': den, 'Bio': bio, 'Meta': meta}

def reinterleave_soa_to_aos(planes: dict, num_voxels: int) -> list:
    dst = [0] * (num_voxels * 4)
    mat = planes['Mat']
    den = planes['Den']
    bio = planes['Bio']
    meta = planes['Meta']
    for i in range(num_voxels):
        base_index = i * 4
        dst[base_index + 0] = mat[i]
        dst[base_index + 1] = den[i]
        dst[base_index + 2] = bio[i]
        dst[base_index + 3] = meta[i]
    return dst
```

### Edge Cases and Pitfalls
*   **AoS Inefficiency:** In an AoS with 8-byte voxels, accessing one field (e.g., `x`) loads 128 bytes (16 voxels) into the cache, but only 2 bytes are used. This wastes 6/8 bytes per voxel [S1, unofficial].
*   **Struct Padding:** If a struct contains mixed sizes (e.g., `ushort` and `uint`), padding is added to align the largest member. For a Voxel struct with 2-byte coords and a 4-byte value, 1/6 of the memory is wasted due to alignment gaps [S1, unofficial].
*   **CPU-to-GPU Upload Alignment:** When uploading from CPU to GPU, an array of 2-byte values followed by an array of 4-byte values must have an even number of entries. An odd number of 2-byte entries causes the subsequent 4-byte array to start at a misaligned position, leading to errors [S1, unofficial].

## Subtopics

### VIPER Data File Layout
A modified file format for the VIPER renderer that stores grid coordinates and data values in separate sequential arrays to reduce file size and indicate mapped grids [S4, unofficial]. It differs from standard interleaved formats by separating all x, y, and z coordinates before the data values [S4, unofficial].
*   **Layout:** `[grid dimensions]` -> `[mapped grid flag (1 or 0)]` -> `[data flag value (if mapped)]` -> `[all x coordinates]` -> `[all y coordinates]` -> `[all z coordinates]` -> `[all data values]` [S4, unofficial].
*   **Parameters:** The mapped grid flag is an integer (1 or 0) written on a separate line after grid sizes. If 1, a data flag value follows on the next line [S4, unofficial].
*   **Performance:** Reduces file size from >42 MB to ~10 MB for a 100x100x100 cell grid [S4, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial][S2, unofficial][S3][S4, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial][S2, unofficial][S3][S4, unofficial].
*   **Performance:** On NVIDIA GeForce GTX TITAN X, this layout allows a warp to load all 32 x-coordinates in a single 128-byte cache line, significantly improving global memory access efficiency compared to AoS [S1, unofficial].
*   **Strengths:** Maximizes memory bandwidth utilization on GPUs by ensuring coalesced memory accesses; reduces file size in specific file formats (e.g., VIPER) [S1, unofficial][S4, unofficial].
*   **Limitations:** Misalignment errors can occur if array lengths are not even when mixing 2-byte and 4-byte arrays [S1, unofficial].

## Background
The concept of Structs of Arrays (SoA) for global memory optimization was detailed in the thesis "Eine adaptive, hybride Datenstruktur für Volumen Datensätze auf der GPU" (2016) by [S1, unofficial], which highlights the latency of global memory and the benefits of cache-line coalescing on OpenCL hardware. The specific implementation for voxel worlds (Material, Density, BiomeID, Metadata) is found in the open-source project `draquel/VoxelWorlds` [S2, unofficial]. Data reduction techniques using slice reuse for swept-volume displays were proposed in "An Improved Design of 3D Swept-Volume Volumetric Display" [S3]. The application of planar storage for file size reduction in volume visualization is documented in "Sampling Scattered Data Onto Rectangular Grids for Volume Visualization" (VIPER modifications) [S4, unofficial].

## Sources
[S1] Eine adaptive, hybride Datenstruktur für Volumen Datensätze auf der GPU, https://doi.org/10.34726/hss.2016.26562, fetched 2026-10-26 (unofficial)
[S2] draquel/VoxelWorlds, https://github.com/draquel/VoxelWorlds, fetched 2026-10-27 (unofficial)
[S3] An Improved Design of 3D Swept-Volume Volumetric Display, https://jcomputers.us/vol9/jcp0901-34.pdf, fetched 2026-10-28
[S4] DTIC ADA215533: Sampling Scattered Data Onto Rectangular Grids for Volume Visualization, https://archive.org/details/DTIC_ADA215533, fetched 2026-10-26 (unofficial)
