# Device Volume Snapshot

Also called: DeviceVolume, VXL-042 Storage, Volume Immutable Storage, toDevice

## Overview
The Device Volume Snapshot creates a compact, immutable representation of volume metadata and texture handles optimized for passing to CUDA kernels [S2, unofficial]. It differs from mutable buffer constructions by ensuring the volume data is immutable once built, allowing lightweight copying via shared internal resources [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A `Volume::Builder` containing cells defined by value, and texture handles for the volume data and optionally gradients [S1][S2, unofficial].
*   **Output:** A `DeviceVolume` struct containing device-ready texture handles and metadata [S2, unofficial].

**Data Structures:**
The core structure is `DeviceVolume` [S2, unofficial]. It contains the following fields [S2, unofficial]:
*   `field_tex`: `cudaTextureObject_t` – Handle to the volume texture [S2, unofficial].
*   `grad_tex`: `cudaTextureObject_t` – Handle to the gradient texture; can be 0 if not used [S2, unofficial].
*   `dim`: `int3` – Dimensions of the volume grid [S2, unofficial].
*   `voxel_size`: `float3` – Physical size of a single voxel [S2, unofficial].
*   `origin`: `float3` – Origin of the volume grid [S2, unofficial].
*   `value_range`: `float2` – Min and max values of the voxel data [S2, unofficial].
*   `density_scale`: `float` – Scaling factor for density [S2, unofficial].

**Internal Storage (Builder Phase):**
The `Volume` class uses a specific internal layout validated by "VXL-042" [S1]:
1. The `Builder` accepts `Cell` objects by value [S1].
2. The resulting `Volume` stores a local table of `Definition` objects [S1].
3. These definitions share their underlying `Data` [S1].
4. A compact grid of cells indexes this definition table, storing necessary orientation information [S1].
5. This design deduplicates definitions and keeps the storage compact [S1].

**Steps to Create Snapshot:**
1. **Build Volume:** Use `Volume::Builder` to set cells. The builder manages the internal deduplication and compact grid [S1].
2. **Finalize Volume:** Call `build()` on the builder to produce an immutable `Volume` snapshot. The old builder state is discarded, and the volume shares internal resources [S1].
3. **Initialize Device Struct:** Create a `DeviceVolume` instance. Populate its fields from the `Volume` description and texture handles [S2, unofficial].
4. **Commit to Device:** Pass the initialized struct to the device. In the reference implementation, this is done via `Scene::commit(cudaStream_t stream)`, which copies the host-side `DeviceScene` (`m_ds_host`) to the device-side pointer (`m_ds_dev`) [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def create_device_snapshot(builder, volume_desc, tex_handle, grad_handle):
    # Step 1: Build the immutable Volume
    volume = builder.build()  # Returns immutable Volume sharing internal resources [S1]

    # Step 2: Extract metadata and texture handles
    dim = volume.extents()  # [G]
    voxel_size = volume.voxel_size()  # [G]
    origin = volume.origin()  # [G]
    value_range = volume.value_range()  # [G]
    density_scale = volume.density_scale()  # [G]

    # Step 3: Construct DeviceVolume struct
    device_vol = {
        "field_tex": tex_handle,
        "grad_tex": grad_handle,
        "dim": dim,
        "voxel_size": voxel_size,
        "origin": origin,
        "value_range": value_range,
        "density_scale": density_scale
    }

    # Step 4: Copy to device
    # Sources do not specify the exact host-to-device copy mechanism beyond Scene::commit [S2, unofficial]
    return device_vol
```

**Edge Cases and Pitfalls:**
*   **Dangling Pointers:** The public API must not expose `std::span<const Cell>` or raw pointers/indices to the internal compact storage [S1]. Access must be done via `cell(position)` which returns values or views [S1]. This prevents invalidation when the internal grid changes or is accessed across snapshots [S1].
*   **Immutability:** Once `build()` is called, the `Volume` is immutable [S1]. Copying the `Volume` is lightweight because it shares internal resources [S1].
*   **Headless Operation:** The `Volume` must function without graphics or Entity dependencies [S1].

## Operating characteristics
*   **Memory:** The internal storage is compact due to definition deduplication and orientation indexing [S1]. The device snapshot is small, containing only metadata and texture handles [S2, unofficial].
*   **Performance:** Copying volumes is lightweight [S1]. The snapshot creation involves a single device copy of the metadata struct [S2, unofficial].
*   **Strengths:** Immutable design ensures thread safety for reading [S1]. Compact internal storage reduces memory footprint for sparse or repetitive data [S1]. Lightweight copying is supported [S1].
*   **Limitations:** Requires a builder phase [S1]. Internal API complexity follows the VXL-042 layout [S1].

## Background
The design is based on the Sparkle Voxel engine specification (V0.1.4) and the cuVRender CUDA-accelerated volume rendering engine [S1][S2, unofficial]. The "VXL-042" storage layout is a specific design constraint within the Sparkle engine to optimize cell storage [S1].

## Sources
[S1] V0.1.4 — Voxel engine design and implementation specification, https://github.com/EreliaStudio/Sparkle/pull/37, fetched 2026-10-26
[S2] Loveof1ife7/cuVRender-A-CUDA-Accelerated-Volume-Rendering-Engine, https://github.com/Loveof1ife7/cuVRender-A-CUDA-Accelerated-Volume-Rendering-Engine, fetched 2026-10-27 (unofficial)
