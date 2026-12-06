# Voxel Neighbor Packing with Directional Iteration

Also called: Voxel Data Processing with Neighbor Packing and Directional Iteration, subcube processing, view/integrate/layer/z-shade rendering

## Overview
A method to process voxel data efficiently by packing four neighboring voxels into one INT32 variable to allow skipping zero regions, while maintaining correct back-to-front rendering order based on a pre-computed boolean `forward.x` [S1, unofficial]. It operates on fixed-width subcubes with byte-level packing to accelerate rendering passes [S1, unofficial].

## How it works
**Inputs:**
- `subcube.data`: A 3D array of `SHORT` voxels, accessed via slices `subcube.data[idx.z][idx.y][idx.x]` [S1, unofficial].
- `subcube.image`: A 2D output array indexed by fixed-point coordinates, type `BYTE` or `INT` depending on mode [S1, unofficial].
- `threshold.value`: Minimum voxel intensity to be considered opaque/visible [S1, unofficial].
- `z.cut.i`: Maximum Z-depth for rendering; voxels with $Z > z.cut.i$ are clipped [S1, unofficial].
- `forward.x`: Boolean flag determining processing order along the X-axis (TRUE: low-to-high index, FALSE: high-to-low) [S1, unofficial].
- `layer.value`: Constant value for LAYER mode [S1, unofficial].
- `unit.step.*`: Fixed-point increments for X, Y, Z coordinates [S1, unofficial].
- `idx.step.*`: Integer increments for voxel indices [S1, unofficial].
- `idx.start.*`, `z.count`, `y.count`, `x.count`: Loop initialization and bounds [S1, unofficial].

**Outputs:**
- `subcube.image`: The rendered 2D projection [S1, unofficial].

**Data Structures:**
- `dummy`: A 32-bit integer (`INT32`) holding four consecutive `SHORT` voxels [S1, unofficial].
- `dummy.byte`: A byte-array view of `dummy`, where `dummy.byte[0]` to `dummy.byte[3]` correspond to the four voxels, with `dummy.0 IS dummy.byte[0]` [S1, unofficial].
- Fixed-point accumulators: `zxi, zyi, zzi` (Z-axis), `yxi, yyi, yzi` (Y-axis), `xxi, xyi, xzi` (X-axis) [S1, unofficial]. These track the current position in 16.1 fixed-point format, where `INT xyi.16.1` denotes truncation to the integer part [S1, unofficial].

**Algorithm Steps:**
1. Initialize Z-loop: Set `idx.z = idx.start.z`, `zxi = start.xi`, `zyi = start.yi`, `zzi = start.zi` [S1, unofficial]. Loop `z.count` times (restricted by `idx.run.z`) [S1, unofficial].
2. Initialize Y-loop: Set `idx.y = idx.start.y`, `yxi = zxi`, `yyi = zyi`, `yzi = zzi` [S1, unofficial]. Loop `y.count` times (restricted by `idx.run.y`) [S1, unofficial]. Access slice `short = subcube.data.slice[idx.y]` and retype as `[SCDX >> 2] INT short_i` [S1, unofficial].
3. Initialize X-loop: Set `idx.x = idx.start.x`, `xxi = yxi`, `xyi = yyi`, `xzi = yzi` [S1, unofficial]. Loop `x.count` times (restricted by `idx.run.x`) [S1, unofficial].
4. Pack and Skip: Load four consecutive voxels into `dummy` [S1, unofficial]. Check if `dummy == 0` [S1, unofficial]. If all zero, skip four voxels by adding `unit.step.4` to `xxi, xyi, xzi` and incrementing `idx.x` by 4 [S1, unofficial].
5. Process Voxels: If not all zero, process each of the four voxels individually in order determined by `forward.x` [S1, unofficial]. If TRUE, process `dummy.byte[0]` to `dummy.byte[3]`; if FALSE, process `dummy.byte[3]` to `dummy.byte[0]` [S1, unofficial]. After each voxel, increment `xxi, xyi, xzi` by `unit.step.xxi, unit.step.xyi, unit.step.xzi` [S1, unofficial].
6. Voxel Processing Logic: For each voxel `v`, if `(v > threshold.value) AND (xzi < z.cut.i)`, apply mode-specific logic to `subcube.image[INT(xyi.16.1)][INT(xxi.16.1)]` [S1, unofficial].
7. Increment Y-loop: After X-loop, increment `idx.y` by `idx.step.y`, and `yxi, yyi, yzi` by `unit.step.yxi, unit.step.yyi, unit.step.yzi` [S1, unofficial].
8. Increment Z-loop: After Y-loop, increment `idx.z` by `idx.step.z`, and `zxi, zyi, zzi` by `unit.step.zxi, unit.step.zyi, unit.step.zzi` [S1, unofficial].

**Formulas:**
- VIEW mode: `subcube.image[INT(xyi.16.1)][INT(xxi.16.1)] := v` [S1, unofficial].
- INTEGRATE mode: `density = subcube.image[INT(xyi.16.1)][INT(xxi.16.1)]`; `IF density < 255: density = min(255, density + 1)`; write back `density` [S1, unofficial].
- LAYER mode: `subcube.image[INT(xyi.16.1)][INT(xxi.16.1)] := layer.value` [S1, unofficial].
- Z SHADE mode: `subcube.image[INT(xyi.16.1)][INT(xxi.16.1)] := BYTE((INT(xzi.16.1)) >> 1)` [S1, unofficial].

**Parameters:**
- `threshold.value`: Minimum voxel intensity to be considered opaque/visible [S1, unofficial].
- `z.cut.i`: Maximum Z-depth for rendering; voxels beyond this are clipped [S1, unofficial].
- `forward.x`: Boolean indicating rendering direction along X-axis; TRUE processes lower index to higher, FALSE processes reverse [S1, unofficial].

**Pitfalls:**
- When skipping 4 voxels, the fixed-point accumulators (`xxi, xyi, xzi`) must be incremented by `unit.step.4` to maintain correct coordinate mapping for subsequent processing [S1, unofficial].
- Processing order must respect `forward.x` to ensure correct occlusion in back-to-front rendering; incorrect order causes visual artifacts [S1, unofficial].
- Endianness determines which physical byte corresponds to which voxel index; the source assumes `dummy.0` maps to `dummy.byte[0]` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def process_subcube(subcube_data, subcube_image, threshold_value, z_cut_i, forward_x, layer_value, mode,
                    idx_start_z, idx_start_y, idx_start_x, idx_step_z, idx_step_y, idx_step_x,
                    z_count, y_count, x_count, unit_step_zxi, unit_step_zyi, unit_step_zzi,
                    unit_step_yxi, unit_step_yyi, unit_step_yzi, unit_step_xxi, unit_step_xyi, unit_step_xzi,
                    unit_step_4_xxi, unit_step_4_xyi, unit_step_4_xzi):
    # 1. Initialize Z-loop
    idx_z = idx_start_z
    zxi = start_xi
    zyi = start_yi
    zzi = start_zi

    for _ in range(z_count):
        # 2. Initialize Y-loop
        idx_y = idx_start_y
        yxi = zxi
        yyi = zyi
        yzi = zzi

        slice_data = subcube_data[idx_z]

        for _ in range(y_count):
            # 3. Initialize X-loop
            idx_x = idx_start_x
            xxi = yxi
            xyi = yyi
            xzi = yzi

            # 4. Pack and Skip / 5. Process Voxels
            i = 0
            while i < x_count:
                if i + 3 < x_count:
                    # Pack four consecutive voxels into a list simulating dummy.byte[0..3]
                    packed = [slice_data[idx_x + 0], slice_data[idx_x + 1],
                              slice_data[idx_x + 2], slice_data[idx_x + 3]]

                    # Check if all zero
                    if packed[0] == 0 and packed[1] == 0 and packed[2] == 0 and packed[3] == 0:
                        # Skip 4 voxels
                        idx_x += idx_step_x * 4
                        xxi += unit_step_4_xxi
                        xyi += unit_step_4_xyi
                        xzi += unit_step_4_xzi
                        i += 4
                        continue

                    # Process individually based on forward.x
                    order = [0, 1, 2, 3] if forward_x else [3, 2, 1, 0]
                    for idx in order:
                        v = packed[idx]
                        # 6. Voxel Processing Logic
                        if v > threshold_value and xzi < z_cut_i:
                            idx_2d = (int(xyi / 2), int(xxi / 2))  # Fixed-point 16.1 truncation
                            if mode == "VIEW":
                                subcube_image[idx_2d] = v
                            elif mode == "INTEGRATE":
                                density = subcube_image[idx_2d]
                                if density < 255:
                                    density = min(255, density + 1)
                                subcube_image[idx_2d] = density
                            elif mode == "LAYER":
                                subcube_image[idx_2d] = layer_value
                            elif mode == "Z SHADE":
                                subcube_image[idx_2d] = int(xzi / 2) >> 1
                        # Increment accumulators after each voxel
                        xxi += unit_step_xxi
                        xyi += unit_step_xyi
                        xzi += unit_step_xzi
                    i += 4
                else:
                    # Handle remainder (not multiple of 4)
                    v = slice_data[idx_x]
                    if v > threshold_value and xzi < z_cut_i:
                        idx_2d = (int(xyi / 2), int(xxi / 2))
                        if mode == "VIEW":
                            subcube_image[idx_2d] = v
                        elif mode == "INTEGRATE":
                            density = subcube_image[idx_2d]
                            if density < 255:
                                density = min(255, density + 1)
                            subcube_image[idx_2d] = density
                        elif mode == "LAYER":
                            subcube_image[idx_2d] = layer_value
                        elif mode == "Z SHADE":
                            subcube_image[idx_2d] = int(xzi / 2) >> 1
                    xxi += unit_step_xxi
                    xyi += unit_step_xyi
                    xzi += unit_step_xzi
                    idx_x += idx_step_x
                    i += 1

            # 7. Increment Y-loop
            idx_y += idx_step_y
            yxi += unit_step_yxi
            yyi += unit_step_yyi
            yzi += unit_step_yzi

        # 8. Increment Z-loop
        idx_z += idx_step_z
        zxi += unit_step_zxi
        zyi += unit_step_zyi
        zzi += unit_step_zzi
```

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Performance:** Highly efficient for sparse volumes or volumes with large empty regions, as the `dummy == 0` check allows skipping four voxels at once [S1, unofficial]. Performance degrades if most voxels are non-zero, as the overhead of unpacking and individual processing remains [S1, unofficial].
- **Strengths:** Simple implementation, low memory overhead, effective for skipping empty space [S1, unofficial].
- **Limitations:** Requires fixed-size subcubes (multiples of 4 voxels in X) and respects endianness-dependent byte mapping [S1, unofficial].
- **When to use:** When rendering semi-dense volumes with significant empty space, and when hardware supports efficient 32-bit integer operations [S1, unofficial].
- **When not to use:** For very dense volumes where skipping is rare, or for volumes with irregular structures that don't align with the packing grid [S1, unofficial].

## Background
Described in a technical report on voxel data processing methods [S1, unofficial]. The method was designed to optimize rendering performance by reducing memory bandwidth and leveraging parallel processing elements (PEs) [S1, unofficial]. It is part of a pipeline that includes subcube processing and merging [S1, unofficial].

## Sources
[S1] DTIC ADA245410: Voxel Data Processing on a Transputer Network, https://archive.org/details/DTIC_ADA245410, fetched 2026-10-26 (unofficial)
