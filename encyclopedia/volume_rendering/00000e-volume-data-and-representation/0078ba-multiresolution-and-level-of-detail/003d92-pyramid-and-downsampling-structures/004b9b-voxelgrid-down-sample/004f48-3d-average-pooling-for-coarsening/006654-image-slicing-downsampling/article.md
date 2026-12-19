# Image Slicing & Downsampling

Also called: 2D Slice Extraction and Coarsening, Data Downsampling and Visualization Enhancements, Slicing and Downsampling

## Overview
This method extracts 2D planar slices from 3D volumetric data and reduces spatial resolution to enable visualization on systems with limited memory or rendering capabilities [S1, unofficial][S2, unofficial]. It serves as a lightweight alternative to full 3D volume rendering, allowing for the inspection of scalar fields and RGBA modalities (such as bathymetry) on commodity hardware [S2, unofficial]. Unlike the parent method [3D Average Pooling for Coarsening](13934-3d-average-pooling-for-coarsening.md), which coarsens the entire 3D dataset, this approach operates on 2D projections or subsets, significantly reducing the data volume for terminal plotting or 2D visualization tools [S1, unofficial][S2, unofficial].

## How it works
**Inputs:**
- A 3D volume $V$ of dimensions $D_x \times D_y \times D_z$ with scalar or RGBA values [S1, unofficial][S2, unofficial].
- Target 2D resolution $R_{target} = (W_{target}, H_{target})$ [S2, unofficial].
- Slicing axis $A \in \{x, y, z\}$ and slice index $s$ [S1, unofficial].

**Outputs:**
- A 2D image $I$ of size $W_{target} \times H_{target}$ [S1, unofficial][S2, unofficial].

**Data Structures:**
- The input volume is stored in a contiguous array or distributed partition (e.g., `tpt::volume<3_D, T>`) [S1, unofficial].
- The output is a 2D image structure (e.g., `tpt::image<2_D, T>`) [S1, unofficial].

**Steps:**

1. **Slice Extraction:** Iterate over the two axes not equal to $A$. Set the third axis to $s$. Map 3D indices to 2D image coordinates [S1, unofficial].
   - If slicing along $z$ (extracting $xy$ plane): $I(u, v) = V(u, v, s)$ [S1, unofficial].
   - If slicing along $y$ (extracting $xz$ plane): $I(u, v) = V(u, s, v)$ [S1, unofficial].
   - If slicing along $x$ (extracting $yz$ plane): $I(u, v) = V(s, u, v)$ [S1, unofficial].
   In distributed implementations, local contributions are gathered from partitions and aggregated into the 2D slice buffer [S1, unofficial].

2. **Downsampling:** If the extracted slice resolution $(W_{src}, H_{src})$ exceeds $R_{target}$, reduce the resolution (e.g., from 376x295 to 256x192) [S2, unofficial]. Two methods are supported:
   - *Strided Sampling:* Compute stride $S = \lfloor \frac{W_{src}}{W_{target}} \rfloor$ (and similarly for height). For each new cell, sample $f$ at `unroll(i) * stride` [S1, unofficial].
   - *Accumulation (Box Filter):* Accumulate scaled values into target cells: $g(cx, cy) += f(i, j) \times \text{scale}$, where $\text{scale} = \frac{W_{target}}{W_{src}}$ [S1, unofficial].

3. **Visualization Overlay (Optional):** Overlay auxiliary data onto the first slice or RGBA views for scientific datasets [S2, unofficial]: transparent coastline maps, longitude/latitude grids, date/time stamps, and bathymetry as an RGBA modality [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def extract_and_downsample(volume_3d, slice_axis, slice_idx, target_width, target_height):
    # 1. Extract Slice
    if slice_axis == 0:
        slice_2d = [[volume_3d[slice_idx][y][z] for z in range(len(volume_3d[0][0]))] for y in range(len(volume_3d[0]))]
    elif slice_axis == 1:
        slice_2d = [[volume_3d[x][slice_idx][z] for z in range(len(volume_3d[0][0]))] for x in range(len(volume_3d))]
    else:
        slice_2d = [[volume_3d[x][y][slice_idx] for y in range(len(volume_3d[0]))] for x in range(len(volume_3d))]
    src_h, src_w = len(slice_2d), len(slice_2d[0])

    # 2. Downsample using Accumulation
    scale_x = target_width / src_w
    scale_y = target_height / src_h
    output_image = [[0.0] * target_width for _ in range(target_height)]

    for y in range(src_h):
        for x in range(src_w):
            ty = int(y * scale_y)
            tx = int(x * scale_x)
            if ty < target_height and tx < target_width:
                output_image[ty][tx] += slice_2d[y][x] * scale_x * scale_y
    return output_image
```

**Edge Cases:**
- If `target_width` or `target_height` is 0, division by zero occurs [G].
- Source-to-target coordinate mapping must clamp indices to valid ranges to prevent out-of-bounds access [G].

## Operating characteristics
- Enables visualization of large datasets (e.g., year-long animations) on desktop systems that cannot load full-resolution 3D data [S2, unofficial].
- Loses 3D context compared to full volume rendering, making it unsuitable for inspecting complex internal structures that require volumetric integration [S2, unofficial].

## Background
This technique was developed to address the limitations of desktop systems in handling large scalar datasets and animations, particularly in oceanographic research [S2, unofficial]. It was used in conjunction with the VIRVO visualization system to allow researchers to view data on commodity PCs without special software installations [S2, unofficial]. The method was also implemented in the TPT (Tensor Processing Toolkit) for distributed volume processing [S1, unofficial].

## Sources
[S1] jwbuurlage/TPT, https://github.com/jwbuurlage/TPT, fetched 2026-10-26 (unofficial)
[S2] "Volume Rendering with Animation of Gulf Stream Currents", http://web.eng.ucsd.edu/~jschulze/publications/Ehrens2005.pdf, fetched 2026-10-29 (unofficial)
