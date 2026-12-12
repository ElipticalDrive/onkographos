# Slice to Binary Volume Conversion

Also called: Volume Data Loading from Slices

## Overview
This method converts a directory of ordered 2D image slices into a contiguous binary volume file (`.bin`) [S1, unofficial]. It assumes the slices are already sorted and spatially aligned, calculating the 3D grid dimensions based on the first slice's pixel width and the total slice count [S1, unofficial].

## How it works
**Inputs:**
- A directory of ordered 2D image slices [S1, unofficial].
- `BBOX_SIZE_X`: Fixed width of the bounding box in world units. Default: 5.0 [S1, unofficial].

**Outputs:**
- A binary volume file (`.bin`) containing the voxel data [S1, unofficial].
- Metadata describing the grid dimensions and bounding box [S1, unofficial].

**Data Structures:**
- `grid_dim`: A 3-tuple `(w, h, z)` representing the number of pixels in X, Y, and the number of slices Z [S1, unofficial].
- `bbox_size`: A 3-tuple `(x, y, z)` representing the physical dimensions of the volume in world units [S1, unofficial].

**Steps:**
1. Read the first slice image to determine its pixel width $w$ and height $h$ [S1, unofficial].
2. Count the total number of slices $N$ [S1, unofficial].
3. Calculate grid dimensions: $\text{grid\_dim} = (w, h, N)$ [S1, unofficial].
4. Calculate bounding box size. The X dimension is fixed by `BBOX_SIZE_X` [S1, unofficial]. The Y dimension is scaled proportionally to the aspect ratio of the pixel grid: $\text{bbox\_size}[0] = \text{BBOX\_SIZE\_X}$ and $\text{bbox\_size}[1] = (\text{BBOX\_SIZE\_X} / \text{grid\_dim}[0]) \times (\text{vol\_size}[1] / \text{vol\_size}[0]) \times \text{grid\_dim}[1]$ [S1, unofficial]. Here, $\text{vol\_size}[0] = w$ and $\text{vol\_size}[1] = h$ represent the pixel dimensions of the first slice [G]. The Z dimension of the bounding box is not specified [S1, unofficial].
5. Iterate through all slices in order, reading pixel data and writing it to the binary file [S1, unofficial].
6. Save the binary file with the computed metadata [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import os
import struct

def parse_image_dimensions(path):
    # Standard image header parsing logic [G]
    return 512, 512  # Example dimensions; replace with actual parsed values [G]

def convert_slices_to_binary(slice_dir, output_file, bbox_size_x=5.0):
    slice_files = sorted(os.listdir(slice_dir))
    first_slice_path = os.path.join(slice_dir, slice_files[0])
    w, h = parse_image_dimensions(first_slice_path)
    n_slices = len(slice_files)
    grid_dim = (w, h, n_slices)
    vol_size = (w, h)
    bbox_x = bbox_size_x
    bbox_y = (bbox_size_x / grid_dim[0]) * (vol_size[1] / vol_size[0]) * grid_dim[1]
    bbox_z = 1.0  # Not given in the sources [S1, unofficial]
    bbox_size = (bbox_x, bbox_y, bbox_z)
    with open(output_file, 'wb') as f:
        f.write(struct.pack('iii', *grid_dim))
        f.write(struct.pack('fff', *bbox_size))
        for slice_path in slice_files:
            with open(os.path.join(slice_dir, slice_path), 'rb') as s:
                f.write(s.read())
    return grid_dim, bbox_size
```

**Edge Cases and Pitfalls:**
- **Slice Ordering:** The method assumes slices are ordered [S1, unofficial].
- **Data Type:** The source does not specify the bit depth of the output binary data [S1, unofficial].
- **Bounding Box Z:** The Z-dimension of the bounding box is not defined in the source notes [S1, unofficial].

## Subtopics

### [Volume Data Loading (PNG Slices)](12777-volume-data-loading-png-slices.md)
Loads a single PNG image containing stacked 2D volume slices, parses its dimensions to reconstruct the 3D volume, converts pixel data to floating-point scalars, applies optional filtering, and optionally saves the result as a binary volume file. It handles raw raster images directly, differing from methods that require directory-based slice files or medical metadata parsing [G].

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1, unofficial].
- **Memory Complexity:** Not given in the sources [S1, unofficial].
- **Strengths:** Simple implementation; produces a compact binary file [S1, unofficial].
- **Limitations:** Assumes uniform slice spacing and alignment; data type is not standardized in the source [S1, unofficial].
- **When to use:** When slices are already sorted and aligned, and a simple raw binary format is sufficient [S1, unofficial].
- **When not to use:** Not given in the sources [S1, unofficial].

## Background
This method is part of a volume rendering preprocessing pipeline [S1, unofficial]. Origin and specific paper details are not given in the sources [S1, unofficial].

## Sources
[S1] GitHub - yuehaowang/volume_renderer: CUDA-based interactive volume ..., https://github.com/yuehaowang/volume_renderer, fetched 2026-10-29 (unofficial)
