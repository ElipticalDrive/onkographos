# PLY Export Format
## Overview
Exports a 3D Gaussian cloud (positions, colors, opacities, scales, and rotations) to the PLY file format [S1, unofficial]. It differs from generic point cloud exports by including the full parametric definition of each Gaussian primitive (opacity, scale, rotation) rather than just position and color, and uses a binary little-endian layout for compactness [S1, unofficial]. The method builds on [Point Cloud I/O](15926-point-cloud-i-o.md) by extending the standard vertex property set with Gaussian-specific attributes [S1, unofficial].

## How it works
**Inputs:** A Gaussian cloud object containing arrays for positions ($N \times 3$), colors ($N \times 3$ in $[0,1]$), and optional arrays for opacities ($N \times 1$), scales ($N \times 3$), and rotations ($N \times 4$, quaternions) [S1, unofficial].
**Outputs:** A binary PLY file [S1, unofficial].
**Data Structures:** The file consists of an ASCII header followed by binary vertex data [S1, unofficial].
- **Header:** ASCII text defining the format and properties [S1, unofficial].
- **Vertex Data:** Binary records for each of the $N$ Gaussians [S1, unofficial].

**Steps:**
1. **Write Header:**
   - Write the string `"ply\n"` [S1, unofficial].
   - Write the string `"format binary_little_endian 1.0\n"` [S1, unofficial].
   - Write the string `"element vertex %d\n"` where `%d` is the number of Gaussians $N$ [S1, unofficial].
   - Write the position properties: `"property float x\n"`, `"property float y\n"`, `"property float z\n"` [S1, unofficial].
   - Write the color properties: `"property uchar red\n"`, `"property uchar green\n"`, `"property uchar blue\n"` [S1, unofficial].
   - If opacities are present, write: `"property float opacity\n"` [S1, unofficial].
   - If scales are present, write: `"property float scale_0\n"`, `"property float scale_1\n"`, `"property float scale_2\n"` [S1, unofficial].
   - If rotations are present, write: `"property float rot_0\n"`, `"property float rot_1\n"`, `"property float rot_2\n"`, `"property float rot_3\n"` [S1, unofficial].
   - Write the string `"end_header\n"` [S1, unofficial].

2. **Write Vertex Data:**
   For each Gaussian $i$ from $0$ to $N-1$:
   - **Position:** Write `positions[i]` as three little-endian floats (`<fff`) [S1, unofficial].
   - **Color:** Scale `colors[i]` by 255, clip values to $[0, 255]$, cast to unsigned 8-bit integers (`uint8`), and write as three unsigned chars (`<BBB`) [S1, unofficial].
   - **Opacity (if present):** Write `opacities[i][0]` as one little-endian float (`<f`) [S1, unofficial].
   - **Scale (if present):** Write `scales[i]` as three little-endian floats (`<fff`) [S1, unofficial].
   - **Rotation (if present):** Write `rotations[i]` as four little-endian floats (`<ffff`) [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import struct
import numpy as np

def export_ply(filename, positions, colors, opacities=None, scales=None, rotations=None):
    """
    Export Gaussian cloud to PLY format.
    
    Args:
        filename (str): Output file path.
        positions (np.ndarray): Shape (N, 3), float32.
        colors (np.ndarray): Shape (N, 3), float32 in [0, 1].
        opacities (np.ndarray, optional): Shape (N, 1), float32.
        scales (np.ndarray, optional): Shape (N, 3), float32.
        rotations (np.ndarray, optional): Shape (N, 4), float32 (quaternions).
    """
    N = positions.shape[0]
    header_lines = [
        "ply",
        "format binary_little_endian 1.0",
        f"element vertex {N}",
        "property float x",
        "property float y",
        "property float z",
        "property uchar red",
        "property uchar green",
        "property uchar blue"
    ]
    if opacities is not None:
        header_lines.append("property float opacity")
    if scales is not None:
        header_lines.extend(["property float scale_0", "property float scale_1", "property float scale_2"])
    if rotations is not None:
        header_lines.extend(["property float rot_0", "property float rot_1", "property float rot_2", "property float rot_3"])
    header_lines.append("end_header")
    header = "\n".join(header_lines) + "\n"

    with open(filename, 'wb') as f:
        f.write(header.encode('ascii'))
        for i in range(N):
            f.write(struct.pack('<fff', *positions[i]))
            color_uint8 = np.clip(colors[i] * 255, 0, 255).astype(np.uint8)
            f.write(struct.pack('<BBB', *color_uint8))
            if opacities is not None:
                f.write(struct.pack('<f', opacities[i][0]))
            if scales is not None:
                f.write(struct.pack('<fff', *scales[i]))
            if rotations is not None:
                f.write(struct.pack('<ffff', *rotations[i]))
```

**Parameters:**
- `positions`: Required. $N \times 3$ array of Gaussian centers [S1, unofficial].
- `colors`: Required. $N \times 3$ array of RGB values in $[0, 1]$ [S1, unofficial].
- `opacities`: Optional. $N \times 1$ array of scalar opacity values [S1, unofficial].
- `scales`: Optional. $N \times 3$ array of scale factors [S1, unofficial].
- `rotations`: Optional. $N \times 4$ array of quaternion components [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Color Clipping:** Colors must be clipped to $[0, 255]$ after scaling by 255 to prevent overflow when casting to `uint8` [S1, unofficial].
- **Optional Fields:** Opacity, scale, and rotation properties are only included in the header and data if the corresponding availability flags are true [S1, unofficial].
- **Endianness:** The format is explicitly `binary_little_endian` [S1, unofficial].

## Subtopics

### PLY File Writer for Gaussian Clouds
Writes a Gaussian cloud to a PLY file format, including positions, RGB colors, opacity, scale, and rotation parameters [S1, unofficial]. It is identical to the main method but explicitly emphasizes the conditional writing of optional fields (opacity, scale, rotation) based on availability flags [S1, unofficial]. It is chosen when the Gaussian cloud contains full parametric data and needs to be preserved in a standard visualization format [S1, unofficial]. Link: [PLY Export Format](15927-ply-export-format.md).

### 3DGS PLY Export
Executes an export command specifying a training config path and an output directory [S2, unofficial]. Generates `splat.ply` in the specified output directory upon success [S2, unofficial]. The `--load-config` parameter specifies the path to the training `config.yml` file [S2, unofficial]. The `--output-dir` parameter specifies the directory for the exported PLY file [S2, unofficial]. Link: [PLY Export Format](15927-ply-export-format.md).

## Operating characteristics
**Time Complexity:** Not given in the sources [S1, unofficial].
**Memory Complexity:** Not given in the sources [S1, unofficial].
**Performance:** Not given in the sources [S1, unofficial].
**Strengths:** Not given in the sources [S1, unofficial].
**Limitations:** Not given in the sources [S1, unofficial].

## Background
The PLY (Polygon File Format) is a common format for 3D geometric data [G]. The export method adapts the standard PLY structure to include Gaussian-specific parameters (opacity, scale, rotation) alongside position and color [S1, unofficial]. This allows tools like MeshLab and CloudCompare to visualize the Gaussians as points with additional attributes [S1, unofficial].

## Sources
[S1] Laityperfect7/GaussianScan-Recon, https://github.com/Laityperfect7/GaussianScan-Recon, fetched 2026-10-27 (unofficial)
[S2] 動画から3D Gaussian Splattingを作成してNVIDIA Omniverseに取り込む手順, https://qiita.com/devgamesan/items/b5be3dc9727f0a2c1a13, fetched 2026-10-28 (unofficial)
