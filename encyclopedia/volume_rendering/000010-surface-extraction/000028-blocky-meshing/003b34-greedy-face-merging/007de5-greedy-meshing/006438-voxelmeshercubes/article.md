# VoxelMesherCubes

## Overview
VoxelMesherCubes generates a mesh representing cubic voxels directly from color values stored in a `VoxelBuffer.CHANNEL_COLOR` channel [S1]. Unlike its parent [Greedy Meshing](18808-greedy-meshing.md), which optimizes for triangle count via quad merging, VoxelMesherCubes focuses on faithful geometric representation of individual cubes, though it optionally supports greedy merging [S1]. It differs from [Voxel Meshing via Column Flushing](21370-voxel-meshing-via-column-flushing.md) by generating individual cube faces rather than merged column segments, making it suitable for standard vertex color rendering without custom shader logic for color mapping [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A `VoxelBuffer` containing color data in `CHANNEL_COLOR` [S1]. An optional `Image` for `generate_mesh_from_image` [S1].
*   **Output:** A `Mesh` resource where colors are stored in the `COLOR` vertex attribute [S1].

**Data Structures:**
*   **VoxelBuffer:** Stores voxel colors; interpretation depends on `color_mode` [S1].
*   **VoxelColorPalette:** Maps voxel indices to colors in `COLOR_MESHER_PALETTE` mode [S1].

**Algorithm Steps:**
1.  Read voxel colors from `VoxelBuffer.CHANNEL_COLOR` [S1].
2.  Apply `color_mode` to determine the final vertex color for each voxel face [S1].
3.  Generate mesh geometry for cubic voxels [S1].
4.  If `greedy_meshing_enabled` is true, merge contiguous faces with identical colors to reduce polygon count [S1].
5.  Assign `opaque_material` or `transparent_material` based on the alpha value of the generated colors [S1].
6.  Use `set_material_by_index` to assign materials by index (0 for opaque, 1 for transparent) [S1].

**Formulas:**
*   **8-bit RAW conversion:** $C_{out} = C_{in} \times \frac{255}{3}$ where $C_{in} \in [0, 3]$ [S1].
*   **16-bit RAW conversion:** $C_{out} = C_{in} \times 17$ where $C_{in} \in [0, 15]$ [S1].
*   **32-bit RAW conversion:** $C_{out} = C_{in}$ where $C_{in} \in [0, 255]$ [S1].
*   **Shader Palette mapping:** $COLOR.r = \frac{V}{255.0}$, $COLOR.g = 0$, $COLOR.b = 0$, $COLOR.a = P[V].a$ where $V$ is the voxel value and $P$ is the palette [S1].

**Parameters:**
*   `color_mode` (`ColorMode` enum): Determines color interpretation. Default: `COLOR_RAW` (0) [S1].
*   `greedy_meshing_enabled` (`bool`): Enables greedy meshing to merge contiguous faces of the same color. Default: `true` [S1].
*   `opaque_material` (`Material`): Material for opaque parts [S1].
*   `transparent_material` (`Material`): Material for transparent parts (alpha < max) [S1].
*   `palette` (`VoxelColorPalette`): Required for `COLOR_MESHER_PALETTE` [S1].

**Edge Cases and Pitfalls:**
*   `COLOR_SHADER_PALETTE` requires a `ShaderMaterial`; `StandardMaterial` will not work with this mode [S1].
*   Alpha thresholding uses $255$ as the opaque boundary; values below this route to `transparent_material` [S1].
*   Precision loss may occur when converting 8-bit or 16-bit packed values to 8-bit color channels due to integer division [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
from dataclasses import dataclass
from typing import List, Tuple, Any

@dataclass
class Color:
    r: float
    g: float
    b: float
    a: float

@dataclass
class Mesh:
    vertices: List[Tuple[float, float, float]]
    indices: List[int]
    colors: List[Color]
    materials: List[Any]

COLOR_RAW = 0
COLOR_MESHER_PALETTE = 1
COLOR_SHADER_PALETTE = 2

def generate_mesh_from_image(image: List[List[int]], voxel_size: float, color_mode: int, greedy_meshing_enabled: bool, palette: List[Color], opaque_material: Any, transparent_material: Any) -> Mesh:
    vertices: List[Tuple[float, float, float]] = []
    indices: List[int] = []
    colors: List[Color] = []
    materials: List[Any] = []

    for y in range(len(image)):
        for x in range(len(image[y])):
            raw_value = image[y][x]
            final_color = decode_color(raw_value, color_mode, palette)
            material = opaque_material if final_color.a >= 255 else transparent_material

            cube_verts, cube_idxs, cube_cols = generate_cube_geometry((x, y, 0), final_color, voxel_size)
            offset = len(vertices)
            vertices.extend(cube_verts)
            indices.extend([i + offset for i in cube_idxs])
            colors.extend(cube_cols)
            materials.append(material)

    if greedy_meshing_enabled:
        # Greedy face merging algorithm details are not provided in the sources.
        pass

    return Mesh(vertices, indices, colors, materials)

def decode_color(raw_value: int, color_mode: int, palette: List[Color]) -> Color:
    if color_mode == COLOR_RAW:
        if raw_value.bit_length() <= 8:
            r = ((raw_value >> 6) & 0x3) * 255 / 3
            g = ((raw_value >> 4) & 0x3) * 255 / 3
            b = ((raw_value >> 2) & 0x3) * 255 / 3
            a = (raw_value & 0x3) * 255 / 3
            return Color(r, g, b, a)
        elif raw_value.bit_length() <= 16:
            r = ((raw_value >> 12) & 0xF) * 17
            g = ((raw_value >> 8) & 0xF) * 17
            b = ((raw_value >> 4) & 0xF) * 17
            a = (raw_value & 0xF) * 17
            return Color(r, g, b, a)
        else:
            r = (raw_value >> 24) & 0xFF
            g = (raw_value >> 16) & 0xFF
            b = (raw_value >> 8) & 0xFF
            a = raw_value & 0xFF
            return Color(r, g, b, a)
    elif color_mode == COLOR_MESHER_PALETTE:
        return palette[raw_value]
    elif color_mode == COLOR_SHADER_PALETTE:
        r = raw_value / 255.0
        a = palette[raw_value].a
        return Color(r, 0.0, 0.0, a)
    return Color(0.0, 0.0, 0.0, 0.0)

def generate_cube_geometry(position: Tuple[float, float, float], color: Color, size: float) -> Tuple[List, List, List]:
    x, y, z = position
    s = size / 2.0
    verts = [
        (x-s, y-s, z-s), (x+s, y-s, z-s), (x+s, y+s, z-s), (x-s, y+s, z-s),
        (x-s, y-s, z+s), (x+s, y-s, z+s), (x+s, y+s, z+s), (x-s, y+s, z+s)
    ]
    idxs = [
        0,1,2, 0,2,3, 4,6,5, 4,7,6, 0,4,5, 0,5,1,
        2,6,7, 2,7,3, 1,5,7, 1,7,3, 0,3,7, 0,7,4
    ]
    cols = [color] * 36
    return verts, idxs, cols
```

## Subtopics

### [Voxel Meshing via Column Flushing](21370-voxel-meshing-via-column-flushing.md)
A GPU-accelerated method that sweeps along one axis to merge contiguous filled voxels into quads. Choose this when vertex/index count reduction is critical and custom shaders are acceptable. It avoids complex neighbor lookups by using column flushing.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Not given in the sources.
*   **Strengths:** Simple integration with standard vertex color rendering; supports multiple color encoding formats (8, 16, 32-bit); optional greedy meshing for optimization [S1].
*   **Limitations:** `COLOR_SHADER_PALETTE` requires custom shaders; `StandardMaterial` is incompatible with `COLOR_SHADER_PALETTE` [S1].
*   **When to use:** Not given in the sources.
*   **When not to use:** Not given in the sources.

## Background
VoxelMesherCubes is part of the Voxel Tools suite, a set of tools for voxel-based game development and rendering [S1]. It inherits from `VoxelMesher` and provides a straightforward way to convert voxel color data into 3D meshes [S1].

## Sources
[S1] VoxelMesherCubes, https://voxel-tools.readthedocs.io/en/latest/api/VoxelMesherCubes/, fetched 2026-10-27
