# Voxel Material Palette Generation

Also called: Smooth Material Transitions, Voxel Material Blending

## Overview
Voxel Material Palette Generation maps voxel occupancy values to physically based rendering (PBR) materials by packing material layer indices and flags into a compact lookup palette and a set of texture atlases [S1, unofficial]. It solves the problem of efficiently assigning distinct PBR properties to the six faces of each voxel without the memory overhead of per-voxel material instances or the limitations of fixed-size splat maps [S1, S2, unofficial]. Unlike splat maps which are limited to a small number of textures (e.g., 5) and require complex chunk management, this method supports an unlimited number of materials per chunk by using a custom vertex attribute (material index) to query a global atlas [S2, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
- `materials`: A dictionary mapping voxel values (strings "1" to "255") to a list of material names for each of the 6 faces [S1, unofficial].
- `material_configs`: A collection of material definitions containing texture paths and boolean flags (`is_opaque`, `has_color`, `has_emission`, `has_normal`, `has_rsma`) [S1, S2, unofficial].
- `atlas_width`, `atlas_height`: Dimensions of the output texture atlases [S1, unofficial].
- `res`: Resolution of each material tile within the atlas [S1, unofficial].

**Outputs:**
- `palette`: A 3D texture/array of shape `(256, 6, 3)` with type `np.uint8` [S1, unofficial].
- `color_atlas`, `emission_atlas`, `normal_atlas`, `rsma_atlas`: 2D texture atlases containing the PBR channels for all materials [S1, unofficial].

### Data Structures
**Palette Texture Layout**
The palette is indexed by `[voxel_value, face_index]` [S1, unofficial]. Each entry is a 3-byte vector:
1. `layer & 255`: The lower 8 bits of the material index in the atlas [S1, unofficial].
2. `layer >> 8`: The upper 8 bits of the material index [S1, unofficial].
3. `flag`: A bitmask describing the material properties [S1, unofficial].

**Material Flags Bitmask**
The flag byte is constructed from boolean properties of the material:
- Bit 0: `IS_OPAQUE`
- Bit 1: `HAS_COLOR`
- Bit 2: `HAS_EMISSION`
- Bit 3: `HAS_NORMAL`
- Bit 4: `HAS_RSMA` [S1, unofficial].

**Material Channels**
- `color`: RGBA texture [S1, unofficial].
- `emission`: RGB texture [S1, unofficial].
- `normal`: RGB texture (derived from RG texture in some implementations) [S1, unofficial].
- `rsma`: RGBA texture (R=roughness, G=specular, B=metallic, A=ambient occlusion) [S1, unofficial].

### Parameters
- `res`: Resolution of each material texture tile in the atlas. Typical value: 512 [S1, unofficial].
- `MaterialIndex`: An unsigned integer encoding the material of a voxel, used as a custom vertex attribute [S2, unofficial].

### Formulas
- Atlas grid dimensions: $cols = \lfloor atlas\_width / res \rfloor$, $rows = \lfloor atlas\_height / res \rfloor$ [S1, unofficial].
- Material tile position in atlas: $x = (i \pmod{cols}) \times res$, $y = \lfloor i / cols \rfloor \times res$ [S1, unofficial].
- Palette entry encoding: $palette[v, f] = [layer \ \& \ 255, layer \gg 8, flag]$ [S1, unofficial].
- Opaque face count per voxel: $opaque\_count_v = \sum_{f=0}^{5} (palette[v, f, 2] \ \& \ 1)$ [S1, unofficial].

### Algorithm Steps
1. **Load and Sort Materials**: Extract all unique material names from the `materials` dictionary [S1, unofficial]. Sort the unique names alphabetically to ensure deterministic ordering [S1, unofficial]. Let $N$ be the number of unique materials [S1, unofficial].
2. **Calculate Atlas Grid**: Determine the grid dimensions for the atlas based on `atlas_width`, `atlas_height`, and `res` [S1, unofficial]. $cols = \lfloor atlas\_width / res \rfloor$ [S1, unofficial]. $rows = \lfloor atlas\_height / res \rfloor$ [S1, unofficial].
3. **Initialize Atlases**: Create empty atlases for each channel: `color_atlas`, `emission_atlas`, `normal_atlas`, `rsma_atlas` [S1, unofficial]. Initialize the `palette` array of shape `(256, 6, 3)` with zeros [S1, unofficial].
4. **Populate Atlases and Layers**: For each unique material name $i$ (where $i$ ranges from $0$ to $N-1$): Calculate grid position: $col = i \pmod{cols}$, $row = \lfloor i / cols \rfloor$ [S1, unofficial]. Calculate pixel coordinates in the atlas: $x = col \times res$, $y = row \times res$ [S1, unofficial]. Extract the sub-region $[y:y+res, x:x+res]$ from each atlas [S1, unofficial]. Load the material's texture channels [S1, unofficial]. If a channel is missing, fill it with a default value (e.g., `self.red_x` for color, or zero for others) [S1, unofficial]. Store the material index $i$ in a lookup table `layers[name] = i` [S1, unofficial]. Compute the flag bitmask from the material's boolean properties and store in `flags[name]` [S1, unofficial].
5. **Fill Palette**: For each voxel value $v$ from 1 to 255: Retrieve the list of material names for the 6 faces [S1, unofficial]. **Edge Case**: If the list length is 1, replicate the single material name to all 6 faces [S1, unofficial]. **Pitfall**: If the list length is not 6, raise an error [S1, unofficial]. For each face $f$ (0 to 5): Get the material name $name$ for face $f$ [S1, unofficial]. Lookup the layer index: $layer = layers[name]$ [S1, unofficial]. Lookup the flag: $flag = flags[name]$ [S1, unofficial]. Set `palette[v, f] = [layer & 255, layer >> 8, flag]` [S1, unofficial].
6. **Verification**: Check for mixed opaque/transparent sides on a single voxel [S1, unofficial]. Count opaque flags (bit 0) for each voxel [S1, unofficial]. If a voxel has some opaque faces and some transparent faces, exit with an error [S1, unofficial].

### Edge Cases and Pitfalls
- **Mixed Opaque/Transparent Sides**: A single voxel cannot have both opaque and transparent faces. The system must verify this and exit with an error if found [S1, unofficial].
- **Missing Channels**: If a material lacks a specific channel (e.g., no normal map), it must be filled with a default value (e.g., `self.red_x` for color) to prevent undefined behavior [S1, unofficial].
- **Invalid Voxel Values**: Voxel values must be integers between 1 and 255. Values outside this range or non-numeric keys should raise an error [S1, unofficial].
- **Face Count**: Each voxel must have exactly 6 material names. If only 1 is provided, it is replicated to all 6 faces [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def generate_voxel_material_palette(materials: dict, material_configs: dict, atlas_width: int, atlas_height: int, res: int = 512):
    # 1. Load and Sort Materials
    all_names = set()
    for face_names in materials.values():
        all_names.update(face_names)
    names = sorted(list(all_names))
    N = len(names)

    # 2. Calculate Atlas Grid
    cols = atlas_width // res
    rows = atlas_height // res

    # 3. Initialize Atlases
    color_atlas = np.zeros((atlas_height, atlas_width, 4), dtype=np.uint8)
    emission_atlas = np.zeros((atlas_height, atlas_width, 3), dtype=np.uint8)
    normal_atlas = np.zeros((atlas_height, atlas_width, 3), dtype=np.uint8)
    rsma_atlas = np.zeros((atlas_height, atlas_width, 4), dtype=np.uint8)
    palette = np.zeros((256, 6, 3), dtype=np.uint8)

    layers = {}
    flags = {}

    # 4. Populate Atlases and Layers
    for i, name in enumerate(names):
        col = i % cols
        row = i // cols
        x = col * res
        y = row * res

        config = material_configs[name]

        # Load material channels; fill missing with defaults [G]
        color_tex = np.zeros((res, res, 4), dtype=np.uint8)
        if 'color_path' in config:
            # Load and resize texture from config['color_path'] to (res, res) [G]
            pass
        else:
            color_tex[:, :, 0] = 255  # Default self.red_x [S1, unofficial]

        emission_tex = np.zeros((res, res, 3), dtype=np.uint8)
        if 'emission_path' in config:
            # Load and resize texture from config['emission_path'] to (res, res) [G]
            pass

        normal_tex = np.zeros((res, res, 3), dtype=np.uint8)
        if 'normal_path' in config:
            # Load and resize texture from config['normal_path'] to (res, res) [G]
            pass

        rsma_tex = np.zeros((res, res, 4), dtype=np.uint8)
        if 'rsma_path' in config:
            # Load and resize texture from config['rsma_path'] to (res, res) [G]
            pass

        # Store in atlases
        color_atlas[y:y+res, x:x+res] = color_tex
        emission_atlas[y:y+res, x:x+res] = emission_tex
        normal_atlas[y:y+res, x:x+res] = normal_tex
        rsma_atlas[y:y+res, x:x+res] = rsma_tex

        layers[name] = i

        # Compute flags
        flag = 0
        if config.get('is_opaque', False):
            flag |= 1 << 0
        if config.get('has_color', False):
            flag |= 1 << 1
        if config.get('has_emission', False):
            flag |= 1 << 2
        if config.get('has_normal', False):
            flag |= 1 << 3
        if config.get('has_rsma', False):
            flag |= 1 << 4
        flags[name] = flag

    # 5. Fill Palette
    for voxel_str, face_names in materials.items():
        if not voxel_str.isdigit():
            raise ValueError(f"Invalid voxel value: {voxel_str}")
        voxel = int(voxel_str)
        if voxel < 1 or voxel > 255:
            raise ValueError(f"Invalid voxel value: {voxel}")

        if len(face_names) == 1:
            face_names = face_names * 6
        if len(face_names) != 6:
            raise ValueError(f"Invalid material names at voxel {voxel:03d}: {face_names}")

        for f, name in enumerate(face_names):
            layer = layers.get(name, 0)
            flag = flags.get(name, 0)
            palette[voxel, f] = [layer & 255, layer >> 8, flag]

    # 6. Verification
    opaque_counts = np.sum(palette[:, :, 2] & 1, axis=1, dtype=np.uint8)
    mixed_opaque_transparent = np.logical_and(opaque_counts > 0, opaque_counts < 6)
    if np.any(mixed_opaque_transparent):
        raise ValueError("ERROR: Palette contains voxels with mixed opaque/transparent sides.")

    return palette, color_atlas, emission_atlas, normal_atlas, rsma_atlas
```

## Operating characteristics
- **Time Complexity**: Linear with respect to the number of unique materials $N$ and the number of voxel types (255). Atlas population is $O(N \cdot res^2)$. Palette filling is $O(1)$ per voxel type [G].
- **Memory Complexity**: The palette is fixed at $256 \times 6 \times 3$ bytes [S1, unofficial]. Atlas memory scales with $N \cdot res^2 \cdot channels$ [S1, unofficial].
- **Performance**: Reduces memory overhead and draw calls by batching materials into atlases instead of using per-voxel material instances [S1, unofficial].
- **Strengths**: Supports an unlimited number of materials per chunk [S2, unofficial]. Avoids the complexity of splat maps and their 5-texture limit [S2, unofficial].
- **Limitations**: Requires pre-generation of atlases. Mixed opaque/transparent voxels are not supported [S1, unofficial].

## Background
This method originates from voxel rendering implementations in game engines, specifically addressing the limitations of traditional splat mapping for voxel terrain texturing [S2, unofficial]. It was developed to support smooth material transitions and unlimited material counts in procedurally generated voxel worlds [S2, unofficial]. The palette-based approach is used in projects like `viktor-ferenczi/godot-voxel` and `Tantenfisch/Voxels` to efficiently manage PBR materials for voxel meshes [S1, S2, unofficial].

## Sources
[S1] viktor-ferenczi/godot-voxel, https://github.com/viktor-ferenczi/godot-voxel, fetched 2026-10-24 (unofficial)
[S2] Tantenfisch/Voxels, https://github.com/Tantenfisch/Voxels, fetched 2026-10-26 (unofficial)
