# Analytic Heightfield Clipmap Rendering
Also called: Far terrain clipmap
## Overview
Renders distant terrain using nested clipmap rings derived from an analytic heightfield, extending beyond the meshed voxel range [S1, unofficial]. It projects the analytic heightmap onto geometry clipmap rings and masks them where voxel chunks are actively meshed, allowing distant mountain ranges to remain visible [S1, unofficial].
## How it works
**Inputs and Outputs:**
- Input: Analytic heightfield function $H(x, z)$, viewer position, voxel chunk mesh state, block size.
- Output: A set of rendered clipmap rings for the far view.

**Data Structures:**
- Clipmap Ring: A toroidal mesh segment. Vertices use compact formats: `u8` positions, `i8` normals, `u16` colours, and `u8` flags, totaling approximately 15 bytes per vertex [S1, unofficial].
- Per-column Mask: A boolean or bitmask array indicating which columns are covered by active voxel chunks.

**Steps:**
1. **Construct Rings:** Build four nested clipmap rings from the analytic heightfield. The rings extend from 4 to 32 blocks per vertex, reaching out to approximately 2 km [S1, unofficial]. This construction is performed in worker threads to avoid blocking the main thread [S1, unofficial].
2. **Shade and Colour:** Flat-shade and colour the rings to match the voxel surface appearance [S1, unofficial].
3. **Masking:** Apply a per-column mask to hide clipmap rings in columns where voxel chunks are actively meshed, preventing visual overlap and artifacts [S1, unofficial].

**Parameters:**
- Number of rings: 4 [S1, unofficial].
- Ring extent: 4 to 32 blocks per vertex [S1, unofficial].
- Maximum distance: ~2 km [S1, unofficial].

**Edge Cases and Pitfalls:**
- Precision: The compact vertex format (`u8` positions) limits positional precision for very large coordinates, though the clipmap structure mitigates this by keeping local coordinates small [S1, unofficial][G].
- Masking Accuracy: The per-column mask must accurately reflect the voxel chunk boundaries to avoid gaps or overlaps between the voxel mesh and the clipmap rings [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def render_far_terrain(viewer_pos, voxel_chunks, heightfield_func, block_size=1.0, num_rings=4, min_blocks=4, max_blocks=32, segments=64):
    EPS = 1e-3
    MASKED_FLAG = 0x01

    def normalize(v):
        l = math.sqrt(sum(x*x for x in v))
        return tuple(x/l for x in v)

    def compute_normal(x, z):
        dx = (heightfield_func(x + EPS, z) - heightfield_func(x - EPS, z)) / (2 * EPS)
        dz = (heightfield_func(x, z + EPS) - heightfield_func(x, z - EPS)) / (2 * EPS)
        return normalize((-dx, 1.0, -dz))

    def pack_vertex(x, y, z, n):
        # Compact format: u8 positions, i8 normals, u16 colours, u8 flags (~15 bytes) [S1, unofficial]
        pos = bytes([int(((v + 128.0) / 256.0) * 255) & 0xFF for v in (x, y, z)])
        norm = bytes([int(n[i] * 127) & 0xFF for i in range(3)])
        color = bytes([128, 128, 128])  # Uniform colour matching voxel surface [G]
        return pos + norm + color + bytes([0])

    def build_ring(inner_r, outer_r):
        verts = []
        for j in range(segments):
            angle = 2 * math.pi * j / segments
            for r in (inner_r, outer_r):
                x = viewer_pos.x + r * math.cos(angle)
                z = viewer_pos.z + r * math.sin(angle)
                y = heightfield_func(x, z)
                verts.append((x, y, z, compute_normal(x, z)))
        return verts

    rings = []
    for i in range(num_rings):
        inner_r = min_blocks * (2 ** i) * block_size
        outer_r = max_blocks * (2 ** i) * block_size
        rings.append(build_ring(inner_r, outer_r))

    for ring in rings:
        for v in ring:
            v.packed = pack_vertex(*v)
            v.shading = "FLAT"

    for ring in rings:
        for v in ring:
            col_x = int((v[0] - viewer_pos.x) // block_size)
            col_z = int((v[2] - viewer_pos.z) // block_size)
            if voxel_chunks.has_chunk_at(col_x, col_z):
                v.packed = v.packed[:14] + bytes([v.packed[14] | MASKED_FLAG])
    return rings
```
## Subtopics

### Extended Geometry Clipmaps (Finite Width Strips)
Inserts strips of finite width between blocks of differing resolutions to avoid lighting and shading artifacts that occur when zero-area triangles are used [S2, unofficial]. This variant replaces the zero-area triangle stitching method with wider transition strips [S2, unofficial].

## Operating characteristics
- **Time Complexity:** Construction of rings is performed in worker threads, allowing parallelization [S1, unofficial].
- **Memory Complexity:** Compact vertex format (15 bytes/vertex) reduces memory usage [S1, unofficial].
- **Performance:** Enables rendering of distant terrain beyond the voxel mesh range, improving visual completeness [S1, unofficial].
- **Strengths:** Extends view range, reduces vertex count for distant geometry, parallelizable construction [S1, unofficial].
- **Limitations:** Requires analytic heightfield function, potential precision issues with compact formats [S1, unofficial].
## Background
This method is used in a browser-based voxel engine implemented in Rust WASM, where it supports rendering distant terrain beyond the active voxel chunks [S1, unofficial]. It builds on the geometry clipmap concept [9126-geometry-clipmap-for-lod-rendering.md] and addresses the need for far-view terrain rendering in destructible voxel environments [S1, unofficial].
## Sources
[S1] 12.8B destructible voxels rendered in the browser with Rust WASM custom engine, https://github.com/cktang88/2.5d-experiment, fetched 2026-10-26 (unofficial)
[S2] PDF Voxel-Based Terrain for Real-Time Virtual Simulations, https://www.transvoxel.org/Lengyel-VoxelTerrain.pdf, fetched 2026-10-29 (unofficial)
