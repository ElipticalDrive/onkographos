# Analytic Heightfield Clipmap Rendering
Also called: Far terrain clipmap
## Overview
Renders distant terrain using nested clipmap rings derived from an analytic heightfield, extending beyond the meshed voxel range [S1, unofficial]. It projects the analytic heightmap onto geometry clipmap rings and masks them where voxel chunks are actively meshed, allowing distant mountain ranges to remain visible [S1, unofficial].
## How it works
**Inputs and Outputs:**
- Input: Analytic heightfield function $H(x, z)$, viewer position, voxel chunk mesh state, block size.
- Output: A set of rendered clipmap rings for the far view.

**Data Structures:**
- Clipmap Ring: A toroidal mesh segment. Vertices use compact formats: `u8` positions, `i8` normals, `u16` colours, and `u8` flags, totaling approximately 15 bytes per vertex [S1, unofficial]. The exact bit-packing scheme is not specified in the sources [G].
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
- Masking Accuracy: The per-column mask must accurately reflect the voxel chunk boundaries to avoid gaps or overlaps between the voxel mesh and the clipmap rings [G].
- Heightfield Continuity: Discontinuities or non-differentiable regions in the analytic heightfield function can cause visible seams or incorrect normals between clipmap rings [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def render_far_terrain(viewer_pos, voxel_chunks, heightfield_func, block_size=1.0, num_rings=4, min_blocks=4, max_blocks=32, segments=64):
    rings = []
    for i in range(num_rings):
        inner_r = min_blocks * (2 ** i) * block_size
        outer_r = max_blocks * (2 ** i) * block_size
        ring_verts = []
        for j in range(segments):
            angle = 2 * math.pi * j / segments
            for r in (inner_r, outer_r):
                x = viewer_pos.x + r * math.cos(angle)
                z = viewer_pos.z + r * math.sin(angle)
                y = heightfield_func(x, z)
                dx = (heightfield_func(x + 1e-3, z) - heightfield_func(x - 1e-3, z)) / 2e-3
                dz = (heightfield_func(x, z + 1e-3) - heightfield_func(x, z - 1e-3)) / 2e-3
                nx, ny, nz = -dx, 1.0, -dz
                length = math.sqrt(nx*nx + ny*ny + nz*nz)
                nx, ny, nz = nx/length, ny/length, nz/length
                ring_verts.append({'x': x, 'y': y, 'z': z, 'nx': nx, 'ny': ny, 'nz': nz, 'masked': False})
        rings.append(ring_verts)

    for ring in rings:
        for v in ring:
            v['colour'] = (128, 128, 128)  # Match voxel surface colour [G]
            v['shading'] = 'FLAT'

    for ring in rings:
        for v in ring:
            col_x = int((v['x'] - viewer_pos.x) // block_size)
            col_z = int((v['z'] - viewer_pos.z) // block_size)
            # Chunk lookup implementation depends on the voxel engine's data structure [G]
            if voxel_chunks.has_chunk_at(col_x, col_z):
                v['masked'] = True
    return rings
```
## Subtopics

### Extended Geometry Clipmaps (Finite Width Strips)
Inserts strips of finite width between blocks of differing resolutions to avoid lighting and shading artifacts that occur when zero-area triangles are used [S2, unofficial]. This variant replaces the zero-area triangle stitching method with wider transition strips [S2, unofficial].

## Operating characteristics
- **Time Complexity:** Construction of rings is performed in worker threads, allowing parallelization [S1, unofficial].
- **Memory Complexity:** Compact vertex format (~15 bytes/vertex) reduces memory usage [S1, unofficial].
- **Performance:** Enables rendering of distant terrain beyond the voxel mesh range, improving visual completeness [S1, unofficial].
- **Strengths:** Extends view range, reduces vertex count for distant geometry, parallelizable construction [S1, unofficial].
- **Limitations:** Requires an analytic heightfield function [S1, unofficial].
## Background
This method is used in a browser-based voxel engine implemented in Rust WASM, where it supports rendering distant terrain beyond the active voxel chunks [S1, unofficial]. It builds on the geometry clipmap concept [9126-geometry-clipmap-for-lod-rendering.md] and addresses the need for far-view terrain rendering in destructible voxel environments [S1, unofficial].
## Sources
[S1] 12.8B destructible voxels rendered in the browser with Rust WASM custom engine, https://github.com/cktang88/2.5d-experiment, fetched 2026-10-26 (unofficial)
[S2] PDF Voxel-Based Terrain for Real-Time Virtual Simulations, https://www.transvoxel.org/Lengyel-VoxelTerrain.pdf, fetched 2026-10-29 (unofficial)
