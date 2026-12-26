# Terrain light sampling from air voxels

Also called: SG-F7-05, Terrain shows the light around it

## Overview
This method ensures that terrain mesh vertices and faces sample light data from the air voxel adjacent to the surface they face, rather than from the solid block interior or the sky directly, ensuring surfaces display the lighting of the space they bound [S1, unofficial]. It differs from trilinear sampling by using endpoint sampling; since every vertex on a 0/1 density boundary lies on an edge with exactly one air sample, it requires only one lookup per vertex with no blending rules [S1, unofficial]. It builds on [Blocky meshing](31-blocky-meshing.md) by providing the correct lighting data for the geometry it produces [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A voxel grid with density values (0 for air, 1 for solid) and light data (block light RGB, sky exposure), using a padded range of `-1..=16` for both density and light access [S1, unofficial].
*   **Output:** A mesh where each vertex carries a block light RGB value (`[u8; 3]`) and a sky exposure boolean (`bool`) corresponding to the air voxel in front of the surface at that vertex [S1, unofficial].

**Data Structures:**
*   `light_at`: A function closure with signature `Fn([usize; 3]) -> ([u8; 3], bool)` that maps a voxel coordinate to block light RGB and sky exposure [S1, unofficial].
*   `light_storage::reading_chunk_offsets`: A rule set defining which chunks read a specific border voxel, used to determine re-meshing targets when light changes [S1, unofficial].

**Steps:**
1.  **Construct Light Accessor:** Create the `light_at` closure [S1, unofficial]. For hybrid meshing, this closure accesses `grid.block_light_rgb_at` and `grid.sky_exposed_at` using the padded range `-1..=16` [S1, unofficial].
2.  **Sample Light for Smooth Terrain (Marching Cubes/Hybrid):** During mesh generation, identify vertices lying on an edge between a solid sample (density 1) and an air sample (density 0) [S1, unofficial]. For each such vertex, retrieve the light data from the air sample's position using `light_at` [S1, unofficial]. The vertex takes the light of the air sample of its edge [S1, unofficial].
3.  **Sample Light for Blocky Terrain:** For each face, determine the voxel position defined by the face's position plus its normal vector (the voxel in front of the face) [S1, unofficial]. Retrieve the light data from this position using `light_at` [S1, unofficial]. The face takes the light of that front voxel [S1, unofficial].
4.  **Handle Border Re-meshing:** When a light value is written to a voxel in a chunk's outer layer, identify all chunks that read from that voxel using `light_storage::reading_chunk_offsets` [S1, unofficial]. Mark the chunk across the face for re-meshing (for blocky) [S1, unofficial]. Mark chunks below on every low axis, including diagonals (for smooth, which reads one voxel past each positive face) for re-meshing [S1, unofficial]. This ensures that a light change re-meshes every chunk whose surfaces read the changed voxels [S1, unofficial].

**Formulas:**
*   Blocky face sample coordinate: $\mathbf{p}_{\text{sample}} = \mathbf{p}_{\text{face}} + \mathbf{n}_{\text{face}}$ [S1, unofficial].
*   Light lookup: $(\mathbf{c}, \mathbf{s}) = \text{light\_at}(\mathbf{p}_{\text{sample}})$, where $\mathbf{c} \in [0, 255]^3$ is block light RGB and $\mathbf{s} \in \{\text{true, false}\}$ is sky exposure [S1, unofficial].

**Parameters:**
*   `light_at`: Function closure `Fn([usize; 3]) -> ([u8; 3], bool)` [S1, unofficial].
*   Grid padding range: `-1..=16` [S1, unofficial].
*   Coarse LOD threshold: 64+ blocks away, where light is kept constant [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Smooth ground meeting a blocky block:** The blocky block counts as air in the smooth density field [S1, unofficial]. Consequently, the smooth vertex at the foot of a building reads the block's own (dark) light, resulting in contact darkening [S1, unofficial]. This is left as is, with proper contact shading potentially handled by a separate method [SG-F7-06] [S1, unofficial].
*   **Chunk arrival:** Chunks entering the grid do not dirty their neighbors for sky changes because arrival callers already re-mesh the arrived chunks and their face neighbors [S1, unofficial]. However, streamed-in chunks' low-side diagonal neighbors are not re-meshed for sky on arrival [S1, unofficial].
*   **Border re-meshing precision:** A light change does not re-mesh all six neighbors, only those that actually read the changed voxel, ensuring precision [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
from typing import Callable, List, Tuple

def sample_terrain_light(
    primitives: List[Tuple[str, Tuple[int, int, int], Tuple[int, int, int]]],
    light_at: Callable[[Tuple[int, int, int]], Tuple[List[int], bool]]
) -> List[Tuple[str, Tuple[int, int, int], List[int], bool]]:
    """
    Assigns light data to mesh primitives based on the air voxel they face.
    primitives: list of ('vertex', position, air_position) or ('face', position, normal).
    light_at: closure mapping voxel coordinate to (block_light_rgb, sky_exposed).
    """
    lit_primitives = []
    for prim_type, pos, ref in primitives:
        if prim_type == "vertex":
            sample_pos = ref
        else:
            sample_pos = tuple(p + n for p, n in zip(pos, ref))
        rgb, sky = light_at(sample_pos)
        lit_primitives.append((prim_type, pos, rgb, sky))
    return lit_primitives
```

## Operating characteristics
*   **Time Complexity:** Not given in the sources. Each vertex requires one light lookup [S1, unofficial]. Re-meshing is localized to affected chunks based on light propagation boundaries [S1, unofficial].
*   **Memory Complexity:** Not given in the sources. Light data is stored per vertex [S1, unofficial].
*   **Strengths:** Ensures surfaces show the lighting of the space they bound [S1, unofficial]. Simple endpoint sampling avoids blending artifacts [S1, unofficial]. Precise re-meshing minimizes unnecessary work [S1, unofficial].
*   **Limitations:** Contact darkening at smooth/blocky interfaces [S1, unofficial]. Incomplete re-meshing for diagonal neighbors on chunk arrival for sky changes [S1, unofficial]. Coarse LOD and cut cap keep constant light [S1, unofficial].
*   **When to use:** When accurate per-vertex lighting based on adjacent air voxels is required for terrain meshes [S1, unofficial].
*   **When not to use:** Not given in the sources [S1, unofficial].

## Background
This method was implemented in the `flagstone_voxel` project, specifically in `mesh/marching_cubes.rs`, `mesh/hybrid.rs`, `mesh/blocky.rs`, `light_propagation.rs`, and `light_system.rs` [S1, unofficial]. It addresses the issue where smooth terrain was drawn fully sky-lit with no block light, and blocky faces read the light inside their own opaque block, which is always 0 [S1, unofficial]. The feature was closed as completed in issue #537 on Oct 22, 2026 [S1, unofficial]. It is related to [SG-F7-03] Digging and building relight the world in game #473 for sky refresh logic [S1, unofficial].

## Sources
[S1] [SG-F7-05] Terrain shows the light around it, https://github.com/WrackedFella/moho/issues/490, fetched 2026-10-27 (unofficial)
