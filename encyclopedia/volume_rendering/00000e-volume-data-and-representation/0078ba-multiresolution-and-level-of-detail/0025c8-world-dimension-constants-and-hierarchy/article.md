# World Dimension Constants and Hierarchy
## Overview
World Dimension Constants and Hierarchy defines the fixed spatial partitioning parameters for a voxel-based volume rendering system, establishing the mapping between world coordinates, storage chunks, tiles, bricks, and probe grids [S1, unofficial]. It serves as the structural foundation for memory management and data access, ensuring that spatial queries resolve to the correct data blocks [S1, unofficial]. It differs from [Multiresolution and level of detail](7-multiresolution-and-level-of-detail.md) by defining the static global coordinate system and storage layout rather than dynamic resolution selection or compression algorithms [G].

## How it works
**Inputs and Outputs:**
* Input: None; the method consists of compile-time or initialization constants.
* Output: Derived spatial indices and world positions used for data access and probe updates [S1, unofficial].

**Data Structures and Layout:**
The hierarchy is defined by fixed integer constants [S1, unofficial]:
1. **World Voxel Dimensions:** $W_{voxel\_x} = 512$, $W_{voxel\_y} = 256$, $W_{voxel\_z} = 512$ [S1, unofficial]. Total voxels: $67,108,864$ [S1, unofficial].
2. **Brick Hierarchy:** $BRICK\_DIM = 4$ voxels per side [S1, unofficial]. $BRICK\_VOXELS = 64$ ($4^3$) [S1, unofficial]. World brick dimensions: $W_{brick\_x} = 128$, $W_{brick\_y} = 64$, $W_{brick\_z} = 128$ [S1, unofficial]. Total bricks: $1,048,576$ [S1, unofficial].
3. **Tile Hierarchy:** World tile dimensions: $W_{tile\_x} = 32$, $W_{tile\_y} = 16$, $W_{tile\_z} = 32$ [S1, unofficial]. Total tiles: $16,384$ [S1, unofficial]. Bricks per tile: $4 \times 4 \times 4 = 64$ [G].
4. **Chunk Hierarchy:** World chunk dimensions: $W_{chunk\_x} = 8$, $W_{chunk\_y} = 4$, $W_{chunk\_z} = 8$ [S1, unofficial]. Total chunks: $256$ [S1, unofficial]. Bricks per chunk: $16 \times 16 \times 16 = 4,096$ [G].
5. **L4 Nodes:** Dimensions: $W_{L4\_x} = 2$, $W_{L4\_y} = 1$, $W_{L4\_z} = 2$ [S1, unofficial]. Total L4 nodes: $4$ [S1, unofficial]. Each covers a $256^3$ voxel region [S1, unofficial].
6. **Probe Grid:** $PROBE\_SPACING = 8$ voxels [S1, unofficial]. Grid dimensions: $P_{dim\_x} = 64$, $P_{dim\_y} = 32$, $P_{dim\_z} = 64$ [S1, unofficial]. Total probes: $131,072$ [S1, unofficial].
7. **Storage Chunks:** $STORAGE\_CHUNK\_BRICKS = 8$ [S1, unofficial]. $STORAGE\_CHUNK\_VOXELS = 32$ [S1, unofficial]. World storage chunk dimensions: $W_{store\_cx} = 16$, $W_{store\_cy} = 8$, $W_{store\_cz} = 16$ [S1, unofficial]. Total storage chunks: $2,048$ [S1, unofficial].

**Numbered Steps and Formulas:**
To map a world voxel coordinate $(x, y, z)$ to a brick index:
1. $b_x = \lfloor x / BRICK\_DIM \rfloor$ [S1, unofficial]
2. $b_y = \lfloor y / BRICK\_DIM \rfloor$ [S1, unofficial]
3. $b_z = \lfloor z / BRICK\_DIM \rfloor$ [S1, unofficial]
4. Brick Index $I = b_x + b_y \times W_{brick\_x} + b_z \times W_{brick\_x} \times W_{brick\_y}$ [S1, unofficial]

To map a linear probe index $idx$ to world grid coordinates $(g_x, g_y, g_z)$:
1. $sx = idx \pmod{P_{dim\_x}}$ [S1, unofficial]
2. $sy = \lfloor idx / P_{dim\_x} \rfloor \pmod{P_{dim\_y}}$ [S1, unofficial]
3. $sz = \lfloor idx / (P_{dim\_x} \times P_{dim\_y}) \rfloor$ [S1, unofficial]
4. $g_x = origin\_g_x + pos\_mod(sx - origin\_g_x, P_{dim\_x})$ [S1, unofficial]
5. $g_z = origin\_g_z + pos\_mod(sz - origin\_g_z, P_{dim\_z})$ [S1, unofficial]
6. $g_y = sy$ [S1, unofficial]
7. World Position $wpos = (g_x, g_y, g_z) \times PROBE\_SPACING$ [S1, unofficial]

Where $origin\_g$ is the camera's world origin divided by $PROBE\_SPACING$, and $pos\_mod(a, n)$ computes $(a \pmod n + n) \pmod n$ to handle negative offsets correctly [G].

**Parameters:**
* $BRICK\_DIM = 4$ [S1, unofficial]
* $PROBE\_SPACING = 8$ [S1, unofficial]
* $GI\_UPDATE\_DIV = 8.0$ [S1, unofficial]

**Edge Cases and Pitfalls:**
* **Boundary Wrapping:** Probe coordinates in X and Z are wrapped modulo the probe grid dimensions to handle camera movement relative to the world origin; Y is not wrapped [S1, unofficial].
* **New Probe Detection:** A probe is considered new if its weight $w < 0.5$ or its stored world position does not match the current calculated grid position [S1, unofficial].
* **Precision:** Integer division and modulo operations are used for indexing to avoid floating-point inaccuracies during spatial queries [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def pos_mod(a: int, n: int) -> int:
    return (a % n + n) % n

def map_probe_to_world(idx: int, origin_g: tuple, PROBE_DIM_X: int, PROBE_DIM_Y: int, PROBE_DIM_Z: int, PROBE_SPACING: int) -> tuple:
    sx = idx % PROBE_DIM_X
    sy = (idx // PROBE_DIM_X) % PROBE_DIM_Y
    sz = idx // (PROBE_DIM_X * PROBE_DIM_Y)
    
    g_x = origin_g[0] + pos_mod(sx - origin_g[0], PROBE_DIM_X)
    g_z = origin_g[2] + pos_mod(sz - origin_g[2], PROBE_DIM_Z)
    g_y = sy
    
    return (g_x * PROBE_SPACING, g_y * PROBE_SPACING, g_z * PROBE_SPACING)
```

## Subtopics

### [Supercube-based Partial DMV](18962-supercube-based-partial-dmv.md)
Supercube-based partial DMV is a multiresolution volume data representation that encodes nested tetrahedral meshes using supercubes as high-level primitives, exploiting spatial and hierarchical coherence to create sparse partial DMVs for isosurface extraction. It differs from full DMV ($\Delta_f$) and diamond-based DMV ($\Delta_d$) by clustering diamonds into supercubes, which reduces storage overhead for sparse isosurfaces while maintaining performance comparable to diamond-based indexing.

## Operating characteristics
* **Memory:** The total voxel count is fixed at 67 million; the storage hierarchy uses 2,048 chunks [S1, unofficial].
* **Access:** Brick indexing is $O(1)$ using integer division and multiplication [G]. Probe coordinate mapping is $O(1)$ with modulo arithmetic [G].
* **Performance:** The probe update system updates $1/8$ of the probes per frame, reducing per-frame cost by 8x [S1, unofficial].
* **Strengths and Limitations:** Static layout simplifies memory management and guarantees deterministic spatial queries, but lacks dynamic LOD culling or compression [G].
* **When to use:** Suitable for real-time ray-traced renderers requiring deterministic GI probe placement and fixed-world voxel access [S1, unofficial].

## Background
The hierarchy originates from the source code repository [S1, unofficial]. It is used for managing global illumination probes and voxel data access in a real-time ray-traced renderer [S1, unofficial].

## Sources
[S1] mstampfli/voxelG, https://github.com/mstampfli/voxelG, fetched 2026-10-24 (unofficial)
