# Aperiodic Tiling with Edge Matching

Also called: Aperiodic mapping, Edge-matching triangular patterns

## Overview
A method to avoid repetition artifacts when mapping pre-shaded texcells onto terrain or volume surfaces by relying on aperiodic schemes and separate boundary conditions in each direction [S1]. It solves periodic tiling seams by arranging a set of edge-matching triangular tiles in a reference texture, ensuring that objects crossing tile boundaries are correctly replicated on "twin" edges [S1]. It differs from rotation-based methods by supporting pre-shaded textures where rotation is not feasible [S1].

## How it works
**Inputs:**
- Pre-shaded 2D or 3D pattern tiles (e.g., tree models, rock textures) [S1].
- Reference texture resolution $L \times L$ [S1].
- Number of tiles to use: 8 triangles (standard), 16 possible for higher variability [S1].

**Outputs:**
- A reference texture containing arranged tiles with coherent edge wrapping [S1].
- A mapping scheme that assigns tile indices to surface regions based on aperiodic coordinates [S1].

**Data Structures:**
- **Tile Set:** A collection of $N$ triangular tiles. In the standard implementation, $N=8$ [S1].
- **Reference Texture:** A square texture of resolution $L \times L$ containing the arranged tiles [S1].
- **Edge Types:** Each tile edge has a boundary condition type. There are 3 directions in triangular tiling [S1].

**Steps:**

1.  **Define Boundary Conditions:**
    Assume 2 different boundary conditions in each of the 3 directions of a triangular grid. This yields $2^3 = 8$ possible triplets of boundary conditions [S1]. Since triangles can point north or south, there are 16 possible triangle types [S1].

2.  **Select Tile Subset:**
    To save memory, select a subset of 8 triangles (4 pointing north, 4 pointing south) such that each of the 8 triplets is used exactly once [S1]. This subset preserves aperiodicity and avoids artifacts [S1]. If higher variability is needed, all 16 tiles can be used [S1].

3.  **Arrange Tiles in Reference Texture:**
    Place the 8 tiles in the reference texture such that edges with the same boundary condition are aligned. Each edge kind appears twice in the texture; these are called "twin edges" [S1]. The content on twin edges must be correlated but not identical, except for the exact axis samples [S1].

4.  **Shear and Wrap:**
    The natural wrapping of triangular tiles is slanted (e.g., bottom and top triangles share an edge diagonally) [S1]. To make this tractable for hardware textures which require square wrapping, shear the pattern to transform the slanted wrapping into a square wrapping tractable by standard texture units [S1].

5.  **Build Pattern Content (Object Placement):**
    -   **Constraint 1:** Objects crossing an edge axis must be replicated on the twin edge. The neighborhoods are correlated, but only the content sampled exactly on the axis is identical [S1].
    -   **Constraint 2:** Objects must never cross two edges (e.g., at corners) to avoid correlating them and replicating them on half the cells [S1].
    -   **Placement Strategy:**
        1.  Place trees (or objects) that cross boundaries first. These must be replicated on the twin edges [S1].
        2.  Start by placing one tree close to a corner (but not crossing two edges) to avoid vicinity bias [S1].
        3.  Freely place other trees, constrained only by not crossing the triangle tile boundary [S1]. Automatic placement is not implemented in the source; unbiased Poisson-disk distributions can be used instead [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def build_aperiodic_reference_texture(num_tiles=8, texture_size=1024):
    """
    Builds a reference texture with edge-matching triangular tiles.
    """
    # Step 1 & 2: Define boundary conditions and select tile subset
    # 3 directions, 2 conditions each -> 8 triplets
    # 16 possible triangles (North/South for each triplet)
    # Select 8 tiles: 4 North, 4 South, one for each triplet
    tiles = []
    for triplet_idx in range(8):
        orientation = 'north' if triplet_idx < 4 else 'south'
        tile = {'triplet': triplet_idx, 'orientation': orientation, 'edges': [], 'objects': []}
        # Define 3 edge types for triangular tiling
        for d in range(3):
            tile['edges'].append({'direction': d, 'condition': (triplet_idx >> d) & 1, 'is_boundary': True})
        tiles.append(tile)

    # Step 3: Arrange tiles in reference texture
    # Each edge kind appears twice (twin edges)
    reference_texture = [[None for _ in range(texture_size)] for _ in range(texture_size)]

    # Map tiles to positions in the square texture
    # Actual placement follows edge constraints; not specified in sources [G]
    for i, tile in enumerate(tiles):
        pos = (i % texture_size, i // texture_size)
        # Sources do not specify exact object placement logic [G]
        pass

    # Step 4: Shear and wrap
    # Apply shear transformation to handle slanted boundaries
    # Sources do not specify the exact shear matrix [G]
    return reference_texture
```

**Parameters:**
- **Number of tiles:** 8 (standard), 16 (for higher variability) [S1].
- **Texture Resolution:** $L \times L$ [S1].
- **Boundary Conditions:** 2 per direction [S1].

**Edge Cases and Pitfalls:**
- **Hardware Linear Interpolation:** At tile borders, hardware linear interpolation blends outside color with inside color [S1]. If the outside color is not coherent with the inside color, artifacts appear [S1]. This is solved by ensuring twin edges have coherent content [S1].
- **Corner Crossing:** Objects crossing two edges (corners) cause correlation issues and replication on half the cells [S1]. Avoid this by ensuring no object crosses two edges [S1].
- **Slanted Wrapping:** Hardware textures require square wrapping [S1]. Slanted wrapping must be converted via shearing [S1].

## Operating characteristics
- **Memory:** Uses 8 tiles (or 16) instead of 1, so memory usage is proportional to the number of tiles and texture resolution [S1].
- **Performance:** Pre-shaded textures allow for fast rendering as lighting is baked, eliminating runtime lighting calculations for the patterns [S1].
- **Scalability:** Works well for large terrains or volumes because it avoids repetition artifacts without increasing geometric complexity [S1].
- **Strengths:** Eliminates visible repetition, supports pre-shaded textures, and requires simple implementation [S1].
- **Limitations:** Requires careful manual placement of objects to respect edge constraints, and is not suitable for dynamic lighting changes on the patterns [S1].

## Background
Originated in the context of rendering forest scenes in real-time, specifically to avoid repetitivity when mapping texcells onto terrain [S1]. The method relies on aperiodic schemes and separate boundary conditions in each direction [S1]. It is described in the paper "Rendering Forest Scenes in Real-Time" [S1]. The approach is similar to that in [CSHD03] but adapted for pre-shaded textures [S1].

## Sources
[S1] Rendering Forest Scenes in Real-Time, https://doi.org/10.2312/egwr/egsr04/093-102, fetched 2026-10-26
