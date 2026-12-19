# Aperiodic Tiling with Edge Matching

Also called: Aperiodic mapping, Edge-matching triangular patterns

## Overview
A method to map pre-shaded textures onto terrain or volume surfaces while avoiding visible repetitivity by using a set of edge-matching tiles with specific boundary conditions [S1]. It differs from simple periodic tiling by ensuring tile boundaries blend coherently under hardware filtering, and differs from rotation-based aperiodicity by keeping patterns fixed and using geometric edge constraints instead [S1].

## How it works
**Inputs:**
- A set of pre-shaded texture tiles (e.g., forest patches) [S1].
- A terrain or volume surface to map onto [S1].
- Texture resolution $L$ [S1].

**Outputs:**
- A reference texture containing the arranged tiles [S1].
- A mapping scheme that assigns tiles to surface regions to ensure aperiodicity and edge coherence [S1].

**Data Structures:**
- **Tile Set:** A collection of triangular tiles [S1]. The implementation uses a subset of 8 triangles (4 pointing north, 4 pointing south) out of 16 possible [S1].
- **Reference Texture:** A 2D image where tiles are arranged to satisfy edge constraints [S1]. The final texture uses square wrapping [S1].

**Steps:**
1.  **Define Boundary Conditions:** Assume 3 directions for triangular tiling [S1]. Assign 2 distinct boundary conditions per direction [S1]. This yields $2^3 = 8$ possible triplets [S1].
2.  **Select Tile Subset:** Each triplet corresponds to 2 triangles (one pointing north, one pointing south), totaling 16 possibilities [S1]. Select a subset of 8 triangles (4 north, 4 south) to save memory, ensuring each triplet is used exactly once [S1]. This subset preserves aperiodicity and avoids artifacts [S1].
3.  **Arrange Tiles:** Place the 8 tiles in a reference texture to satisfy edge constraints [S1]. Each edge kind appears twice in the texture; these are called twin edges [S1]. The initial layout uses slanted wrapping where bottom and top triangles share an edge [S1].
4.  **Shear and Wrap:** Apply a shear transformation to convert the slanted wrapping into square wrapping, which hardware textures require [S1].
5.  **Build Patterns:** Populate tiles with content under strict constraints [S1].
    - **Edge Crossing:** Replicate any object crossing an edge axis onto its twin edge [S1]. Neighborhoods are correlated but not identical [S1].
    - **Corner Avoidance:** Objects must never cross two edges simultaneously, as this correlates edges and replicates the object on half the cells [S1].
    - **Placement Strategy:** Place boundary-crossing objects first [S1]. Start with one object near a corner (without crossing two edges) to avoid vicinity bias [S1]. Place remaining objects freely, constrained only by not crossing the tile boundary [S1].

**Formulas:**
- Number of triplets: $N_{triplets} = 2^D$, where $D=3$ for triangular tiling [S1].
- Number of possible triangles: $N_{triangles} = 2 \times N_{triplets}$ [S1].
- Implementation subset: $N_{used} = 8$ triangles [S1].

**Parameters:**
- Number of tiles: 8 triangles (default implementation) [S1]. Can be increased to 16 for higher variability [S1].
- Texture resolution: $L$ [S1].

**Edge Cases and Pitfalls:**
- **Hardware Interpolation:** Linear interpolation at tile borders blends outside color with inside color [S1]. If the texture is not arranged to make outside colors coherent with inside colors, artifacts appear on edges [S1].
- **Object Crossing Two Edges:** Placing an object that crosses two edges correlates those edges, causing the object to be replicated on half the cells and breaking aperiodicity [S1].
- **Pre-shaded Limitation:** Since textures are pre-shaded, patterns cannot be rotated to match lighting, necessitating the edge-matching approach [S1].

## Operating characteristics
- **Memory:** Uses a subset of 8 tiles to save memory compared to the full 16-tile set [S1].
- **Performance:** Pre-shaded textures allow for real-time rendering without per-pixel shading calculations for the pattern content [S1].
- **Strengths:** Avoids visible repetitivity in pre-shaded scenes and remains compatible with hardware texture filtering when correctly arranged [S1].
- **Limitations:** Requires careful manual or algorithmic placement of content to respect edge constraints and is limited to fixed lighting [S1].
- **When to use:** When rendering large terrains or volumes with pre-shaded textures where repetitivity is visible and rotation is not feasible [S1].
- **When not to use:** When dynamic lighting requires per-pixel shading of the pattern content, or when high variability is needed beyond the 8-tile subset [S1].

## Background
Based on the NC99 aperiodic scheme [S1]. Implemented alongside regular and silhouette texcells, adaptive slicing, and non-linear filtering [S1]. Applied to rendering forest scenes on terrain using pre-shaded textures [S1]. Limited to fixed directional lights with precomputed shading [S1].

## Sources
[S1] Rendering Forest Scenes in Real-Time, https://doi.org/10.2312/egwr/egsr04/093-102, fetched 2026-10-26
