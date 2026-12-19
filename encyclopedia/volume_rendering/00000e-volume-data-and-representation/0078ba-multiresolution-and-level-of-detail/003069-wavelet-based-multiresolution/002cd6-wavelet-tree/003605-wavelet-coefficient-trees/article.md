# Wavelet Coefficient Trees

Also called: SPIHT Tree Structure, Tier-based Wavelet Tree

## Overview
Wavelet Coefficient Trees define the hierarchical parent-child relationships for wavelet coefficients in volumetric subdivision meshes [S1]. Unlike standard grid-based wavelet trees that rely on fixed octree structures, this method roots coefficient trees in the geometric elements (cells, faces, edges) of a base tier-0 mesh [S1]. It sets itself apart from sibling methods by explicitly mapping coefficient descendants to the dimensional elements of the base mesh [S1].

## How it works
The method constructs a hierarchical tree structure where each node represents a wavelet coefficient [S1]. The hierarchy is defined by the "slow growing refinement" structure, where higher tiers insert vertices associated with elements of decreasing dimension in the tier-0 mesh [S1].

**Inputs and Outputs:**
- **Input:** A volumetric subdivision mesh with tiers 0 through 3, where tier 0 contains cells, faces, and edges [S1].
- **Output:** A set of coefficient trees rooted in tier-0 mesh elements [S1].

**Data Structures:**
Each node represents a wavelet coefficient at level $l$ and tier $t$ [S1].
- **Fields:**
  - `level`: Integer $l$, indicating the refinement level.
  - `tier`: Integer $t \in \{0, 1, 2, 3\}$, indicating the refinement tier.
  - `value`: The wavelet coefficient magnitude.
  - `children`: A list of child nodes.
- **Sign Bits:** Sign bits are stored in a separate stream, distinct from the magnitude tree [S1].

**Tree Construction Rules:**
The parent-child relationships are determined by the geometric association of vertices in higher tiers with elements of the tier-0 mesh [S1].

1.  **Tier 0 Tree Structure:**
    -   **Root Association:** Tier 0 wavelets are associated with tier-0 cell centers [S1].
    -   **Children:** A tier-0 wavelet at level $l$ has three sets of children at level $l+1$: one wavelet for each subcell the tier-0 cell divides into, one wavelet for each face inserted to produce those subcells, and one wavelet for each internal edge required to subdivide the tier-0 cell [S1].

2.  **Tier 1 Tree Structure:**
    -   **Root Association:** Tier 1 vertices are associated with tier-0 face centers [S1].
    -   **Children:** A tier-1 wavelet at level $l$ has two sets of child coefficients at level $l+1$: one child wavelet for each face produced by dividing the tier-0 face, and one child wavelet for each edge introduced into the tier-0 face [S1].

3.  **Tier 2 Tree Structure:**
    -   **Root Association:** Tier 2 vertices are associated with tier-0 edge centers [S1].
    -   **Children:** A coarse wavelet coefficient at tier 3 has only tier-3 descendants, all associated with that specific tier-0 edge [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class WaveletNode:
    def __init__(self, level, tier, value):
        self.level = level
        self.tier = tier
        self.value = value
        self.children = []

def build_tier0_tree(cell_center, level):
    # [G] Standard subdivision mesh refinement computes the exact subcells, inserted faces, and internal edges.
    # The source does not specify the exact subdivision counts.
    subcells = []  # Populated by standard subdivision refinement
    inserted_faces = []  # Populated by standard subdivision refinement
    internal_edges = []  # Populated by standard subdivision refinement

    children = []
    for _ in subcells:
        children.append(WaveletNode(level + 1, 0, 0.0))
    for _ in inserted_faces:
        children.append(WaveletNode(level + 1, 0, 0.0))
    for _ in internal_edges:
        children.append(WaveletNode(level + 1, 0, 0.0))

    return WaveletNode(level, 0, 0.0, children)

def build_tier1_tree(face_center, level):
    # [G] Standard subdivision mesh refinement computes the exact sub-faces and introduced edges.
    sub_faces = []  # Populated by standard subdivision refinement
    introduced_edges = []  # Populated by standard subdivision refinement

    children = []
    for _ in sub_faces:
        children.append(WaveletNode(level + 1, 1, 0.0))
    for _ in introduced_edges:
        children.append(WaveletNode(level + 1, 1, 0.0))

    return WaveletNode(level, 1, 0.0, children)

def build_tier2_tree(edge_center, level):
    # [G] Tier 2 nodes are associated with tier-0 edge centers.
    # The source states tier 3 coefficients have only tier 3 descendants associated with that edge.
    # Exact child generation logic for tier 2 is not provided in the source.
    return WaveletNode(level, 2, 0.0)

def build_tier3_tree(edge_center, level):
    # [G] Tier 3 coefficients have only tier 3 descendants associated with the specific tier-0 edge.
    # Exact child generation logic is not provided in the source.
    return WaveletNode(level, 3, 0.0)
```

**Parameters and Edge Cases:**
-   **Sign Bits:** Sign bits are encoded into a separate stream [S1].
-   **Precision:** Vertex coordinates and scalar field values are normalized before quantization [S1].
-   **Degenerate Input:** The method relies on the validity of the subdivision mesh; if tier-0 elements are ill-defined, parent-child associations cannot be established [S1].

## Subtopics

### [Zero Tree Coding](11848-zero-tree-coding.md)
A progressive wavelet compression method that encodes the most significant bits of wavelet coefficients first, leveraging the spatial hierarchy of the transform. It distinguishes itself from sibling methods by using a "zero tree" symbol to efficiently skip entire hierarchies of insignificant coefficients, making it particularly effective for distance-based thresholding where significant regions are spatially contiguous.

## Operating characteristics
-   **Time Complexity:** Not given in the sources [S1].
-   **Memory Complexity:** Not given in the sources [S1].
-   **Performance:** Tested on synthetic and simulation data sets; measured using Root Mean Squared Error (RMSE) on vertex magnitudes after normalization and quantization [S1].
-   **Strengths:** The tier-based structure aligns with the geometric refinement of subdivision meshes, allowing for efficient progressive transmission and level-of-detail rendering based on spatial coherence [S1].
-   **Limitations:** Tree complexity increases with tier count and mesh dimensionality; separating sign bits adds encoding/decoding overhead [S1].

## Background
Introduced for the progressive compression of volumetric subdivision meshes [S1]. It builds on the slow growing refinement concept, associating wavelet coefficients with mesh elements of decreasing dimension (cells, faces, edges) as refinement increases [S1].

## Sources
[S1] Progressive Compression of Volumetric Subdivision Meshes, https://digital.library.unt.edu/ark:/67531/metadc1405535/?q=volume data compression rendering, fetched 2026-10-28
