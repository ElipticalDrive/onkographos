# Marching Cubes Indexing and Case Table Interface

Also called: Cubic Vertex/Edge/Face Indexing, MC Case Table, MC Lookup Tables, Marching Cubes Topology Lookup

## Overview
The Marching Cubes Indexing and Case Table Interface provides data structures and algorithms to resolve topological ambiguities in isosurface extraction [S1, unofficial]. It maps scalar values at cube vertices to edge connectivity lists and handles ambiguous cases via full case tables [S2, unofficial]. It distinguishes itself from basic implementations by explicitly supporting ambiguity detection and root existence checks per cube or edge [S1, unofficial].

## How it works
### Inputs and Outputs
*   **Inputs**: Scalar field values at the 8 corners of a voxel cube and an isovalue threshold [S1, unofficial].
*   **Outputs**: Edge connectivity lists (pairs of edge indices defining line segments) and boolean flags indicating ambiguity or root existence [S2, unofficial].

### Data Structures
The interface relies on constant definitions for cube topology and lookup tables [S1, unofficial].

**Cube Constants** [S1, unofficial]:
*   `CORNERS = 8`
*   `EDGES = 12`
*   `FACES = 6`

**Lookup Tables** [S1, unofficial]:
1.  **Standard Case Table (`__caseTable`)**:
    *   Size: $2^8 = 256$ entries.
    *   Type: `vector<vector<int>>` (list of edge indices).
    *   Purpose: Stores edge connectivity for standard (non-ambiguous) cases.
2.  **Full Case Map (`__fullCaseMap`)**:
    *   Size: $2^{8+6} = 16384$ entries.
    *   Type: Array mapping full case indices to standard case indices or ambiguity flags.
3.  **Full Case Table (`__fullCaseTable`)**:
    *   Size: $2^{14} = 16384$ entries.
    *   Type: `vector<vector<vector<int>>>` (nested lists of edge indices).
    *   Purpose: Stores edge connectivity for all cases, including resolved ambiguities.

**Indexing Helpers** [S1, unofficial]:
Static methods for mapping between geometric entities:
*   `CornerIndex`: Maps node index and corner offset to a global corner ID.
*   `FactorCornerIndex`: Decomposes a corner ID into $(x, y, z)$ coordinates.
*   `EdgeCorners`: Returns the two corner indices connected by an edge.
*   `FaceCorners`: Returns the four corner indices of a face.
*   `FaceReflectFaceIndex`, `EdgeReflectEdgeIndex`: Handles symmetry operations for neighbor lookups.

### Steps
1.  Initialize the standard case table by calling `SetCaseTable()` [S2, unofficial].
2.  Initialize the full case table (handling ambiguities) by calling `SetFullCaseTable()` [S2, unofficial].
3.  Compute the standard Marching Cubes index $I_{std} \in [0, 255]$ from scalar values at the 8 cube corners and an isovalue [S2, unofficial].
4.  Compute the full case index $I_{full} \in [0, 16383]$ considering face orientations for ambiguity resolution [S2, unofficial].
5.  Retrieve the edge connectivity list for a given standard case index [S2, unofficial].
6.  Retrieve the edge connectivity list for a given full case index [S2, unofficial].
7.  Check if a standard case index is ambiguous [S2, unofficial].
8.  Check if a specific face in a full case is ambiguous [S2, unofficial].
9.  Check if a standard case index has any roots (intersections) [S2, unofficial].
10. Check if a specific edge in a case has a root [S2, unofficial].

### Formulas
The standard case index is computed as:
$$ I_{std} = \sum_{i=0}^{7} 2^i \cdot \mathbb{I}(v_i > \text{iso}) $$
where $v_i$ is the scalar value at corner $i$, $\text{iso}$ is the isovalue, and $\mathbb{I}(\cdot)$ is the indicator function.

The full case index incorporates face orientation bits $o_j \in \{0, 1\}$ for each of the 6 faces:
$$ I_{full} = I_{std} + \sum_{j=0}^{5} 2^{8+j} \cdot o_j $$

### Parameters and Edge Cases
*   **Isovalue**: Equality handling is not specified in the sources; [G] typically treated consistently as below or above.
*   **Ambiguity**: Cases 10, 11, 12, 13 are ambiguous in standard MC; resolved via face orientations in the full table [S2, unofficial].
*   **Precision**: Floating-point comparisons near the isovalue may cause inconsistency; [G] use a small epsilon for comparisons.

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class MarchingCubesInterface:
    CORNERS = 8
    EDGES = 12
    FACES = 6

    __caseTable = [None] * 256
    __fullCaseMap = [None] * 16384
    __fullCaseTable = [None] * 16384

    def __init__(self):
        self.SetCaseTable()
        self.SetFullCaseTable()

    def SetCaseTable(self):
        # Populate __caseTable with standard MC configurations.
        # [G] Standard implementation hardcodes the 15 unique edge patterns and their symmetries.
        pass

    def SetFullCaseTable(self):
        # Populate __fullCaseTable and __fullCaseMap.
        # [G] Analyzes face orientations to resolve ambiguous cases 10-13.
        pass

    def ComputeStandardIndex(self, corner_values, isovalue):
        index = 0
        for i in range(self.CORNERS):
            if corner_values[i] > isovalue:
                index |= (1 << i)
        return index

    def ComputeFullIndex(self, corner_values, isovalue, face_orientations):
        std_index = self.ComputeStandardIndex(corner_values, isovalue)
        full_index = std_index
        for f in range(self.FACES):
            if face_orientations[f]:
                full_index |= (1 << (self.CORNERS + f))
        return full_index

    def GetEdgeConnectivity(self, index, use_full_table=False):
        if use_full_table:
            return self.__fullCaseTable[index] if 0 <= index < 16384 else []
        return self.__caseTable[index] if 0 <= index < 256 else []

    def IsAmbiguous(self, index, face_index=None):
        if face_index is not None:
            # Check specific face in full case
            # [G] Logic checks if face_index corresponds to an ambiguous face in the configuration.
            return False
        # Check if standard case is ambiguous
        # [G] Ambiguous cases in MC are typically 10, 11, 12, 13.
        return index in [10, 11, 12, 13]

    def HasRoots(self, index):
        # [G] Cases 0 and 255 have no intersections.
        return 0 < index < 255

    def HasEdgeRoots(self, index, edge_index):
        edges = self.GetEdgeConnectivity(index)
        for edge_pair in edges:
            if edge_index in edge_pair:
                return True
        return False
```

## Operating characteristics
*   **Time Complexity**: Lookup is $O(1)$ for both standard and full tables [G].
*   **Memory Complexity**: Standard table uses 256 entries, full table uses 16384 entries [S1, unofficial].
*   **Strengths**: Resolves topological ambiguities without runtime computation, supports fast root/ambiguity checks [S1, unofficial].
*   **Limitations**: Higher memory usage for the full table [S1, unofficial].
*   **When to Use**: Not given in the sources.
*   **When Not to Use**: Not given in the sources.

## Background
The interface is part of the IsoOctree library for adaptive mesh generation [S1, unofficial]. The origin and development history of the specific indexing interface are not given in the sources.

## Sources
[S1] IsoOctree, https://github.com/SpectacularAI/IsoOctree, fetched 2026-11-06 (unofficial)
[S2] GitHub - maxjiang93/IsoOctree: IsoOctree (Unix Port for Misha Kazhdan's ..., https://github.com/maxjiang93/IsoOctree, fetched 2026-11-16 (unofficial)
