# Voxel Face Normal and Offset Mapping

Also called: Voxel Face Enum Mapping

## Overview
This method maps a discrete voxel face identifier to its continuous 3D geometric properties [G]. It translates a logical face index into a unit normal vector for shading calculations and an integer offset vector for neighbor voxel access during surface extraction [S1, unofficial]. It differs from [Face Direction and Quad Geometry](4881-face-direction-and-quad-geometry.md) by handling the data mapping logic rather than mesh assembly primitives [G].

## How it works
**Inputs:** A face identifier, typically an enumeration (`EVoxelFace`) or integer index [S1, unofficial].
**Outputs:** A 3D unit normal vector $\mathbf{n}$ and a 3D integer offset vector $\mathbf{o}$ [S1, unofficial].

**Data Structures:**
The face identifier is an integer [S2, unofficial]. Standard implementations use indices 0–5 for cube faces [S2, unofficial]. Indices 6–7 (`V3_SPRITE_RIGHT`, `V3_SPRITE_LEFT`) are reserved for sprites and do not map to standard voxel normals [S2, unofficial].

**Mapping Logic:**
The method performs a direct lookup based on the face direction [S1, unofficial]. The normal $\mathbf{n}$ and offset $\mathbf{o}$ are identical for the standard 6-face configuration [S1, unofficial].

1. **Normal Vector Mapping:** Top $\rightarrow (0, 0, 1)$, Bottom $\rightarrow (0, 0, -1)$, North $\rightarrow (0, 1, 0)$, South $\rightarrow (0, -1, 0)$, East $\rightarrow (1, 0, 0)$, West $\rightarrow (-1, 0, 0)$ [S1, unofficial].
2. **Offset Vector Mapping:** Identical to the normal vector but interpreted as integer coordinates for neighbor voxel access [S1, unofficial].
3. **Opposite Face Calculation:** Top $\leftrightarrow$ Bottom, North $\leftrightarrow$ South, East $\leftrightarrow$ West, invalid input $\rightarrow$ input [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def get_face_normal_and_offset(face_id: int):
    """Returns (normal: tuple, offset: tuple) for a given face ID."""
    mapping = {
        0: ((0, 0, 1), (0, 0, 1)),
        1: ((0, 0, -1), (0, 0, -1)),
        2: ((0, 1, 0), (0, 1, 0)),
        3: ((0, -1, 0), (0, -1, 0)),
        4: ((1, 0, 0), (1, 0, 0)),
        5: ((-1, 0, 0), (-1, 0, 0))
    }
    return mapping.get(face_id, ((0, 0, 0), (0, 0, 0)))

def get_opposite_face(face_id: int):
    """Returns the index of the opposite face."""
    opposite = {0: 1, 1: 0, 2: 3, 3: 2, 4: 5, 5: 4}
    return opposite.get(face_id, face_id)
```

**Parameters:**
Indexing conventions vary across implementations [G]. [S1, unofficial] assigns Top=0, while [S2, unofficial] assigns Left=0 [S2, unofficial]. The implementer must align the face identifier with the specific enum definition used in the geometry generation step [G].

**Edge Cases:**
An invalid face identifier (outside 0–5) returns a zero vector $(0, 0, 0)$ [S1, unofficial]. The caller must validate the input to prevent invalid neighbor access or shading artifacts [G].

## Subtopics

### Face Identifier Enum
The `EVoxelFace` enum defines logical face directions [S1, unofficial]. Index-to-direction assignment varies by implementation, with [S1, unofficial] using Top=0 and [S2, unofficial] using Left=0 [S2, unofficial]. This variation dictates the lookup table order in the mapping function [G]. The enum must remain consistent with [Face Direction and Quad Geometry](4881-face-direction-and-quad-geometry.md) to ensure normals align with generated quad vertices [G].

## Operating characteristics
* **Time Complexity:** $O(1)$ per face via switch or array lookup [G].
* **Memory Complexity:** $O(1)$ auxiliary space [G].
* **Strengths:** Extremely fast execution with minimal branching overhead [G].
* **Limitations:** Requires valid input; incorrect enum mapping causes geometric errors [G].
* **When to use:** Required during surface extraction for exposed faces to determine normals for lighting and neighbor coordinates for boundary checks [G].

## Background
This method is a fundamental component of voxel-based terrain rendering and blocky meshing approaches [G]. It is widely implemented in modern voxel libraries to separate logical face identification from geometric representation [G].

## Sources
[S1] draquel/VoxelWorlds, https://github.com/draquel/VoxelWorlds, fetched 2026-10-27 (unofficial)
[S2] myusernameisbetter/42-Vox, https://github.com/myusernameisbetter/42-Vox, fetched 2026-10-27 (unofficial)
