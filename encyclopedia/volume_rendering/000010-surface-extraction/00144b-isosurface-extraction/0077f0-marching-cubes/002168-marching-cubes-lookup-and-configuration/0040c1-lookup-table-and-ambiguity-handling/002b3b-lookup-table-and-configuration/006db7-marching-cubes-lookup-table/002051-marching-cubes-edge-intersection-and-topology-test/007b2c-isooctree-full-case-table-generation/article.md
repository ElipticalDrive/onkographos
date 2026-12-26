# IsoOctree Full Case Table Generation


## Overview
This method generates a comprehensive lookup table for Marching Cubes cases to resolve topological ambiguities by analyzing the configuration of ambiguous faces on a cube's surface [S1, unofficial]. It maps every combination of cube corner signs and ambiguous face resolutions to a specific triangulation index, ensuring that the resulting surface is topologically correct [S1, unofficial]. Unlike standard implementations that handle ambiguities at runtime, this method pre-computes mappings based on Marching Squares ambiguity resolution for efficient lookup during voxel traversal [S1, unofficial].

## How it works
### Inputs and Outputs
- **Inputs**: Cube corner signs (8 bits), a pre-existing Marching Squares lookup table defining 2D ambiguous face triangulations, and geometric definitions of cube edges and faces [S1, unofficial].
- **Outputs**: An array `__fullCaseMap` of size $2^{(Cube::CORNERS + Cube::FACES)}$ mapping composite states to table indices, and an array `__fullCaseTable` containing edge lists for each case [S1, unofficial].

### Data Structures
- **`__fullCaseMap`**: An array initialized to -1 that maps a composite key `(idx, aFlag, uaFlag)` to an integer index in `__fullCaseTable` [S1, unofficial].
- **`__fullCaseTable`**: An array of entries where each entry holds a list of edges converted into closed loops for the corresponding case [S1, unofficial].

### Steps
1. Initialize `__fullCaseMap` of size $2^{(Cube::CORNERS + Cube::FACES)}$ with -1, and initialize `tSize` to 0 [S1, unofficial].
2. Iterate through all $2^{Cube::CORNERS}$ possible corner configurations (`idx`). For each configuration, initialize `tCount` to 1 [S1, unofficial].
3. For each of the `Cube::FACES`, extract the face corner indices from the cube corner index `idx`. If the corresponding Marching Squares case has exactly 2 triangles (ambiguous), multiply `tCount` by 2 [S1, unofficial].
4. Accumulate `tCount` into `tSize` to determine the total number of entries needed for the full case table [S1, unofficial].
5. Resize `__fullCaseTable` to `tSize` entries [S1, unofficial].
6. Iterate through all $2^{Cube::CORNERS}$ corner configurations again. For each, classify faces into two lists: `aFaces` (ambiguous, count==2) and `uaFaces` (unambiguous) [S1, unofficial].
7. Iterate through all $2^{aCount}$ subsets of ambiguous faces (`aIndex`). Construct an `aFlag` bitmask representing the selected ambiguous faces [S1, unofficial].
8. For each face `f`, determine the face index `fIdx`. If face `f` is in the ambiguous set (`aFlag`), set the highest bit of `fIdx` (using `Square::CORNERS`). Otherwise, populate `fIdx` from the cube corner index `idx` [S1, unofficial].
9. For each triangle in the Marching Squares case for `fIdx`, add the corresponding cube edge pair to the `edges` list. If `off` is true, push `(first, second)`, else `(second, first)` [S1, unofficial].
10. Iterate through all $2^{uaCount}$ subsets of unambiguous faces (`uaIndex`). Construct a `uaFlag` bitmask [S1, unofficial].
11. Map the combined state (corner index `idx`, ambiguous face flag `aFlag`, unambiguous face flag `uaFlag`) to the current table index `tSize` in `__fullCaseMap` [S1, unofficial].
12. Call `GetEdgeLoops(edges, __fullCaseTable[tSize])` to convert the list of edges into closed loops for the current case, then increment `tSize` [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_full_case_table():
    CORNERS = 8
    FACES = 6
    SQUARE_CORNERS = 4

    # Step 1
    full_case_map = [-1] * (2 ** (CORNERS + FACES))
    t_size = 0

    # Steps 2-4: Calculate table size
    for idx in range(2 ** CORNERS):
        t_count = 1
        for f in range(FACES):
            # [G] Extract 4 corner bits for face f from the 8-bit corner index
            face_corners = (idx >> (f * 2)) & 0xF
            ms_case = face_corners  # [G] MS case index matches corner configuration bits
            if ms_case in (2, 6):  # [G] Ambiguous MS cases have exactly 2 triangles
                t_count *= 2
        t_size += t_count

    # Step 5
    full_case_table = [None] * t_size

    # Steps 6-12: Populate table
    for idx in range(2 ** CORNERS):
        a_faces = []
        ua_faces = []
        for f in range(FACES):
            face_corners = (idx >> (f * 2)) & 0xF
            ms_case = face_corners
            if ms_case in (2, 6):
                a_faces.append(f)
            else:
                ua_faces.append(f)

        a_count = len(a_faces)
        ua_count = len(ua_faces)

        # Step 7
        for a_index in range(2 ** a_count):
            a_flag = a_index
            edges = []

            # Step 8
            for f in range(FACES):
                if f in a_faces and (a_flag >> a_faces.index(f)) & 1:
                    f_idx = (idx >> (f * 2)) & 0xF
                    f_idx |= (1 << SQUARE_CORNERS)  # Set highest bit for ambiguous face
                else:
                    f_idx = (idx >> (f * 2)) & 0xF

                # Step 9
                triangles = get_marching_squares_triangles(f_idx)  # [G] Returns edge pairs for MS case
                for tri in triangles:
                    first, second = get_cube_edge_pair(f, tri[0], tri[1])  # [G] Maps face-local corners to cube vertices
                    off = is_triangle_oriented_offside(tri)  # [G] Checks winding orientation
                    if off:
                        edges.append((first, second))
                    else:
                        edges.append((second, first))

            # Step 10
            for ua_index in range(2 ** ua_count):
                ua_flag = ua_index
                # Step 11
                key = (idx, a_flag, ua_flag)
                full_case_map[key] = t_size
                # Step 12
                get_edge_loops(edges, full_case_table[t_size])  # [G] Connects edges into closed loops
                t_size += 1

    return full_case_map, full_case_table
```

### Parameters and Edge Cases
- **Ambiguity Definition**: A face is ambiguous if the Marching Squares case has exactly 2 triangles, corresponding to cases 2 and 6 in the standard 16-case MS table [S1, unofficial].
- **Bit Packing**: The `aFlag` and `uaFlag` are bitmasks where the number of bits equals the count of ambiguous/unambiguous faces for the given corner configuration [S1, unofficial].
- **Precision**: The algorithm is combinatorial and exact; no floating-point precision issues arise during table generation [S1, unofficial].
- **Degenerate Input**: If the Marching Squares table is not correctly defined for ambiguous cases, the generated table will be topologically incorrect [S1, unofficial].

## Subtopics

### [Marching Cubes Indexing and Case Table Interface](24612-marching-cubes-indexing-and-case-table-interface.md)
Provides the runtime lookup mechanism that consumes the generated table, handling edge loops, ambiguity detection, and root existence checks per cube or edge. Choose this when integrating the precomputed table into a voxel traversal pipeline.

## Operating characteristics
- **Time Complexity**: $O(1)$ relative to the scene, but $O(2^8 \cdot 2^6)$ in the worst case for table generation [G]. Since $2^8=256$ and the maximum number of ambiguous faces is 6, the maximum entries per corner configuration is 64 [G]. Total table size is at most $256 \times 64 = 16384$ entries, representing a one-time cost [G].
- **Memory Complexity**: The table size is bounded by 16,384 entries [G]. Each entry contains a small number of triangles (typically 1-4) [G]. Memory usage is low and constant [G].
- **Strengths**: Provides topologically correct surfaces for all ambiguous cases. Fast runtime lookup ($O(1)$ per cube) [S1, unofficial].
- **Limitations**: Requires pre-computation. The table size, while small, is larger than standard Marching Cubes if not all ambiguous cases are used [S1, unofficial].
- **Measured Performance**: Not given in the sources.

## Background
This method is part of the IsoOctree algorithm developed by Michael Kazhdan [S1, unofficial]. The full case table generation is a crucial preprocessing step that resolves the topological ambiguities inherent in the Marching Cubes algorithm by leveraging the Marching Squares ambiguity resolution [S1, unofficial]. The source code provided is from an unofficial Unix port of Kazhdan's IsoOctree implementation [S1, unofficial].

## Sources
[S1] GitHub - maxjiang93/IsoOctree: IsoOctree (Unix Port for Misha Kazhdan's ..., https://github.com/maxjiang93/IsoOctree, fetched 2026-11-16 (unofficial)
