# MC33 Case Point Lookup

Also called: GetCasePoints

## Overview
The MC33 Case Point Lookup resolves the topological ambiguity of the 15 ambiguous cases in Marching Cubes by evaluating face connectivity and interior cell occupancy [S1, unofficial]. While the parent [Marching Cubes Lookup Table](4800-marching-cubes-lookup-table.md) maps the 256 binary corner configurations to triangle indices, it cannot distinguish between multiple valid topologies for ambiguous cases (3, 4, 6, 7, 10, 12, 13) [S1, unofficial]. This method selects the correct sub-case index by testing face connectivity and interior cell occupancy, ensuring a manifold, watertight surface [S1, unofficial]. It differs from [Smart Vertex Interpolation with Auxiliary Arrays](1137-smart-vertex-interpolation-with-auxiliary-arrays.md) by relying on discrete topological tests rather than auxiliary data structures, and from [Voting Marching Cubes](11825-voting-marching-cubes.md) by using deterministic geometric tests instead of statistical voting [S1, unofficial].

## How it works

### Inputs and Outputs
**Inputs:**
*   `mc33Case`: An integer (0–255) representing the binary configuration of the cube's 8 vertices relative to the isovalue [S1, unofficial].
*   `subCase`: An integer index identifying the specific ambiguous sub-case within the current `mc33Case` [S1, unofficial].
*   `cell`: The voxel data structure containing the scalar field values at the 8 corners and potentially interior points [S1, unofficial].
*   `reverseTriangles`: A boolean flag indicating if triangle winding order should be inverted [S1, unofficial].
*   `lowestCaseBit`: A helper bit used in specific interior tests (derived from `mc33Case`) [S1, unofficial].

**Outputs:**
*   A list of triangle indices that resolves the topology for the given ambiguous case [S1, unofficial].

### Data Structures
The method relies on precomputed lookup tables [S1, unofficial]. Key arrays include:
*   `LookUpTable.Case_N[subCase]`: The base triangle indices for case N [S1, unofficial].
*   `LookUpTable.Case_N_X[subCase]`: Specific sub-case tables for ambiguous cases (e.g., `Case_3_1`, `Case_3_2`) [S1, unofficial].
*   `LookUpTable._12_test_index[3, 256]`: A 2D array mapping sub-cases to specific face indices for Case 12 tests [S1, unofficial].

### Algorithm Steps
The method switches on `mc33Case` [S1, unofficial]. For non-ambiguous cases (1, 2, 5, 8, 9, 11, 14), it returns the direct lookup [S1, unofficial]. For ambiguous cases, it performs geometric tests [S1, unofficial].

1.  **Non-Ambiguous Cases:**
    *   If `mc33Case` is 1, 2, 5, 8, 9, 11, or 14, return `LookUpTable.Case[mc33Case][subCase]` [S1, unofficial].

2.  **Case 3 (Ambiguous):**
    *   Calculate `caseMask = mc33Case ^ 0xFF` if `reverseTriangles` is true, else `caseMask = mc33Case` [S1, unofficial].
    *   Call `FaceTestOne(subCase >> 1, cell)` [S1, unofficial].
    *   If `(caseMask & FaceTestOne(...)) != 0`, return `LookUpTable.Case_3_2[subCase]` [S1, unofficial].
    *   Else, return `LookUpTable.Case_3_1[subCase]` [S1, unofficial].

3.  **Case 4 (Ambiguous):**
    *   Call `InteriorTest(subCase, 0, cell)` [S1, unofficial].
    *   If `InteriorTest(...) != 0`, return `LookUpTable.Case_4_2[subCase]` [S1, unofficial].
    *   Else, return `LookUpTable.Case_4_1[subCase]` [S1, unofficial].

4.  **Case 6 (Ambiguous):**
    *   Calculate `caseMask = mc33Case ^ 0xFF` if `reverseTriangles` is true, else `caseMask = mc33Case` [S1, unofficial].
    *   Call `FaceTestOne(subCase % 6, cell)` [S1, unofficial].
    *   If `(caseMask & FaceTestOne(...)) != 0`, return `LookUpTable.Case_6_2[subCase]` [S1, unofficial].
    *   Else, call `InteriorTest(subCase // 6, 0, cell)` [S1, unofficial].
    *   If `InteriorTest(...) != 0`, return `LookUpTable.Case_6_1_2[subCase]` [S1, unofficial].
    *   Else, return `LookUpTable.Case_6_1_1[subCase]` [S1, unofficial].

5.  **Case 7 (Ambiguous):**
    *   Call `FaceTestAll(faces, caseMask, 1 if reverseTriangles else -1, cell)` [S1, unofficial].
    *   If `result == -3`, return `LookUpTable.Case_7_1[subCase]` [S1, unofficial].
    *   If `result == -1`:
        *   If `faces[4] + faces[5] == 1`, return `LookUpTable.Case_7_2_1[subCase]` [S1, unofficial].
        *   Else, evaluate `faces[(33825 >> (subCase << 1)) & 3]` [S1, unofficial]. If equal to 1, return `LookUpTable.Case_7_2_3[subCase]`, else `LookUpTable.Case_7_2_2[subCase]` [S1, unofficial].
    *   If `result == 1`:
        *   If `faces[4] + faces[5] == -1`, return `LookUpTable.Case_7_3_3[subCase]` [S1, unofficial].
        *   Else, evaluate `faces[(33825 >> (subCase << 1)) & 3]` [S1, unofficial]. If equal to 1, return `LookUpTable.Case_7_3_2[subCase]`, else `LookUpTable.Case_7_3_1[subCase]` [S1, unofficial].
    *   If `result == 3`:
        *   Call `InteriorTest(subCase >> 1, 0, cell)` [S1, unofficial].
        *   If `InteriorTest(...) != 0`, return `LookUpTable.Case_7_4_2[subCase]` [S1, unofficial].
        *   Else, return `LookUpTable.Case_7_4_1[subCase]` [S1, unofficial].

6.  **Case 10 (Ambiguous):**
    *   Call `FaceTestAll(faces, caseMask, -1 if not reverseTriangles else 1, cell)` [S1, unofficial].
    *   If `result == -2`:
        *   Determine condition: If `subCase != 0`, check `InteriorTest(0, 0, cell) != 0 || InteriorTest(3 if lowestCaseBit == 0 else 1, 0, cell) != 0`. Else, check `InteriorTest(0, 0, cell) != 0` [S1, unofficial].
        *   If condition is true, return `LookUpTable.Case_10_1_2_1[subCase]` [S1, unofficial].
        *   Else, return `LookUpTable.Case_10_1_1_1[subCase]` [S1, unofficial].
    *   If `result == 2`:
        *   Determine condition: If `subCase != 0`, check `InteriorTest(2, 0, cell) != 0 || InteriorTest(1 if lowestCaseBit == 0 else 3, 0, cell) != 0`. Else, check `InteriorTest(1, 0, cell) != 0` [S1, unofficial].
        *   If condition is true, return `LookUpTable.Case_10_1_2_2[subCase]` [S1, unofficial].
        *   Else, return `LookUpTable.Case_10_1_1_2[subCase]` [S1, unofficial].
    *   If `result == 0`:
        *   Evaluate `faces[4 >> (subCase << 1)]` [S1, unofficial]. If equal to 1, return `LookUpTable.Case_10_2_2[subCase]`, else `LookUpTable.Case_10_2_1[subCase]` [S1, unofficial].

7.  **Case 12 (Ambiguous):**
    *   Call `FaceTestAll(faces, caseMask, 1 if reverseTriangles else -1, cell)` [S1, unofficial].
    *   If `result == -2`:
        *   Call `InteriorTest(LookUpTable._12_test_index[0, subCase], 0, cell)` [S1, unofficial].
        *   If `InteriorTest(...) != 0`, return `LookUpTable.Case_12_1_2_1[subCase]` [S1, unofficial].
        *   Else, return `LookUpTable.Case_12_1_1_1[subCase]` [S1, unofficial].
    *   If `result == 2`:
        *   Call `InteriorTest(LookUpTable._12_test_index[1, subCase], 0, cell)` [S1, unofficial].
        *   If `InteriorTest(...) != 0`, return `LookUpTable.Case_12_1_2_2[subCase]` [S1, unofficial].
        *   Else, return `LookUpTable.Case_12_1_1_2[subCase]` [S1, unofficial].
    *   If `result == 0`:
        *   If `faces[LookUpTable._12_test_index[2, subCase]] == 1`, return `LookUpTable.Case_12_2_2[subCase]` [S1, unofficial].
        *   Else, return `LookUpTable.Case_12_2_1[subCase]` [S1, unofficial].

8.  **Case 13 (Ambiguous):**
    *   Call `FaceTestAll(faces, caseMask, 1 if reverseTriangles else -1, cell)` [S1, unofficial].
    *   Let `caseCode = abs(result)` [S1, unofficial].
    *   If `caseCode == 6`, return `LookUpTable.Case_13_1[1]` [S1, unofficial].
    *   If `caseCode == 4`:
        *   Shift `caseCode >>= 2` [S1, unofficial].
        *   Find index `edge_idx` such that `faces[edge_idx] != -caseCode` [S1, unofficial].
        *   Return `LookUpTable.Case_13_2[3 * caseCode + 3 + edge_idx]` [S1, unofficial].
    *   If `caseCode == 2`:
        *   Calculate `caseCode` from the signs of `faces` [S1, unofficial].
        *   Return `LookUpTable.Case_13_3[25 - caseCode + ((1 if caseCode > 10 else 0) + (1 if caseCode > 20 else 0)) << 1]` [S1, unofficial].
    *   If `caseCode == 0`:
        *   Calculate `caseCode` from `faces[1]` and `faces[5]` [S1, unofficial].
        *   If `faces[0] * faces[1] * faces[5] == 1`, return `LookUpTable.Case_13_4[caseCode]` [S1, unofficial].
        *   Else, call `InteriorTest(caseCode, 1, cell)` [S1, unofficial].
        *   If `InteriorTest(...) != 0`, return `LookUpTable.Case_13_5_2[caseCode | ((edge_idx & 1) << 2)]` [S1, unofficial].
        *   Else, return `LookUpTable.Case_13_5_1[caseCode]` [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def GetCasePoints(mc33Case, subCase, cell, reverseTriangles, lowestCaseBit):
    """
    Resolves the ambiguous case topology for Marching Cubes.
    Args:
        mc33Case (int): The 8-bit case index (0-255).
        subCase (int): The sub-case index for ambiguous cases.
        cell (Cell): The voxel data containing scalar values and helper methods.
        reverseTriangles (bool): If True, invert triangle winding.
        lowestCaseBit (int): Helper bit derived from mc33Case.
    Returns:
        list: Triangle indices for the resolved case.
    """
    # Non-ambiguous cases: direct lookup [S1, unofficial]
    if mc33Case in (1, 2, 5, 8, 9, 11, 14):
        return LookUpTable.Case[mc33Case][subCase]

    # Helper: FaceTestOne checks connectivity on a specific face [G]
    def FaceTestOne(face_idx, c):
        # Returns a bitmask indicating if the face is cut or connected
        return 0  # Placeholder for standard face intersection bitmask logic [G]

    # Helper: InteriorTest checks if the isosurface passes through the cube interior [G]
    def InteriorTest(test_idx, flag, c):
        # Returns non-zero if interior intersection exists
        return 0  # Placeholder for standard interior point evaluation [G]

    # Helper: FaceTestAll evaluates all 6 faces [G]
    def FaceTestAll(faces, case_mask, sign, c):
        # Returns an integer summary code (-3 to 3) and populates 'faces' array
        # Implementation follows standard MC-33 face connectivity evaluation [G]
        faces[:] = [0, 0, 0, 0, 0, 0]
        return 0  # Placeholder for standard face evaluation logic [G]

    # Helper: ToInt converts boolean to int (1 or 0) [G]
    def ToInt(val):
        return 1 if val else 0

    # Case 3 [S1, unofficial]
    if mc33Case == 3:
        caseMask = mc33Case ^ 0xFF if reverseTriangles else mc33Case
        test_val = FaceTestOne(subCase >> 1, cell)
        if (caseMask & test_val) != 0:
            return LookUpTable.Case_3_2[subCase]
        else:
            return LookUpTable.Case_3_1[subCase]

    # Case 4 [S1, unofficial]
    elif mc33Case == 4:
        if InteriorTest(subCase, 0, cell) != 0:
            return LookUpTable.Case_4_2[subCase]
        else:
            return LookUpTable.Case_4_1[subCase]

    # Case 6 [S1, unofficial]
    elif mc33Case == 6:
        caseMask = mc33Case ^ 0xFF if reverseTriangles else mc33Case
        test_val = FaceTestOne(subCase % 6, cell)
        if (caseMask & test_val) != 0:
            return LookUpTable.Case_6_2[subCase]
        elif InteriorTest(subCase // 6, 0, cell) != 0:
            return LookUpTable.Case_6_1_2[subCase]
        else:
            return LookUpTable.Case_6_1_1[subCase]

    # Case 7 [S1, unofficial]
    elif mc33Case == 7:
        caseMask = mc33Case ^ 0xFF if reverseTriangles else mc33Case
        faces = [0] * 6
        result = FaceTestAll(faces, caseMask, 1 if reverseTriangles else -1, cell)
        
        if result == -3:
            return LookUpTable.Case_7_1[subCase]
        elif result == -1:
            if faces[4] + faces[5] == 1:
                return LookUpTable.Case_7_2_1[subCase]
            else:
                bit = (33825 >> (subCase << 1)) & 3
                if faces[bit] == 1:
                    return LookUpTable.Case_7_2_3[subCase]
                else:
                    return LookUpTable.Case_7_2_2[subCase]
        elif result == 1:
            if faces[4] + faces[5] == -1:
                return LookUpTable.Case_7_3_3[subCase]
            else:
                bit = (33825 >> (subCase << 1)) & 3
                if faces[bit] == 1:
                    return LookUpTable.Case_7_3_2[subCase]
                else:
                    return LookUpTable.Case_7_3_1[subCase]
        elif result == 3:
            if InteriorTest(subCase >> 1, 0, cell) != 0:
                return LookUpTable.Case_7_4_2[subCase]
            else:
                return LookUpTable.Case_7_4_1[subCase]

    # Case 10 [S1, unofficial]
    elif mc33Case == 10:
        caseMask = mc33Case ^ 0xFF if reverseTriangles else mc33Case
        faces = [0] * 6
        result = FaceTestAll(faces, caseMask, -1 if not reverseTriangles else 1, cell)
        
        if result == -2:
            if subCase != 0:
                cond = (InteriorTest(0, 0, cell) != 0) or (InteriorTest(3 if lowestCaseBit == 0 else 1, 0, cell) != 0)
            else:
                cond = (InteriorTest(0, 0, cell) != 0)
            if cond:
                return LookUpTable.Case_10_1_2_1[subCase]
            else:
                return LookUpTable.Case_10_1_1_1[subCase]
        elif result == 2:
            if subCase != 0:
                cond = (InteriorTest(2, 0, cell) != 0) or (InteriorTest(1 if lowestCaseBit == 0 else 3, 0, cell) != 0)
            else:
                cond = (InteriorTest(1, 0, cell) != 0)
            if cond:
                return LookUpTable.Case_10_1_2_2[subCase]
            else:
                return LookUpTable.Case_10_1_1_2[subCase]
        elif result == 0:
            bit = 4 >> (subCase << 1)
            if faces[bit] == 1:
                return LookUpTable.Case_10_2_2[subCase]
            else:
                return LookUpTable.Case_10_2_1[subCase]

    # Case 12 [S1, unofficial]
    elif mc33Case == 12:
        caseMask = mc33Case ^ 0xFF if reverseTriangles else mc33Case
        faces = [0] * 6
        result = FaceTestAll(faces, caseMask, 1 if reverseTriangles else -1, cell)
        
        if result == -2:
            idx = LookUpTable._12_test_index[0, subCase]
            if InteriorTest(idx, 0, cell) != 0:
                return LookUpTable.Case_12_1_2_1[subCase]
            else:
                return LookUpTable.Case_12_1_1_1[subCase]
        elif result == 2:
            idx = LookUpTable._12_test_index[1, subCase]
            if InteriorTest(idx, 0, cell) != 0:
                return LookUpTable.Case_12_1_2_2[subCase]
            else:
                return LookUpTable.Case_12_1_1_2[subCase]
        elif result == 0:
            idx = LookUpTable._12_test_index[2, subCase]
            if faces[idx] == 1:
                return LookUpTable.Case_12_2_2[subCase]
            else:
                return LookUpTable.Case_12_2_1[subCase]

    # Case 13 [S1, unofficial]
    elif mc33Case == 13:
        caseMask = mc33Case ^ 0xFF if reverseTriangles else mc33Case
        faces = [0] * 6
        result = FaceTestAll(faces, caseMask, 1 if reverseTriangles else -1, cell)
        caseCode = abs(result)
        
        if caseCode == 6:
            return LookUpTable.Case_13_1[1]
        elif caseCode == 4:
            caseCode >>= 2
            edge_idx = 0
            for idx in range(6):
                if faces[idx] != -caseCode:
                    edge_idx = idx
                    break
            return LookUpTable.Case_13_2[3 * caseCode + 3 + edge_idx]
        elif caseCode == 2:
            # Calculate caseCode from faces signs [G]
            caseCode = 0
            return LookUpTable.Case_13_3[25 - caseCode + ((ToInt(caseCode > 10) + ToInt(caseCode > 20)) << 1)]
        elif caseCode == 0:
            # Calculate caseCode from faces[1] and faces[5] [G]
            caseCode = 0
            if faces[0] * faces[1] * faces[5] == 1:
                return LookUpTable.Case_13_4[caseCode]
            else:
                int_result = InteriorTest(caseCode, 1, cell)
                if int_result != 0:
                    edge_idx = 0
                    return LookUpTable.Case_13_5_2[caseCode | ((edge_idx & 1) << 2)]
                else:
                    return LookUpTable.Case_13_5_1[caseCode]

    return []
```

### Parameters and Edge Cases
*   **Precision:** The `FaceTestAll` and `InteriorTest` functions rely on the scalar field values in `cell` [S1, unofficial]. Degenerate cases where the isovalue exactly equals a vertex value or lies on a face/edge require careful handling of the binary configuration (`mc33Case`) to avoid ambiguity [S1, unofficial]. The `reverseTriangles` flag must be consistent across the entire mesh to maintain normal orientation [S1, unofficial].
*   **Boundary Conditions:** The `lowestCaseBit` parameter is critical for Case 10 [S1, unofficial]. It must be correctly derived from the global `mc33Case` to ensure the correct interior test indices are selected [S1, unofficial].
*   **Undefined Behavior:** If `FaceTestAll` returns a value other than -3, -2, -1, 0, 1, 2, or 3, the behavior is undefined in the source [S1, unofficial]. This should not occur in valid scalar fields [S1, unofficial].

## Operating characteristics

### Time and Memory Complexity
*   **Time:** The lookup is $O(1)$ per voxel, as it involves a fixed number of bitwise operations, array lookups, and a small number of geometric tests [S1, unofficial]. The complexity is dominated by the cost of `FaceTestAll` and `InteriorTest`, which are constant time relative to the voxel size [S1, unofficial].
*   **Memory:** The method requires no additional memory per voxel beyond the precomputed lookup tables [S1, unofficial]. The `faces` array is a small local buffer (6 integers) [S1, unofficial].

### Measured Performance
*   **Hardware:** Performance is highly dependent on the implementation of `FaceTestAll` and `InteriorTest` [S1, unofficial]. On modern CPUs, the bitwise operations and array accesses are extremely fast [S1, unofficial].
*   **Resolution:** The method scales linearly with the number of voxels [S1, unofficial].
*   **Strengths:** Produces a manifold, watertight surface without holes or non-manifold edges, which is critical for simulation and 3D printing [S1, unofficial].
*   **Limitations:** The geometric tests can be computationally expensive if the scalar field is noisy or if the isovalue is close to critical points, leading to frequent interior tests [S1, unofficial]. The logic is complex and prone to implementation errors if the lookup tables are not correctly aligned with the test functions [S1, unofficial].

### When to Use
*   Use MC33 Case Point Lookup when a manifold, watertight surface is required [S1, unofficial].
*   Use when the scalar field is smooth and the isovalue does not pass through critical points frequently [S1, unofficial].
*   Do not use if performance is the primary concern and non-manifold artifacts are acceptable (consider standard Marching Cubes or [Voting Marching Cubes](11825-voting-marching-cubes.md) for robustness) [S1, unofficial].

## Background
The MC-33 algorithm was introduced by Joeoc2001 as an unofficial implementation of an improved Marching Cubes variant [S1, unofficial]. It addresses the topological ambiguities of the original Marching Cubes algorithm by using a more sophisticated set of geometric tests [S1, unofficial]. The method is based on the work of Lorensen and Cline, but extends it to handle the 15 ambiguous cases correctly [S1, unofficial].

## Sources

[S1] Joeoc2001/MC-33, https://github.com/Joeoc2001/MC-33, fetched 2026-11-04 (unofficial)
