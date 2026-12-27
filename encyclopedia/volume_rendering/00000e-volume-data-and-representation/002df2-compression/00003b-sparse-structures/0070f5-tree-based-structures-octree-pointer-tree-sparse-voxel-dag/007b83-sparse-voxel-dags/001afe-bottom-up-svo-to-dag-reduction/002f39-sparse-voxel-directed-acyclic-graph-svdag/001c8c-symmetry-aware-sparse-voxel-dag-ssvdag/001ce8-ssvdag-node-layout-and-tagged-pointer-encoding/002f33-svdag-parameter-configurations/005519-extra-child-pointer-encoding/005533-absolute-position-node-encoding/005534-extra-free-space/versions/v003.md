# Extra free space
## Overview
Extra free space is a data hiding technique that encodes information by leaving variable-sized, 32-bit aligned gaps between nodes in the SVDAG addressing space [S1]. It preserves the 3D scene geometry by filling these gaps with zero bits, distinguishing itself from sibling methods like "Data Hiding in Unused Mask Space" by operating on structural layout rather than modifying node bit-fields [S1].
## How it works
**Inputs and Outputs:**
*   **Input:** An SVDAG data structure where nodes are assumed to be concatenated contiguously to fill addressing space economically [S1].
*   **Output:** The same SVDAG with encoded information stored in gaps between nodes [S1].

**Data Structures:**
The SVDAG decomposes space into 8 suboctants [S1]. Each node contains an 8-bit child node mask (1 bit per child) [S1]. Nodes are normally stored contiguously [S1].

**Steps:**
1. Assume nodes are concatenated contiguously to fill addressing space economically [S1].
2. Leave free space between nodes where no information is stored [S1].
3. Encode information in the size and location of the free space [S1].
4. Fill the free space with strings of 0 bits [S1].

**Formulas:**
Not given in the sources.

**Parameters:**
*   **Alignment:** 32-bit [S1].
*   **Padding Content:** Strings of 0 bits [S1].

**Edge Cases and Pitfalls:**
*   **Detection:** Analysis of the assumed number and size of nodes compared to the real size of the data structure reveals discrepancies [S1].
*   **Geometry Preservation:** The method must not alter the represented geometry of the 3D scene [S1].

## Subtopics

### Data Hiding in Unused Mask Space
This variant hides information by filling the 24-bit unused space within the 32-bit child node mask of SVDAG nodes [S1].
*   **Definition:** Identifies the 32-bit child node mask, locates the 24 bits of unused space immediately following the 8-bit mask, and writes secret data bits into this space [S1].
*   **Capacity:** 24 bits (3 Bytes) per non-leaf node [S1]. This represents 8.33% of node size with 8 pointers, 37.5% with 1 pointer, and 75% for leaf nodes [S1].
*   **Pitfall:** Extremely easy to detect if the unused space is filled, especially with extensive use [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Does not change the represented geometry of the 3D scene [S1]. Extra data and extra free space are not traversed during data structure use [S1].
*   **Limitations:** Extremely easy to detect because analysis of the assumed number and size of nodes compared to the real size of the data structure reveals discrepancies [S1].
*   **When to use:** Not given in the sources.

## Background
The method originates from research on data hiding using domain-specific hierarchical data structures, specifically Sparse Voxel Directed Acyclic Graphs (SVDAG) for geometry representation of voxelized three-dimensional scenes [S1]. It was proposed as an alternative to modifying node masks or adding extra child pointers, leveraging the natural alignment requirements of the data structure [S1].

## Sources
[S1] ON DATA HIDING USING DOMAIN SPECIFIC HIERARCHICAL DATA STRUCTURE SVDAG FOR GEOMETRY REPRESENTATION OF VOXELIZED THREEDIMENSIONAL SCENES, https://doi.org/10.15546/aeei-2019-0027, fetched 2026-10-26
