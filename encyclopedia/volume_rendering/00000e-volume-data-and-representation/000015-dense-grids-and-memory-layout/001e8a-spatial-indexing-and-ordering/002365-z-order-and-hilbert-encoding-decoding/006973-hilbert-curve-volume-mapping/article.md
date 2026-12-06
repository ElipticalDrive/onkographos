# Hilbert Curve Volume Mapping

Also called: 3D space-filling curve mapping, Hilbert curve-based mapping, Hilbert-based volume embedding

## Overview
Hilbert Curve Volume Mapping is a technique to map 1D sequential data (such as similarity scores from genomic alignments) into a 3D volume grid using a space-filling Hilbert curve to maximize spatial coherence [S1, S2, unofficial]. Unlike naive scan-line traversal, which places distant 1D positions adjacent in 3D space (e.g., position 0 and 4096 in a $64^3$ grid), Hilbert mapping ensures that neighboring positions in the 1D sequence remain adjacent in 3D space, facilitating easier interpretation of data and visuals [S1, S2, unofficial]. It builds on [Z-Order and Hilbert Encoding/Decoding](3013-z-order-and-hilbert-encoding-decoding.md) by applying the encoding specifically to populate a volumetric dataset for rendering [G].

## How it works
**Inputs:**
- A 1D sequence of data values (e.g., similarity scores) of length $N$ [S1, S2, unofficial].
- Target volume dimensions $(D_x, D_y, D_z)$, typically forming a cube where $N = D_x \times D_y \times D_z$ [S2, unofficial].

**Outputs:**
- A 3D volume grid (voxel array) where each voxel $(x, y, z)$ contains the data value from the 1D sequence mapped to that position [S1, S2, unofficial].

**Data Structures:**
- **Volume Grid:** A 3D array of size $D_x \times D_y \times D_z$ [S2, unofficial]. The layout is determined by the Hilbert curve traversal order [S1, S2, unofficial].
- **Hilbert Curve State:** To map index $i$ to $(x, y, z)$, the algorithm requires the current position, orientation, and size of the sub-cube being traversed [G]. This is typically managed recursively or iteratively using bit manipulation or octant navigation logic as described by Max [15] [S1, S2, unofficial].

**Steps:**
1. **Generate/Traverse the 3D Hilbert Curve:** Construct the path of the Hilbert curve for the target volume dimensions (e.g., $64^3$) [S2, unofficial]. The curve visits every voxel exactly once [G].
2. **Map 1D Index to 3D Coordinates:** For each index $i$ in the 1D sequence ($0 \le i < N$), determine the corresponding 3D coordinates $(x, y, z)$ along the Hilbert curve using the encoding algorithm described by Max [15] [S1, S2, unofficial].
3. **Assign Data:** Assign the data value at sequence index $i$ to the voxel at coordinates $(x, y, z)$ [S2, unofficial].

**Pseudocode:**
The following pseudocode assumes a recursive implementation of the 3D Hilbert curve traversal to fill the volume [G]. It uses the standard recursive definition where a curve of order $n$ is composed of 8 sub-curves of order $n-1$ [G]. The dimension must be a power of 2 for standard recursive Hilbert curve definitions [G].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def hilbert_volume_map(data_1d, dim):
    """
    Maps 1D data into a 3D volume using a Hilbert curve.
    
    Args:
        data_1d: List of values of length dim^3.
        dim: Integer dimension of the cubic volume (e.g., 64).
        
    Returns:
        volume: 3D array of shape (dim, dim, dim).
    """
    # Initialize empty volume
    volume = [[[None for _ in range(dim)] for _ in range(dim)] for _ in range(dim)]
    
    # Map 1D index to 3D coordinates along the Hilbert curve [S2, unofficial].
    # The exact decoding algorithm is not given in the sources [G].
    for i, value in enumerate(data_1d):
        # x, y, z = decode_hilbert_3d(i, dim)  # Not given in the sources.
        pass  # Assign value to volume[x][y][z]
        
    return volume
```

**Parameters:**
- **Volume Dimensions:** Typically a cube, e.g., $64^3$ [S2, unofficial]. The dimension must be a power of 2 for standard recursive Hilbert curve definitions [G].
- **Data Length:** Must equal the number of voxels ($D^3$) [S2, unofficial].

**Edge Cases and Pitfalls:**
- **Naive Traversal:** Using scan-line traversal places distant 1D positions adjacent in 3D (e.g., position 0 and 4096 in a $64^3$ grid), making interpretation difficult [S1, S2, unofficial].
- **Precision:** The mapping relies on exact integer arithmetic for indices. Floating-point errors in coordinate calculation should be avoided [G].

## Subtopics

### [Octant-Based Navigation](20733-octant-based-navigation.md)
Octant-Based Navigation is an interactive exploration method for 3D volumes where data is mapped via a Hilbert curve, leveraging the curve's fractal self-similarity to organize the volume into an octree-like structure. It solves the problem of losing spatial orientation when navigating inherently 1D data (such as genomic sequences) embedded in 3D space by coupling volumetric zooming with 1D context bars. It differs from standard volume navigation by explicitly mapping the hierarchical subdivision of the 3D view to the linear sequence index, allowing users to zoom into specific octants while maintaining a clear view of their position within the global sequence.

## Operating characteristics
- **Strengths:** Maximizes spatial coherence, ensuring that neighboring data points in the 1D sequence are adjacent in 3D space, which aids in visual interpretation of features like conserved regions or specific mutations [S1, S2, unofficial].
- **Limitations:** Interpretation of data is difficult if naive scan-line traversal is used instead [S1, S2, unofficial]. Navigation in 3D can be disorienting without supplementary 1D context [S2, unofficial].
- **When to use:** When visualizing 1D sequential data (e.g., genomic alignments, time-series) in a 3D volume to leverage spatial coherence for feature detection [S1, S2, unofficial].
- **When not to use:** When the data does not have a strong 1D sequential structure or when spatial coherence is not a priority for the visualization task [G].
- **Time and Memory Complexity:** Not given in the sources.

## Background
- **Origin:** The method was developed for the volume visualization of multiple alignment of large genomic DNA sequences [S1, S2, unofficial].
- **History:** Work by Keim et al. [1995] and Voorhies [1991] showed that Hilbert curve-based mapping is among the most coherent space-filling curve approaches [S1, S2, unofficial]. Coherence is defined as the amount by which neighboring pixels (voxels) are at sequential positions on the curve [Wong et al. 2003] [S2, unofficial]. The specific mapping algorithm used is described by Max [1998] [S1, S2, unofficial].

## Sources
[S1] Volume visualization of multiple alignment of large genomicDNA, https://digital.library.unt.edu/ark:/67531/metadc887169/?q=multiresolution volume rendering, fetched 2026-10-28 (unofficial)
[S2] Volume visualization of multiple alignment of genomic DNA, https://digital.library.unt.edu/ark:/67531/metadc780327/?q=multiresolution volume rendering, fetched 2026-10-28 (unofficial)
