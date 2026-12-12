# Parallel Bitwise Density Computation

Also called: Bit-counting via bitwise operations, In-place z-density and xy-sum

## Overview
Parallel Bitwise Density Computation is a GPU-based technique for computing voxel density (the number of filled voxels in a column) using parallel bitwise operations on integer textures, thereby avoiding expensive texture lookups for bit counting [S1, unofficial]. It sets itself apart from sibling methods like Kernel Density Estimation [9516-kernel-density-estimation-for-volume-reconstruction.md] and Bardett Cone Filter Voxelization [23045-bardett-cone-filter-voxelization.md] by operating directly on binary slicemaps via arithmetic bit manipulation rather than convolution or geometric filtering [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A binary slicemap representing a volume slice, where each voxel is 1 bit (filled or empty) [S1, unofficial].
*   **Output:** A density map where each voxel stores the count of filled voxels in its column [S1, unofficial].

**Data Structures:**
The method operates on integer textures. Intermediate results are packed into specific bit widths to allow parallel summation:
*   **z-density map:** Each voxel stores 2 bits, encoding the pairwise sum of neighboring voxels along the z-axis [S1, unofficial].
*   **density map:** Each voxel stores 4 bits (or more, depending on grid depth), encoding the sum of four neighboring z-density values in the xy-plane [S1, unofficial].

**Steps:**

1.  **Compute Intermediate z-density Map:**
    Perform an in-place operation on the binary slicemap columns [S1, unofficial]. For a column $c$, compute the pairwise sum of neighboring voxels [S1, unofficial]. This step also performs downsampling [S1, unofficial]. The operation is defined as:
    $$ (c \& I_{1010\dots}) + ((c \& I_{01010\dots}) \gg 1) $$
    Here, $\&$ denotes bitwise AND, and $I_{abc\dots}$ is an integer with bitmask $abc\dots$ [S1, unofficial]. The succeeding zero bit (introduced by the mask) after every copied bit ensures that the summation does not pollute the solution [S1, unofficial]. The result is stored with 2 bits per voxel [S1, unofficial].

2.  **Sum Voxels in the xy-plane:**
    Combine four neighboring voxels from the z-density map [S1, unofficial]. Since each voxel now has 2 bits, their sum requires 4 bits of storage, preventing an in-place operation [S1, unofficial]. To benefit from parallel execution, calculate the sums of even and odd voxels separately [S1, unofficial]:
    $$ ESum := \sum_{i=0}^3 (c_i \& I_{0011\ 0011\dots}) \gg 2 $$
    $$ OSum := \sum_{i=0}^3 c_i \& I_{1100\ 1100\dots} $$
    Here, $i$ iterates over the four neighbors in the xy-plane [S1, unofficial]. The masks recover the right bit pairs and assure that each is followed by two zero bits, which are needed to assure a correct summation [S1, unofficial].

3.  **Store Results:**
    Store the resulting integers $ESum$ and $OSum$ in the density map [S1, unofficial]. The voxels alternate along the z-direction between values in $ESum$ and $OSum$ [S1, unofficial].

4.  **Reordering (Optional):**
    The splitting in Step 2 leads to a result ordered as $0,2/1,3$ rather than $0,1/2,3$ [S1, unofficial]. For normal derivation, this is not problematic, but for other applications, reordering can be done in a parallelized process [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def parallel_bitwise_density(column_bits, neighbor_columns):
    """
    Computes density for a single voxel column using parallel bitwise operations.
    Simulates the GPU integer texture approach described in the sources.
    Assumes LSB (bit 0) corresponds to the bottom voxel in the column [G].
    
    Args:
        column_bits: int, binary column packed into an integer.
        neighbor_columns: list of 4 ints, the z-density values of the 4 xy-neighbors.
                          Each z-density value is already packed with 2-bit sums.
    Returns:
        esum: int, sum of even-indexed neighbor z-densities.
        osum: int, sum of odd-indexed neighbor z-densities.
    """
    # Step 1: Compute z-density (pairwise sums along z)
    # Masks for 1010... and 0101... patterns
    mask_odd = int('10101010101010101010101010101010', 2)  # I_1010...
    mask_even = int('01010101010101010101010101010101', 2) # I_0101...
    
    # Pairwise sum: (c & I_1010...) + ((c & I_0101...) >> 1)
    # Each pair of bits now holds the sum of two original bits (0, 1, or 2)
    z_density = (column_bits & mask_odd) + ((column_bits & mask_even) >> 1)
    
    # Step 2: Sum in xy-plane (ESum and OSum)
    # Masks for 0011 0011... and 1100 1100...
    mask_esum = int('00110011001100110011001100110011', 2) # I_0011 0011...
    mask_osum = int('11001100110011001100110011001100', 2) # I_1100 1100...
    
    # ESum: shift right by 2 to align pairs, then sum across 4 neighbors
    esum = sum((c & mask_esum) >> 2 for c in neighbor_columns)
    # OSum: mask directly across 4 neighbors
    osum = sum(c & mask_osum for c in neighbor_columns)
    
    # Step 3: Results are stored alternating along z in the density map
    return esum, osum
```

**Parameters:**
*   **Bitmask Integers ($I_{mask}$):** Defined by repeating bit patterns (e.g., $1010\dots$, $00110011\dots$) that match the integer width of the texture format [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** The method relies on sufficient bit width to avoid overflow during summation. The source specifies 2 bits for z-density and 4 bits for the final density sum of 4 neighbors [S1, unofficial].
*   **Boundaries:** The in-place operation in Step 1 requires careful handling of column boundaries. Not given in the sources.
*   **Ordering:** The splitting in Step 2 results in an alternating order ($0,2/1,3$) rather than sequential ($0,1/2,3$). This may require reordering for applications that expect sequential data [S1, unofficial].
*   **Implementation Variants:** DX9 implementations use lookup textures (256x2 RGBA) to encode steps, whereas DX10 implementations use arithmetic bitwise operations [S1, unofficial].

## Subtopics

### Histogram-based Voxel Counting
Determines the volume of an object by counting all 1-voxels using histogramming hardware [S2]. It performs a histogramming operation to generate a table of 256 entries, where each entry is the number of pixels having that entry's pixel-value [S2]. Each 8-bit pixel-value represents 8 voxels, and the number of one bits equals the number of 1-voxels [S2]. Each histogram entry is multiplied by the number of 1-bits of the corresponding table index (bin), and all 256 terms are summed to get the total number of 1-bits in the frame buffer, which equals the total number of 1-voxels in the binary voxel model [S2]. This method is suitable for hardware with dedicated histogramming units [S2].

## Operating characteristics
*   **Time Complexity:** The bitwise operations are performed in parallel on the GPU, offering significant speedup over texture lookups [S1, unofficial].
*   **Memory Complexity:** Requires storage for the binary slicemap, the intermediate z-density map, and the final density map. The z-density map uses 2 bits per voxel, and the density map uses 4 bits per voxel [S1, unofficial].
*   **Measured Performance:** On a GeForce 6 with a DX9 implementation using lookup textures, the method achieved frame rates exceeding 200 Hz for models with 60,000 triangles [S1, unofficial].
*   **Strengths:** Avoids expensive texture lookups for bit counting; efficient parallel execution [S1, unofficial].
*   **Limitations:** The result ordering ($0,2/1,3$) may require additional processing for some applications [S1, unofficial]. DX9 implementation relies on lookup textures, which may be less flexible than arithmetic operations [S1, unofficial].

## Background
The method is used in single-pass GPU solid voxelization for real-time applications, particularly for translucency effects and CSG operations [S1, unofficial]. It addresses the inefficiency of bit counting with textures by leveraging parallel GPU arithmetic for simultaneous bit counting and downsampling [S1, unofficial].

## Sources
[S1] PDF Single-Pass GPU Solid Voxelization for Real-Time Applications, https://wo1fsea.github.io/files/About_NavMesh/P3_Single-Pass_GPU_Solid_Voxelization_for_Real-Time_Applications.pdf, fetched 2026-10-29 (unofficial)
[S2] Hardware Support for the Display and Manipulation of Binary Voxel Models, https://doi.org/10.2312/eggh/eggh88/103-117, fetched 2026-10-26
