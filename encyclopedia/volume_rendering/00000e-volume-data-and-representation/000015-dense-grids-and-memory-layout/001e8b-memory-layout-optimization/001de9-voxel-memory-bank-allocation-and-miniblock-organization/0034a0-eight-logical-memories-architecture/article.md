# Eight Logical Memories Architecture

Also called: VoluMem, Volume Memory Architecture

## Overview
The Eight Logical Memories Architecture is a memory system designed to deliver eight samples of any set (S, A, B, C) in parallel via address interleaving, pipelining, and DRAM Page Mode, supporting the high bandwidth requirements of volume rendering [S1]. It is a practical solution using eight logical memory banks taking advantage of shorter switching times between banks in modern SDRAMs [S2]. It builds on [Voxel Memory Bank Allocation and Miniblock Organization](1638-voxel-memory-bank-allocation-and-miniblock-organization.md) by optimizing the physical layout of SDRAM banks to minimize access latency for cubic neighborhoods [S2].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D volume dataset with coordinates $(X_i, Y_i, Z_i)$ and a ray traversal path requiring access to a $2 \times 2 \times 2$ neighborhood of voxels (8 samples) for trilinear interpolation and gradient calculation [S1].
*   **Output:** Eight parallel voxel values delivered from the memory subsystem [S1].

**Data Structures and Layout:**
The memory is organized into 8 independent logical memory banks [S1]. Each bank corresponds to a specific subset of the volume data [S1].
*   **Bank Assignment:** Samples are distributed among the 8 units based on the least significant bits of their coordinates:
    $$ (U_i, V_i, W_i) = (X_i, Y_i, Z_i) \pmod 8 $$
    where $(X_i, Y_i, Z_i)$ are the sample coordinates [S1]. This ensures that adjacent catchment areas in each direction have samples in different memory units, avoiding memory access conflicts [S1].
*   **Physical Mapping:** The architecture assumes SDRAMs with 4 internal banks each [S2]. To map the 8 logical banks to physical hardware:
    1.  Three logical banks are placed into the same SDRAM chip [S2].
    2.  The remaining five logical banks are distributed such that a second SDRAM provides four more banks for the remaining neighboring subcubes [S2].
    3.  Specifically, neighboring subcubes in the x, y, and z directions are placed into neighboring SDRAM banks [S2].
*   **Voxel Width:** Each voxel is 32 bits [S2]. This requires two 16-bit wide devices per logical memory [S2].
*   **Coordinate Precision:** Original samples have 9-bit unsigned integer coordinates [S1]. Resample locations have 9-bit integer and 8-bit fractional parts [S1].

**Algorithm Steps:**
1.  **Address Calculation:** For a given resample location $L = (L, M, N)$, calculate the reference point $P = (P, Q, R) = (\lfloor L \rfloor, \lfloor M \rfloor, \lfloor N \rfloor)$ [S1].
2.  **Bank Selection:** Determine the target logical bank for each of the 8 neighbors of $P$ using the modulo operation defined above [S1].
3.  **Precharge Command:** When a ray passes into the neighborhood of the eight banks, issue a precharge command across all eight banks simultaneously [S2].
4.  **Activate and Read:** Issue bank activate commands [S2]. Because of the simultaneous precharge, switching between banks takes as much time as a single bank activate command, rather than a precharge and activate sequence [S2].
5.  **Data Fetch:** Read the 8 voxels in parallel from the 8 logical banks [S1].

**Parameters:**
*   **Data Set Size:** Up to 512 samples per dimension [S1].
*   **Effective Bank Size:** The effective size of each individual bank is $16^3$ voxels [S2].
*   **Precharge Cube Size:** The size of the cube between precharge commands is $32^3$ voxels [S2].

**Pitfalls:**
*   **Precision:** Ensure coordinate calculations handle the 9-bit integer and 8-bit fractional parts correctly for resample locations [S1].
*   **Boundary Conditions:** The modulo-based distribution assumes a regular grid. Boundary checks must be implemented before memory access to prevent out-of-bounds reads [G].

## Subtopics

### Four DIMMs Architecture
A low-cost memory architecture using four Dual In-line Memory Modules (DIMMs) for a single PCI board solution [S2]. It replicates data to allow fetching eight voxels by storing two consecutive voxels instead of one, requiring only four addresses to be calculated (M0-M3 when z is even, M4-M7 when z is odd) [S2]. It uses SDRAMs with 4 internal banks (A-D) [S2]. The voxel neighborhood contained over all caches is reduced by 50% compared to the eight logical memory architecture, increasing bank activates and precharge commands, but this has hardly any impact on frame-rate due to relatively large page caches [S2]. The performance difference is always less than 1 frame per second [S2].

## Operating characteristics
*   **Bandwidth:** The system reaches a sustained bandwidth of about 750 MByte/s [S1].
*   **Performance:** The four DIMMs variant shows virtually no loss in performance compared to the eight logical memories (difference always less than 1 frame per second) [S2].
*   **Complexity:** The architecture reduces the number of physical modules required compared to a 64-memory design, improving practicality and implementability for a single PCI board solution [S2].
*   **Limitations:** The four DIMM variant has a reduced voxel neighborhood in caches (50% of the eight logical version), leading to more bank activates and precharge commands, though mitigated by page caches [S2].

## Background
The architecture was developed to support interactive, non-binary classification (semi-transparent display) and depth-cueing at frame rates of about 2.5Hz for $256^3$ data sets [S1]. It follows the work of Levoy and Drebin et al., who proposed shading and classification on acquired samples [S1]. The specific "Eight Logical Memories" design was presented as a practical solution using modern SDRAMs to achieve high bandwidth without the cost of 64 independent memory banks [S2].

## Sources
[S1] A scalable architecture for volume rendering, https://doi.org/10.1016/0097-8493(95)00044-5, fetched 2026-10-24
[S2] A low-cost memory architecture for PCI-based interactive ray casting, https://doi.org/10.1145/311534.311566, fetched 2026-10-27
