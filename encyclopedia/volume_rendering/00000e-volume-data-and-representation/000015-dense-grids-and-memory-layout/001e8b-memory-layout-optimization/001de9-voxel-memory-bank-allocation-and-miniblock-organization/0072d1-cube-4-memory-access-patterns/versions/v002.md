# Cube-4 Memory Access Patterns

Also called: Cube-4 Skewed Memory

## Overview
Cube-4 Memory Access Patterns describe the memory stride characteristics of the Cube-4 skewed memory organization used in volume rendering hardware [S1, unofficial]. The method maps 3D voxel data to parallel memory modules to maximize bandwidth, but introduces view-dependent access strides that can exceed DRAM page sizes [S1, unofficial].

## How it works
**Inputs:**
- $N$: The side length of the cubic dataset ($N^3$ voxels) [S1, unofficial].
- $C$: The number of memory modules [S1, unofficial].
- View direction: Defined by the normal vector relative to the dataset axes (X, Y, or Z) [S1, unofficial].

**Outputs:**
- Memory access stride for successive voxels in the rendering path [S1, unofficial].

**Data Structures:**
The memory is organized into $C$ modules [S1, unofficial]. Voxels are assigned to modules based on the Cube-4 skewed addressing scheme [S1, unofficial]. The specific addressing formula is not detailed in the provided sources, but the resulting access patterns are defined by the view direction [S1, unofficial].

**Steps and Formulas:**
1. Determine the view normal direction relative to the dataset axes [S1, unofficial].
2. Calculate the memory access stride $S$ based on the view direction [S1, unofficial]:
   - If the view normal is parallel to the **Z axis**: $S = 1$ [S1, unofficial].
   - If the view normal is parallel to the **X axis**: $S = N/C$ [S1, unofficial].
   - If the view normal is parallel to the **Y axis**: $S = N^2/C$ [S1, unofficial].
3. **Access Pattern Details:**
   - **X-axis view (YZ face):** Successive voxels in successive partial beams parallel to the Y axis require a stride of $N/C$ [S1, unofficial]. There is an anomaly in this stride at the beginning of each beam [S1, unofficial].
   - **Y-axis view (ZX face):** Successive voxels of successive partial beams require a stride of $N^2/C$ [S1, unofficial]. There is an anomaly at the beginning of each beam [S1, unofficial].
   - **Z-axis view:** Stride is 1, allowing contiguous access [S1, unofficial].

**Edge Cases and Pitfalls:**
- **DRAM Page Mode Failure:** For X-axis and Y-axis views, the strides $N/C$ and $N^2/C$ often exceed common DRAM page sizes [S1, unofficial]. This precludes the use of fast page (column) mode access, reducing performance to random (row) access levels [S1, unofficial].
- **Anomaly at Beam Start:** The stride anomaly at the beginning of each partial beam limits the benefit of fast page mode, even for smaller strides [S1, unofficial].
- **View Dependence:** The system must handle the worst-case stride (typically Y-axis view) to maintain consistent performance targets, as performance varies significantly with view direction [S1, unofficial].

## Subtopics

### Cube-4 Light
An improvement to the Cube-4 algorithm that allows perspective projections. It introduces view-dependent filtering artifacts [S2, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
- The memory system must deliver a sustained bandwidth of 1 Gbyte/sec independent of view direction to meet performance targets [S1, unofficial].
- The memory capacity required is 32 Mbytes for the described implementation [S1, unofficial].

**Measured Performance:**
- The view-dependent strides exceeding DRAM page sizes reduce achievable memory performance to random access levels for non-Z-axis views [S1, unofficial].
- The system design is forced to handle the worst-case view direction (Y-axis) to ensure consistent performance [S1, unofficial].

**Strengths and Limitations:**
- **Limitations:** View-dependent performance degradation due to DRAM page mode incompatibility for X and Y axis views. The stride anomalies at beam beginnings further reduce efficiency [S1, unofficial].

**When to Use/Not Use:**
- Use when Z-axis aligned views are dominant or when the hardware can tolerate random access penalties for other views [S1, unofficial].
- Not suitable when consistent high performance across all view directions is required without hardware-specific optimizations to mitigate page mode failures [S1, unofficial].

## Background
The Cube-4 memory access patterns were described in the context of the EM-Cube architecture, an architecture for low-cost real-time volume rendering. The work was published in 1997. The architecture was designed to meet specific performance targets for VLSI implementation, requiring high sustained bandwidth [S1, unofficial].

## Sources
[S1] EM-Cube: An Architecture for Low-Cost Real-Time Volume Rendering The Harvard community has made this article openly available..., https://vcg.seas.harvard.edu/publications/19970101-em-cube-an-architecture-for-low-cost-real-time-volume-rendering/paper, fetched 2026-10-29 (unofficial)
[S2] Real-Time Volume Rendering, https://cfcs.pku.edu.cn/baoquan/docs/20180622110335231616.pdf, fetched 2026-10-30 (unofficial)
