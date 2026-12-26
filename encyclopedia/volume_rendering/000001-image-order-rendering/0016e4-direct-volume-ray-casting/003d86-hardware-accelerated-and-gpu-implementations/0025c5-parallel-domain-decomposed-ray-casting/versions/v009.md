# Parallel Domain-Decomposed Ray Casting

Also called: Distributed Ray Casting, MPI Ray Casting, MPI-only Raycasting, P-Block Distributed Ray Casting, P-Block Partitioning

## Overview
Parallel Domain-Decomposed Ray Casting is a data-space subdivision technique that distributes a 3D volume dataset and the associated computational load across multiple processing units (engines or nodes) to render high-resolution datasets that exceed the memory capacity of a single machine [S1][S2, unofficial][S4, unofficial]. Unlike image-order rendering methods that partition the screen, this method partitions the volume into subvolumes (P-Blocks), allowing each engine to perform local ray tracing independently without inter-processor communication during the sampling phase [S2, unofficial][S4, unofficial]. The final image is constructed by compositing the resulting partial images (subimages) in a specific front-to-back order, leveraging the associativity of the Porter and Duff 'over' compositing operator [S1][S3, unofficial].

## How it works
The method operates in a distributed-memory environment (e.g., MPI clusters or custom hardware engines) [S1][S2, unofficial][S3, unofficial][S4, unofficial]. The core pipeline involves data preparation, distributed ray casting, and parallel compositing [S1][S3, unofficial].

### Inputs and Outputs
*   **Inputs**: A 3D scalar volume dataset $V$ of size $X \times Y \times Z$; a transfer function mapping scalar values to color $(R,G,B)$ and opacity $\alpha$; camera parameters (viewing vector, image plane resolution) [S1][S3, unofficial][S4, unofficial].
*   **Outputs**: A 2D composited image of resolution $W \times H$ [S1].

### Data Structures and Layouts

**1. Volume Data Partitioning (P-Blocks)**
The volume is divided into a 3D grid of $P_x \times P_y \times P_z$ subvolumes (P-Blocks) [S4, unofficial].
*   **Size**: Determined by hardware constraints, typically matching the DRAM page size. Example: $32 \times 32 \times 32$ samples [S1].
*   **Boundary Duplication**: To avoid communication during sampling, boundary layers between adjacent P-Blocks are duplicated. If the original volume is $512^3$ and P-Block size is $32$, the effective size reduces slightly (e.g., to $497^3$) due to overlapping boundary copies [S1].
*   **Distribution**: Data is distributed to engines according to a $Z \le Y \le X$ ordering to establish P-Block interleaving [S1].

**2. Ray Definition Packet (RDP)**
When a ray exits a P-Block, a communication packet is sent to the next engine [S1].
*   **Total Size**: 256 bits [S1].
*   **Fields**:
    *   Pixel address $U, V$: 24 bits (10.2 format) [S1].
    *   Accumulated color and opacity $RGB\alpha$: 72 bits (8.10 format) [S1].
    *   Next resample location: 57 bits (9.10 format) [S1].
    *   Increments: 33 bits (1.10 format) [S1].
    *   Distance to observer $A$: 10 bits [S1].
    *   Increase in distance $dA$: 12 bits (2.10 format) [S1].
    *   Normalized viewing vector $V$: 48 bits (1.15 format) [S1].

**3. Transfer Function Data**
*   **Opacity Data**: 2D array, 2 rows. Row 1: scalar positions; Row 2: opacity values. Dtype: `float32` [S4, unofficial].
*   **Color Data**: 2D array, 5 rows. Row 1: scalar positions; Rows 2-4: R, G, B values. Dtype: `float32` [S4, unofficial].

### Numbered Steps

1.  **Data Preparation**:
    *   Duplicate boundary layers of the volume data in X, Y, and Z directions to ensure every engine has the 26-neighborhood required for trilinear interpolation at P-Block boundaries [S1].
    *   Pseudo-code for X-boundary duplication (assuming $32 \times 32 \times 32$ blocks and a $512^3$ grid) [S1]:
        ```python
        # Boundary duplication for X-direction
        for x in range(511, 31, -1):
            for y in range(512):
                for z in range(512):
                    sample[x, y, z] = sample[x - (x // 32), y, z]
        ```
        Repeat the same loop structure for Y and Z directions [S1].

2.  **Distribution**:
    *   Rank 0 (or Host) loads the volume and transfer functions [S4, unofficial].
    *   The volume is split into chunks of size $(X_{total}/P_x, Y_{total}/P_y, Z_{total}/P_z)$ [S4, unofficial].
    *   Data and metadata are sent to each MPI rank (or engine) [S4, unofficial].

3.  **Local Ray Casting (Per Engine)**:
    *   Each engine receives its subvolume chunk [S4, unofficial].
    *   For each pixel $(u, v)$ in the image:
        *   Generate ray parameters (origin, direction) [G].
        *   Transform logical coordinates to machine coordinates: $L' = L + l_i$, $M' = M + m_i$, $N' = N + n_i$ [S1].
        *   Test for intersection with the subvolume's bounding box [S5].
        *   If intersected, integrate the ray:
            *   Sample data values at a fixed interval (e.g., step size 0.5) along the ray [S4, unofficial].
            *   Perform trilinear interpolation of the 8 surrounding voxels [S5].
            *   Apply transfer function to get color $C_i$ and opacity $\alpha_i$ [S5].
            *   Compositing: Update accumulated color $C'$ and opacity $\alpha'$ using front-to-back accumulation:
                $$
                C'_{i} = C'_{i-1} + (1 - \alpha'_{i-1}) \alpha_i C_i
                $$
                $$
                \alpha'_{i} = \alpha'_{i-1} + (1 - \alpha'_{i-1}) \alpha_i
                $$
            *   Check for Early Ray Termination (ERT) if $\alpha' > 0.95$ [G].
        *   If the ray exits the current P-Block before exiting the volume:
            *   Assemble the current accumulated state $(C', \alpha')$ and ray parameters into an RDP [S1].
            *   Send RDP to the engine holding the next subvolume [S1].
            *   Reset local accumulation and continue ray tracing from the entry point of the next P-Block using the RDP data [S1].
        *   If the ray exits the volume:
            *   Send the final $(C', \alpha')$ and pixel coordinates $(u, v)$ to the host/compositor [S1].

4.  **Parallel Compositing**:
    *   Determine the front-to-back ordering of subimages a priori based on the camera view and P-Block geometry [S3, unofficial].
    *   Collect partial images (subimages) from all engines [S3, unofficial].
    *   Composite the subimages in the determined order. Since the 'over' operator is associative ($a \text{ over } (b \text{ over } c) = (a \text{ over } b) \text{ over } c$), subimages can be merged in any order that respects the depth [S3, unofficial].
    *   On networked workstations, this often involves a hierarchical reduction or direct gathering to Rank 0, which saves the final image [S4, unofficial].

### Parameters
*   **P-Block Size**: $32 \times 32 \times 32$ samples (typical for DRAM page alignment) [S1].
*   **Step Size**: 0.5 (controls sampling density) [S4, unofficial].
*   **Process Grid**: $P_x, P_y, P_z$ (e.g., $2 \times 2 \times 2$) [S4, unofficial].
*   **ERT Threshold**: 0.95 [G].

### Edge Cases and Pitfalls
*   **Boundary Artifacts**: Resample locations falling between P-Blocks on different engines cause excessive communication if neighborhood collection is not handled. Solved by replicating boundary layers [S1].
*   **Load Imbalance**: Empty voxels or sparse data can cause load imbalance, reducing speedup [S3, unofficial].
*   **Communication Overhead**: In distributed systems, compositing communication can dominate total time (up to 97% on networked workstations) [S3, unofficial]. Compression can reduce this by 80% [S3, unofficial].
*   **High-Quality Mode**: Requires an enlarged neighborhood for gradient computation, reducing max data size. Proposed solution: Use High-Speed partitioning and apply High-Quality shading only within P-Blocks [S1].

## Subtopics

### [Parallel Volume Rendering with Local Ray Tracing and Parallel Compositing](7841-parallel-volume-rendering-with-local-ray-tracing-and-paralle.md)
This method is a parallel volume rendering algorithm that distributes both the volume data and the computational load across individual processing units to render high-resolution datasets that exceed the memory capacity of a single machine. It employs data-space subdivision, where the volume is partitioned into subvolumes assigned to different processors, which perform local ray tracing independently without inter-processor communication during the rendering phase. The final image is constructed by compositing the resulting subimages in a specific front-to-back order. Unlike image-space subdivision methods (e.g., [Image-order rendering](52-name.md)), this approach is designed for distributed-memory environments where data can be partitioned in memory. It builds on the associativity of the Porter and Duff 'over' compositing operator, allowing rays to be split into segments processed in parallel.

### Ray-Plane-based Traversal (Ma)
A parallel ray tracing method for tetrahedral data, distributing volume and rendering among processing nodes [S7]. Pre-processing partitions the volume so each processor handles a sub-volume [S2, unofficial]. All processors accumulate interpolated values along a ray independently [S7]. Contributions are sorted with respect to visibility order before composing the final image [S7]. Frame rate scales linearly with the number of processors [S7].

### Parallel Volume Ray Casting (PVR)
A parallel ray casting kernel that exploits imagespace, object-space, and time-space parallelism [S8, unofficial].

## Operating characteristics
*   **Time Complexity**: Not given in the sources.
*   **Memory Complexity**: Not given in the sources.
*   **Performance**:
    *   8-engine system: 20Hz peak for $256^3$ datasets [S1].
    *   64-engine system: 20fps peak for $512^3$ datasets [S1].
    *   Linear scaling achieved up to 216,000 cores for the raycasting phase with MPI-only [S5][S6].
    *   At lower concurrencies, MPI-hybrid outperforms MPI-only by up to 11% [S5]. At higher concurrencies, MPI-only outperforms MPI-hybrid by 10% due to decomposition geometry interactions [S6].
*   **Strengths**: Scalability to very large datasets; no global shared memory required; independent local processing reduces synchronization overhead during ray marching [S2, unofficial][S3, unofficial].
*   **Limitations**: Communication overhead during compositing can be significant on slow networks; load imbalance due to data sparsity or view-dependent density; boundary handling complexity [S1][S3, unofficial].

## Background
Originated in the mid-1990s as a solution to the memory and computational limits of single-processor volume rendering [S1][S2, unofficial][S3, unofficial]. Key papers include Manner et al. (1995) on scalable architectures [S1], Hansen and Krogh (1994) on data-distributed algorithms for the Connection Machine CM-5 [S3, unofficial], and various theses on distributed ray casting for Sun workstations [S2, unofficial]. It addresses the limitation identified by Upson (1988) that ray casting is difficult to parallelize due to global memory requirements, by demonstrating that object-space (data-space) subdivision allows parallelization without global shared memory [S2, unofficial]. Implemented on systems ranging from Sun SPARC workstations [S2, unofficial] to the Connection Machine CM-5 [S3, unofficial] and modern MPI clusters [S4, unofficial][S5].

## Sources
[S1] A scalable architecture for volume rendering, https://doi.org/10.1016/0097-8493(95)00044-5, fetched 2026-10-24
[S2] DTIC ADA248167: Distributed Ray Casting for High-Speed Volume Rendering, https://archive.org/details/DTIC_ADA248167, fetched 2026-10-26 (unofficial)
[S3] NASA Technical Reports Server (NTRS) 19940009248: A data distributed parallel algorithm for ray-traced volume rendering, https://archive.org/details/NASA_NTRS_Archive_19940009248, fetched 2026-10-26 (unofficial)
[S4] devangag558/parallel-3d-volume-rendering-mpi, https://github.com/devangag558/parallel-3d-volume-rendering-mpi, fetched 2026-10-27 (unofficial)
[S5] Hybrid Parallelism for Volume Rendering on Large, Multi-core Systems, https://digital.library.unt.edu/ark:/67531/metadc1014417/?q=scientific volume visualization, fetched 2026-10-28
[S6] Hybrid Parallelism for Volume Rendering on Large, Multi-core Systems, https://digital.library.unt.edu/ark:/67531/metadc1014428/?q=scientific volume visualization, fetched 2026-10-28
[S7] Interactive Volume Rendering with Ray Tracing, https://doi.org/10.2312/egst.20061055, fetched 2026-10-24
[S8] Overview of Volume Rendering - Stony Brook Computer Science, https://www3.cs.stonybrook.edu/~mueller/papers/volvisOverview.pdf, fetched 2026-10-27 (unofficial)
