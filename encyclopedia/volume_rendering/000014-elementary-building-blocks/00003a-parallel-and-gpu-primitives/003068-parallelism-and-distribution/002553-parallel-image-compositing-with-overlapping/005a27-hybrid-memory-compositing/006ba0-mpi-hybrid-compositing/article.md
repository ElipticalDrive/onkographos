# MPI-hybrid Compositing


## Overview
MPI-hybrid compositing is a parallel image compositing optimization that reduces communication overhead by aggregating fragments in memory shared by six threads before exchanging them between processing elements (PEs) [S1, S2]. It sets itself apart from pure MPI-only compositing by leveraging hybrid parallelism to perform more compositing during ray integration, thereby sending fewer and smaller messages [S1, S2].

## How it works
**Inputs and Outputs:**
* Input: A set of fragments generated during the raycasting phase, each associated with a specific PE and image region [S1, S2].
* Output: Composite color and opacity values for the final image pixels [G].

**Data Structures:**
* Fragment Buffer: Memory shared by six threads [S1, S2].
* Compositing PEs: A subset of the total processing elements dedicated to compositing tasks [S2].

**Steps:**
1. Aggregate fragments in memory shared by six threads [S1, S2].
2. Perform local compositing on aggregated blocks to reduce data volume [S1, S2].
3. Exchange aggregated fragment data between PEs using MPI Alltoallv [S2].
4. Composite received fragments to produce final pixel values [S1, S2].

**Formulas:**
Front-to-back compositing is applied to each fragment $f$ with color $c$ and opacity $\alpha$ against an accumulated color $C_{acc}$ and opacity $A_{acc}$:
$$C_{new} = C_{acc} + (1 - A_{acc}) \cdot c \cdot \alpha$$
$$A_{new} = A_{acc} + (1 - A_{acc}) \cdot \alpha$$
where $C_{acc}$ and $A_{acc}$ are initialized to $(0, 0)$ for each pixel [G].

**Parameters:**
* Thread Group Size: Six threads share memory for aggregation [S1, S2].
* Communication Primitive: MPI Alltoallv [S2].
* Compositor Count: At 216,000 cores, 4500 compositors were used for MPI-hybrid, compared to 6750 for MPI-only [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def mpi_hybrid_compositing(fragments, my_pe, compositing_pes):
    # Step 1: Aggregate fragments in memory shared by six threads
    aggregated_blocks = []
    for i in range(0, len(fragments), 6):
        aggregated_blocks.append(fragments[i:i+6])

    # Step 2: Local compositing on aggregated blocks
    composited_blocks = []
    for block in aggregated_blocks:
        composited_blocks.append(block)

    # Step 3: Exchange aggregated fragment data using MPI Alltoallv [S2]
    # The MPI library distributes blocks to target compositing PEs based on image_region ownership
    received_blocks = aggregated_blocks  # Conceptual exchange step

    # Step 4: Composite received fragments to produce final pixel values
    final_image = {}
    for block in received_blocks:
        for frag in block:
            pixel_id = frag.image_region
            if pixel_id not in final_image:
                # Initialize accumulators to zero to prevent zero-output bugs [G]
                final_image[pixel_id] = {'C': [0.0, 0.0, 0.0], 'A': 0.0}
            acc = final_image[pixel_id]
            alpha = frag.opacity
            c = frag.color
            # Front-to-back compositing [G]
            acc['C'] = [acc['C'][d] + (1.0 - acc['A']) * c[d] * alpha for d in range(3)]
            acc['A'] = acc['A'] + (1.0 - acc['A']) * alpha
    return final_image
```

**Edge Cases and Pitfalls:**
* Precision: Not given in the sources.
* Boundaries: Not given in the sources.
* Degenerate Input: Not given in the sources.

## Operating characteristics
**Time and Memory Complexity:**
* Communication Overhead: MPI-hybrid uses on average about 6× fewer messages than MPI-only during compositing [S1, S2].
* Data Volume: MPI-hybrid exchanges less fragment data because its larger data blocks allow for more compositing to take place during ray integration [S1, S2].

**Measured Performance:**
* Scale: 216,000 cores [S2].
* Compositing Time: 0.35s for MPI-hybrid (4500 compositors) vs. 1.06s for MPI-only (6750 compositors), a 67% reduction [S2].
* Raycasting Time: Roughly 0.2s for both implementations [S2].
* Total Render Time: 0.56s for MPI-hybrid vs. 1.25s for MPI-only, a 55% improvement [S2].
* Scaling: Performance gains improve at higher concurrency levels [S1, S2]. The advantage of MPI-hybrid over MPI-only becomes greater as the number of cores increases [S2].

**Strengths and Limitations:**
* Strengths: Reduced memory footprint, reduced MPI overhead, and reduced communication traffic [S2]. Particularly effective at high concurrency where fragment exchange is the most expensive operation [S2].
* Limitations: Relies on the implementation of the MPI Alltoallv call, which may vary across libraries [S2].

**When to Use:**
* Use MPI-hybrid compositing for large-scale distributed-memory supercomputers with multi-core CPUs, especially at high concurrency levels where communication overhead dominates [S1, S2].

**When Not to Use:**
* Not given in the sources.

## Background
**Origin:**
* The method was developed for hybrid parallelism on large, multi-core systems [S2].

**History and Development:**
* The study demonstrated that hybrid parallelism offers performance improvements and better resource utilization for raycasting volume rendering on large, distributed-memory supercomputers [S2].
* The findings align with previous work by Peterka et al. (2009b) on MPI implementations for IBM BG/P systems, suggesting similar optimizations in MPI libraries [S2].
* The approach is compatible with other compositing algorithms like "Radix-k" introduced by Peterka et al. (2009a) [S2].

**Where it is Used:**
* Large, distributed-memory supercomputers comprised of multi-core CPUs [S2].

## Sources
[S1] Hybrid Parallelism for Volume Rendering on Large, Multi-core Systems, https://digital.library.unt.edu/ark:/67531/metadc1014417/?q=scientific volume visualization, fetched 2026-10-28
[S2] Hybrid Parallelism for Volume Rendering on Large, Multi-core Systems, https://digital.library.unt.edu/ark:/67531/metadc1014428/?q=scientific volume visualization, fetched 2026-10-28
