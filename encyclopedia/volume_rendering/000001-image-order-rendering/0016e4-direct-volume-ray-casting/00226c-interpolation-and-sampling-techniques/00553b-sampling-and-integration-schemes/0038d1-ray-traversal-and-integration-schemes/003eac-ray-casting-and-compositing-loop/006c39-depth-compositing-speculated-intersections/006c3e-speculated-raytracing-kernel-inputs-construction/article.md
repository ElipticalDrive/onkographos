# Speculated Raytracing Kernel Inputs Construction
Also called: Build Speculated Raytracing Kernel Inputs

## Overview
This method constructs the input buffers for the raytracing kernel when speculation is enabled [S1]. It addresses the issue that ray IDs are repeated $N_{Spec}$ times in the active ray ID buffer $I_{RAct}$, making the ray ID alone insufficient as a unique identifier for a ray-block intersection [S1]. It differs from the non-speculative construction by introducing an offset buffer $O_{Spec}$ to assign a unique index to each ray-block intersection [S1].

## How it works
**Inputs:**
- $M_{RAct}$: Buffer marking active ray-block intersections, produced during the compaction of active ray IDs [S1].
- $I_{RAct}$: Active ray ID buffer, containing ray IDs repeated $N_{Spec}$ times [S1].
- `block_ids`: Parallel array of block IDs corresponding to each entry in $I_{RAct}$ [G].

**Outputs:**
- $O_{Spec}$: Offset buffer assigning a unique index to each ray-block intersection [S1].
- $I_{BVis}$: List of visible block IDs [S1].
- $N_{BRays}$: Number of rays to process for each visible block [S1].
- $O_{BRays}$: Offsets into the ray ID buffer for each visible block [S1].

**Data Structures:**
- $O_{Spec}$: An integer buffer matching the size of the compacted $I_{RAct}$, storing unique indices for each active ray-block intersection [S1].
- $I_{RAct}$: Array of ray IDs, compacted to active entries and sorted by block ID [S1].

**Steps:**
1. **Scan $M_{RAct}$ to produce $O_{Spec}$:** Iterate through the buffer $M_{RAct}$ which marks active ray-block intersections [S1]. Assign a unique sequential index to each active intersection [S1].
2. **Compact and Sort $O_{Spec}$:** Compact $O_{Spec}$ to retain only entries corresponding to active ray-block intersections [S1]. Sort these entries by block ID to ensure alignment with the sorted order of $I_{RAct}$ [S1].
3. **Produce Block Metadata:** Generate the list of visible block IDs ($I_{BVis}$), the count of rays per block ($N_{BRays}$), and the starting offsets for each block's rays ($O_{BRays}$) using the same logic as the non-speculative case [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def build_speculated_kernel_inputs(M_RAct, I_RAct, block_ids):
    # Step 1: Scan M_RAct to produce unique indices
    O_Spec = []
    unique_index = 0
    compacted_block_ids = []
    for i in range(len(M_RAct)):
        if M_RAct[i]:
            O_Spec.append(unique_index)
            compacted_block_ids.append(block_ids[i])
            unique_index += 1

    # Step 2: Compact and Sort O_Spec by block ID
    indexed_pairs = list(zip(O_Spec, compacted_block_ids))
    indexed_pairs.sort(key=lambda x: x[1])
    O_Spec_sorted = [idx for idx, _ in indexed_pairs]
    sorted_block_ids = [bid for _, bid in indexed_pairs]

    # Step 3: Produce block metadata (I_BVis, N_BRays, O_BRays)
    I_BVis = []
    N_BRays = []
    O_BRays = []
    current_block = None
    count = 0
    offset = 0
    for bid in sorted_block_ids:
        if bid != current_block:
            if current_block is not None:
                I_BVis.append(current_block)
                N_BRays.append(count)
                O_BRays.append(offset)
            current_block = bid
            count = 0
        count += 1
        offset += 1
    if current_block is not None:
        I_BVis.append(current_block)
        N_BRays.append(count)
        O_BRays.append(offset)

    return O_Spec_sorted, I_BVis, N_BRays, O_BRays
```

**Edge Cases and Pitfalls:**
- **Precision:** Not given in the sources.
- **Boundaries:** Not given in the sources.
- **Degenerate Input:** Not given in the sources. [S1]

## Subtopics

### Speculated Raytracing Kernel Outputs
This variant modifies the raytracing kernel to output intersection results to a new RGBZ buffer instead of directly to the framebuffer [S1]. This allows multiple intersections per ray to be stored for later depth compositing [S1]. The kernel writes color and depth values for intersections at offsets given in $O_{Spec}$ for the ray-block intersection [S1].

## Operating characteristics
**Time and Memory Complexity:**
- Not given in the sources.
- Memory overhead includes the additional $O_{Spec}$ buffer, which has the same size as the active portion of $I_{RAct}$ [S1].

**Measured Performance:**
- Not given in the sources.

**Strengths and Limitations:**
- **Strengths:** Enables handling of multiple intersections per ray, which is necessary for accurate isosurface visualization in massive volumes where a ray may intersect the same isosurface in multiple blocks [S1].
- **Limitations:** Requires additional memory for $O_{Spec}$ and a subsequent depth compositing step to resolve the multiple intersections [S1].

**When to Use:**
- Use when visualizing isosurfaces in massive volumes where rays may intersect the same surface in multiple blocks, and memory constraints prevent storing all intersections in the framebuffer directly [S1].

## Background
This method is part of a speculative progressive raycasting pipeline for memory-constrained isosurface visualization of massive volumes [S1]. It was introduced in the context of browser-based visualization of 1TB volumes [S1]. The approach allows for efficient handling of large datasets by deferring the final pixel color determination to a compositing step, thereby reducing memory bandwidth pressure during the raytracing phase [S1].

## Sources
[S1] Speculative Progressive Raycasting for Memory Constrained Isosurface Visualization of Massive Volumes, https://doi.org/10.48550/arxiv.2309.10212, fetched 2026-10-26
