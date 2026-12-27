# Sparse Octree Voxelization Performance

Also called: GPU Voxelization Performance, SVO Construction Performance

## Overview
This article documents the performance characteristics and implementation details of the Sparse Voxel Octree (SVO) construction method for GPU-based voxelization [S1, unofficial]. It addresses the problem of efficiently converting triangle meshes into a compact hierarchical voxel representation for real-time global illumination [S1, unofficial]. Unlike in-core CPU methods or grid-based GPU approaches, this method relies on GPU rasterization hardware to generate the SVO, with octree construction (specifically flagging nodes) identified as the primary performance bottleneck [S1, unofficial]. It is distinct from [Grid-Free Out-Of-Core GPU Voxelization](11494-grid-free-out-of-core-gpu-voxelization.md) by its reliance on preallocated buffers and specific atomic merging strategies for fragment consolidation [S1, unofficial].

## How it works
The method constructs an SVO from a list of voxels using GPU compute shaders, processing the voxel list level-by-level [Parent]. The core performance bottleneck lies in the octree construction phase, specifically the flagging of nodes [S1, unofficial].

**Inputs and Outputs:**
* **Input:** A list of triangle fragments (voxels) generated from rasterizing triangle meshes [S1, unofficial].
* **Output:** A Sparse Voxel Octree structure stored in global memory, typically using `RGBA32F` values for leaf nodes [S1, unofficial].

**Data Structures:**
* **Octree Buffer:** A preallocated buffer in global memory with a fixed size [S1, unofficial].
* **Voxel Values:** Stored as `RGBA32F` [S1, unofficial].

**Steps:**
1. **Fragment Generation:** Triangles are rasterized into a list of voxel fragments [S1, unofficial].
2. **Preallocation:** The octree buffer is allocated with a fixed size before processing begins [S1, unofficial].
3. **Flagging:** Nodes in the octree are flagged to indicate occupancy [S1, unofficial]. This is identified as the most time-consuming step [S1, unofficial].
4. **Octree Creation:** Internal nodes are allocated and linked based on the flags [Parent].
5. **Construction Initialization:** The structure is initialized for rendering or further processing [S1, unofficial].
6. **Atomic Fragment Merging:** Conflicting fragments at the same voxel location are merged using atomic operations [S1, unofficial].

**Parameters and Pitfalls:**
* **Preallocation:** The octree buffer requires preallocation with a fixed size [S1, unofficial]. This is a primary limitation, though it can be managed as a cache [S1, unofficial].
* **Resolution:** Maximum tested resolution is $512^3$ (9 octree levels) [S1, unofficial].
* **Atomic Contention:** Atomic fragment merging can impact performance if not optimized [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sparse_octree_voxelization_performance(triangles, max_resolution=512, use_atomic_merging=True):
    # 1. Fragment Generation: Rasterize triangles into voxel fragments
    # [G] Standard GPU rasterization step not detailed in sources
    fragment_list = []
    for tri in triangles:
        # [G] Rasterize triangle to voxel coordinates and RGBA32F attributes
        fragment_list.append({"position": (0, 0, 0), "rgba": (0.0, 0.0, 0.0, 0.0)})

    # 2. Preallocate octree buffer with fixed size
    # [S1, unofficial] The approach requires preallocating the octree buffer with a fixed size
    buffer_size = len(fragment_list) * 4
    octree_buffer = [None] * buffer_size

    # 3. Flagging: Mark occupied nodes in the octree hierarchy
    # [S1, unofficial] This is the most time-consuming step
    flags = [False] * buffer_size
    for frag in fragment_list:
        # [G] Set occupancy flags for nodes along the path to frag.position
        idx = hash(frag["position"]) % buffer_size
        flags[idx] = True

    # 4. Octree Creation: Allocate and link internal nodes based on flags
    # [Parent] Builds parent-child relationships
    octree = {"nodes": [None] * buffer_size, "flags": flags}
    for i, flag in enumerate(flags):
        if flag:
            octree["nodes"][i] = {"children": [None] * 8}

    # 5. Construction Initialization: Prepare structure for rendering
    # [S1, unofficial]
    # [G] Initialize metadata and pointers
    octree["metadata"] = {"resolution": max_resolution, "levels": 9}

    # 6. Atomic Fragment Merging: Consolidate conflicting fragments at the same voxel location
    # [S1, unofficial] Up to 80% faster on Kepler architecture
    merged_fragments = {}
    if use_atomic_merging:
        for frag in fragment_list:
            key = frag["position"]
            if key in merged_fragments:
                # [G] Use atomic operations to merge fragments sharing the same voxel coordinate
                merged_fragments[key]["rgba"] = tuple(a + b for a, b in zip(merged_fragments[key]["rgba"], frag["rgba"]))
            else:
                merged_fragments[key] = frag
    return octree
```

## Subtopics

### [Grid-Free Out-Of-Core GPU Voxelization](11494-grid-free-out-of-core-gpu-voxelization.md)
A variant that avoids preallocation by using triangle sorting and bottom-up SVO construction, enabling out-of-core processing. It differs by generating leaf voxels directly and building the SVO bottom-up in a single pass. Choose it when memory limits prevent fixed-size preallocation or when out-of-core processing is required.

## Operating characteristics
* **Time Complexity:** Dominated by the flagging step during octree construction [S1, unofficial].
* **Memory Complexity:** Requires preallocated buffer of fixed size [S1, unofficial].
* **Measured Performance:** On a Kepler-based NVIDIA GTX680 with $512^3$ resolution and `RGBA32F` values: Hand scene 3.04 ms total (with atomic merging), Dragon 12.98 ms, Sponza 15.44 ms [S1, unofficial]. Breakdown for Hand: Frag list 0.17 ms, Flag 0.89 ms, Octree Create 0.18 ms, Construction Init 0.35 ms, Write 0.35 ms, Mipmap 0.55 ms [S1, unofficial].
* **Hardware Scaling:** Performance is 30% to 58% faster on Kepler (GTX680) compared to Fermi (GTX480) [S1, unofficial]. Atomic fragment merging is up to 80% faster on Kepler [S1, unofficial].
* **Strengths:** Fast enough to update dynamic objects in real time, keeping update under 15% of frame time in global illumination applications [S1, unofficial].
* **Limitations:** Requires preallocation of octree buffer with fixed size [S1, unofficial].

## Background
This method was developed for use in voxel-based global illumination techniques, specifically for prevoxelizing static environments and updating dynamic objects in real time [S1, unofficial]. It builds on the [Sparse Voxel Octree (SVO) Builder](2617-sparse-voxel-octree-svo-builder.md) algorithm [Parent]. The performance data was presented in the context of OpenGL Insights on sparse voxelization [S1, unofficial].

## Sources
[S1] PDF K14190_text - Icare3D, https://icare3d.org/research/OpenGLInsights-SparseVoxelization.pdf, fetched 2026-10-29 (unofficial)
