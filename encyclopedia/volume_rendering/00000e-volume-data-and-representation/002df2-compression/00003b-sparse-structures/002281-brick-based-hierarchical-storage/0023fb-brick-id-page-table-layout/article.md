# Brick ID Page Table Layout

Also called: Brick ID structure, Page Table Address Translation

## Overview
The Brick ID Page Table Layout maps virtual brick addresses to physical memory locations using a page table and cache mechanism [S1, unofficial]. It solves the problem of efficiently accessing large, sparse volume datasets by decoupling the logical brick grid from physical storage [S1, unofficial]. Unlike sibling methods such as Brick Maps which may use direct indexing or ExaBricks which rely on hierarchical brick pools, this method explicitly maintains a page table for address translation, supporting variants like uniform page tables, multi-level page tables, and spatial hashing [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Virtual address ($virtAddx$) within the volume space and brick size ($brickSize$) [S1, unofficial].
*   **Output:** Physical address ($physAddx$) of the brick data in GPU memory [S1, unofficial].

**Data Structures:**
The core structure is the page table, which maps virtual brick indices to physical brick IDs [S1, unofficial].
*   **Page Table Entry:** Contains a physical address field ($physAddx$) [S1, unofficial].
*   **Brick ID Structure:** In multi-channel implementations, brick IDs are stored as unsigned 32-bit integers [S2]. The layout allocates 24 bits for the spatial offset (8 bits each for x, y, and z coordinates relative to the origin) and uses the remaining bits for a Page Table ID [S2].
*   **Page Table ID:** Uniquely identifies one of $(m \times k) \le 256$ page tables, where $m$ is the number of channels and $k$ is the number of resolution levels representable on the GPU [S2].

**Algorithm:**
1.  Calculate the virtual brick index by dividing the virtual address by the brick size: $index = virtAddx / brickSize$ [S1, unofficial].
2.  Retrieve the page table entry: $pt\_entry = pageTable[index]$ [S1, unofficial].
3.  Calculate the offset within the brick: $offset = virtAddx \% brickSize$ [S1, unofficial].
4.  Compute the physical address: $physAddx = pt\_entry.physAddx + offset$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def translate_address(virt_addx, brick_size, page_table):
    """
    Translates a virtual brick address to a physical address using the Brick ID Page Table Layout.
    
    Args:
        virt_addx (int): The virtual address in the volume space.
        brick_size (int): The size of a single brick in bytes or voxels.
        page_table (list): A list of page table entries, where each entry contains a physical address field.
        
    Returns:
        int: The calculated physical address.
    """
    brick_index = virt_addx // brick_size
    pt_entry = page_table[brick_index]
    offset = virt_addx % brick_size
    phys_addx = pt_entry.phys_addx + offset
    return phys_addx
```

**Parameters and Edge Cases:**
*   **Brick Size:** Chosen by the user at initialization time [S2].
*   **Channels ($m$) and Levels ($k$):** The product $m \times k$ must be $\le 256$ to fit within the Page Table ID bits [S2].
*   **Precision:** The 24-bit spatial offset limits the addressable volume to $2^{24}$ units per axis per page table [S2].
*   **Residency:** Residency is managed by a structure such as a residency octree, which tracks which bricks are mapped [S2]. If a brick is not resident, the page table entry indicates this, requiring a load operation before translation can succeed [G].

## Subtopics

### Patch Metadata Layout
A variant used in terrain rendering contexts where patch metadata is stored in main memory at runtime [S3]. Each patch stores 40 bytes of metadata including: 1) xy coordinates of its first triangle, 2) offset into the compressed bitstream, 3) a single quantization parameter, 4) object-space error term, and 5) bounding sphere data [S3]. This layout supports on-the-fly decompression and view-dependent mesh generation using a binary tree indexing scheme [S3].

## Operating characteristics
*   **Complexity:** Not given in the sources.
*   **Memory:** The page table size depends on the virtual volume dimensions and brick size. Each brick ID consumes 32 bits [S2].
*   **Performance:** Not given in the sources.
*   **Limitations:** The fixed 24-bit spatial offset limits the maximum volume dimensions per page table [S2].
*   **Usage:** Not given in the sources.

## Background
The Brick ID Page Table Layout originates from architectures for GPU-based large-scale scientific visualization, specifically leveraging sparse texture features in APIs like Vulkan and CUDA [S1, unofficial]. It is part of a broader family of sparse memory management techniques including sparse partially-resident images and unified memory with on-demand page migration [S1, unofficial]. The specific multi-channel page table hierarchy with 32-bit brick IDs was detailed in research on scalable web-based volume rendering using a Residency Octree [S2].

## Sources
[S1] GPU-Based Large-Scale Scientific Visualization, https://johanna-b.github.io/LargeSciVis2018/slides/LargeScaleVisualization_Architectures.pdf, fetched 2026-10-29 (unofficial)
[S2] Residency Octree: A Hybrid Approach for Scalable Web ..., https://pmc.ncbi.nlm.nih.gov/articles/PMC10840607/, fetched 2026-10-29
[S3] On-the-fly decompression and rendering of multiresolution terrain, https://doi.org/10.1145/1730804.1730815, fetched 2026-11-01
