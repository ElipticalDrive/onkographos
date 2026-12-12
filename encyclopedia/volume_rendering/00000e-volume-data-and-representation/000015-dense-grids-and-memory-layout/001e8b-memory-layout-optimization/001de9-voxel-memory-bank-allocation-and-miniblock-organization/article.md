# Voxel Memory Bank Allocation and Miniblock Organization

Also called: Miniblock Reordering for SDRAM, Voxel Memory Layout, Voxel Memory Organization (Miniblocks and Skewing)

## Overview
Voxel Memory Bank Allocation and Miniblock Organization is a hardware-level memory layout strategy for dense volume grids that ensures burst-mode access and avoids memory bank conflicts in SDRAM-based volume rendering systems [S1, unofficial]. It solves the problem of memory contention and cache thrashing by organizing voxels into $2 \times 2 \times 2$ miniblocks, distributing these blocks across multiple memory modules, and skewing them within modules to guarantee that adjacent voxels required for trilinear interpolation reside in distinct memory banks [S1, unofficial]. Unlike [Skewed Memory Organization for Conflict-Free Ray Access](2351-skewed-memory-organization-for-conflict-free-ray-access.md) which focuses on conflict-free ray access, this method specifically targets SDRAM burst capabilities and bank-level parallelism [S1, unofficial]. It builds on [Memory Layout Optimization](1798-memory-layout-optimization.md) by providing the concrete addressing logic and data structures for SDRAM interfaces [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Arbitrary volume data in host memory with dimensions $D_u \times D_v \times D_w$ [S1, unofficial].
*   **Output:** Voxel data organized in Voxel Memory, ready for burst readout by rendering pipelines [S1, unofficial].

**Data Structures:**
1.  **Voxel Memory:** A physical memory array composed of 4 memory modules (banks of SDRAM chips) [S1, unofficial].
2.  **Miniblock:** A $2 \times 2 \times 2$ array of voxels stored linearly in a single memory module at consecutive memory addresses [S1, unofficial].
3.  **Slice Buffer:** On-chip buffer storing three slices of voxels to support z-gradient computation via central differences [S1, unofficial].

**Layout and Addressing:**
Voxels with coordinates $(u, v, w)$ are mapped to miniblock coordinates $(u_m, v_m, w_m)$ using integer division:
$$
u_m = u \div 2, \quad v_m = v \div 2, \quad w_m = w \div 2
$$
The memory module index $M$ and memory bank index $B$ within that module are calculated as:
$$
M = (u_m + v_m + w_m) \bmod 4
$$
$$
B = ((u_m \div 4) + (v_m \div 4) + (w_m \div 4)) \bmod 4
$$
where $\div$ denotes integer division and $\bmod$ denotes the modulus operator [S1, unofficial].

**Parameters:**
*   **Volume Dimensions:** The Voxel Memory must be allocated such that all dimensions of the volume object appear to be multiples of 32 voxels ($2 \times 4 \times 4 = 32$) to ensure miniblocks are properly aligned for optimum SDRAM performance [S1, unofficial].
*   **SDRAM Banks:** 64-megabit SDRAMs have four internal memory banks [S1, unofficial].
*   **Slice Buffer Depth:** Three slices worth of data must be stored in the slice buffers [S1, unofficial].

**Algorithm Steps:**
1.  **Allocation:** Store arbitrary volumes in Voxel Memory with dimensions padded to multiples of 32 voxels. During rendering, the data is automatically cropped to its original size [S1, unofficial].
2.  **Miniblock Formation:** Group voxels into $2 \times 2 \times 2$ miniblocks. Store each miniblock linearly in consecutive addresses within a single memory module [S1, unofficial].
3.  **Module Distribution:** Distribute miniblocks across the 4 memory modules such that groups of four adjacent miniblocks in any direction are stored in separate modules. This is achieved by the module index formula above [S1, unofficial].
4.  **Bank Skewing:** Within each memory module, skew miniblocks so that adjacent miniblocks never fall into the same memory bank of an SDRAM chip. This is achieved by the bank index formula above, ensuring that $4 \times 4 \times 4$ cubes of miniblocks are skewed across the four memory banks [S1, unofficial].
5.  **Readout and Reordering:** Read two slices of voxels at a time from Voxel Memory [S1, unofficial]. Voxels in a miniblock are read out in the same order (sequential) to exploit SDRAM burst capabilities [S1, unofficial]. Apply simple miniblock reorder logic in each memory interface to rearrange miniblocks based on the current view direction. This ensures voxel positions correspond to canonical positions for trilinear interpolation [S1, unofficial].
6.  **De-skewing:** The four miniblocks output by the Voxel Memory controllers are de-skewed and potentially re-shuffled by a global de-skewing network. This ensures the left-most voxel along the x-axis flows down the leftmost pipeline and adjacent voxels in x flow down in neighboring pipelines [S1, unofficial].
7.  **Buffering:** Write the de-skewed miniblocks into the voxel slice buffers of the four rendering pipelines [S1, unofficial].
8.  **Processing:** With two slices of miniblocks read and written to the slice buffers, all necessary data exists to compute interpolated samples and gradients [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def calculate_miniblock_address(u, v, w):
    u_m = u // 2
    v_m = v // 2
    w_m = w // 2
    module_idx = (u_m + v_m + w_m) % 4
    bank_idx = ((u_m // 4) + (v_m // 4) + (w_m // 4)) % 4
    return module_idx, bank_idx

def allocate_volume(host_volume, dims_u, dims_v, dims_w):
    padded_u = ((dims_u + 31) // 32) * 32
    padded_v = ((dims_v + 31) // 32) * 32
    padded_w = ((dims_w + 31) // 32) * 32
    # 4 memory modules, each containing 4 SDRAM banks
    voxel_memory = [[] for _ in range(4)]
    for u in range(dims_u):
        for v in range(dims_v):
            for w in range(dims_w):
                u_m, v_m, w_m = u // 2, v // 2, w // 2
                module_idx = (u_m + v_m + w_m) % 4
                bank_idx = ((u_m // 4) + (v_m // 4) + (w_m // 4)) % 4
                # Linear address within the module for the miniblock
                miniblock_addr = (u_m * 16 + v_m * 4 + w_m) * 8
                # Offset within the 2x2x2 miniblock
                offset = (u % 2) + (v % 2) * 2 + (w % 2) * 4
                target_addr = miniblock_addr + offset
                # Ensure list is large enough
                if len(voxel_memory[module_idx]) <= target_addr:
                    voxel_memory[module_idx].extend([None] * (target_addr - len(voxel_memory[module_idx]) + 1))
                voxel_memory[module_idx][target_addr] = host_volume[u, v, w]
    return voxel_memory

def read_miniblock_for_pipeline(voxel_memory, module_idx, miniblock_coords, view_direction):
    # Read 8 voxels sequentially from SDRAM (burst mode)
    voxels = voxel_memory[module_idx][miniblock_coords * 8 : miniblock_coords * 8 + 8]
    # Reorder based on view direction to match canonical interpolation order.
    # The exact permutation depends on the chosen view direction and is handled by hardware logic [S1, unofficial].
    # Not given in the sources.
    return voxels
```

## Subtopics

### [Skewed Memory Organization for Conflict-Free Ray Access](2351-skewed-memory-organization-for-conflict-free-ray-access.md)
Skewed memory organization is a hardware-level memory layout strategy for dense volume grids that guarantees conflict-free, simultaneous access to a full ray (beam) of voxels in a single memory cycle. It solves the memory bank contention problem inherent in parallel volume rendering by distributing voxels such that any viewing direction accesses exactly one voxel from each memory module. Unlike [Cubic Addressing Scheme](7285-cubic-addressing-scheme.md) which may rely on complex addressing logic or [Eight Logical Memories Architecture](7287-eight-logical-memories-architecture.md) which duplicates memory, skewed organization uses a linear modular mapping to ensure that adjacent voxels along a ray reside in adjacent or distinct memory banks, enabling high-bandwidth parallel fetch.

### [Cubic Addressing Scheme](7285-cubic-addressing-scheme.md)
The Cubic Addressing Scheme is a memory layout optimization for dense volume grids that groups voxels into $s^3$ sub-cubes to align with SDRAM row access patterns. It solves the problem of cache thrashing during ray casting by ensuring that the eight voxels required for a single trilinear interpolation are often stored contiguously or in the same cache line, reducing memory latency. Unlike traditional linear addressing where every eighth voxel along an axis may trigger a cache miss, cubic addressing achieves an 87.5% cache hit ratio for rays aligned with the principal axes by refreshing the cache only once per sub-cube traversal.

### [Eight Logical Memories Architecture](7287-eight-logical-memories-architecture.md)
The Eight Logical Memories Architecture is a memory system designed to deliver eight samples of any set (S, A, B, C) in parallel via address interleaving, pipelining, and DRAM Page Mode, supporting the high bandwidth requirements of volume rendering. It is a practical solution using eight logical memory banks taking advantage of shorter switching times between banks in modern SDRAMs. It builds on [Voxel Memory Bank Allocation and Miniblock Organization](1638-voxel-memory-bank-allocation-and-miniblock-organization.md) by optimizing the physical layout of SDRAM banks to minimize access latency for cubic neighborhoods.

### [Interleaved Data Distribution](7660-interleaved-data-distribution.md)
Interleaved Data Distribution is a memory layout strategy for shared-memory MIMD architectures that distributes pages of a voxel array in round-robin fashion among local processor memories. It solves the problem of memory hot spotting, where multiple processors simultaneously access the same memory bank during ray tracing, by ensuring that adjacent voxels are stored in different local memories.

### [Dual-Port Memory & Synchronization Architecture](11730-dual-port-memory-synchronization-architecture.md)
The Dual-Port Memory & Synchronization Architecture is a hardware interface method for 3-D volumetric displays that transforms 2D image points into 3D voxels by synchronizing memory readout with the physical position of a moving display surface (helix or piston). It differs from sibling methods like [Skewed Memory Organization](2351-skewed-memory-organization-for-conflict-free-ray-access.md) or [Cubic Addressing Scheme](7285-cubic-addressing-scheme.md) by relying on external mechanical synchronization signals rather than static memory layout tricks to resolve spatial mapping, allowing direct memory mapping for high-speed host writes.

### [Double-buffered Voxel Storage and Routing](16753-double-buffered-voxel-storage-and-routing.md)
This method manages volumetric data for continuous display by dividing DDR SDRAM into color-specific (Red, Green, Blue) double buffers, allowing simultaneous scanning of an active buffer and modification of an inactive one. It distinguishes itself from sibling methods like [Skewed Memory Organization](2351-skewed-memory-organization-for-conflict-free-ray-access.md) by prioritizing logical compositing operations (AND, OR, XOR) via hardware-accelerated read-modify-write paths in voxel routers, rather than solely focusing on spatial conflict avoidance.

### [Intelligent Memory Module (IMM) Architecture](22522-intelligent-memory-module-imm-architecture.md)
The Intelligent Memory Module (IMM) architecture is a hardware memory layout for volume rendering accelerators that maximizes DRAM Page Mode utilization for sequential ray traversal. It organizes voxel data into 32×64×32 subvolumes called P-blocks mapped to single DRAM pages, ensuring contiguous ray samples reside in the same page to avoid access conflicts.

### [Cube-4 Memory Access Patterns](22609-cube-4-memory-access-patterns.md)
Cube-4 Memory Access Patterns describe the memory stride characteristics of the Cube-4 skewed memory organization used in volume rendering hardware. The method maps 3D voxel data to parallel memory modules to maximize bandwidth, but introduces view-dependent access strides that can exceed DRAM page sizes.

### Sixty Four Memories Architecture
An ideal solution using 64 independently accessible SDRAMs to achieve conflict-free memory access without pipeline stalls [S2]. It ensures no access penalty while crossing a page boundary by placing $2 \times 2$ Neighborhoods across the page boundary in four of the other 12 SDRAMs not currently accessed [S2]. It precharges and activates SDRAMs 4-15 while accessing SDRAMs 1-4, so new voxels are available within the next clock cycle when crossing the page boundary [S2]. This architecture reaches the optimum of 10 ns access time and a 100% cache hit ratio [S2]. However, it requires the calculation and distribution of 64 independent addresses, which is expensive to build and exceeds the board space budget for a PCI-Card [S2].

### Balanced Bank Allocation for Feature Cache
A storage strategy for feature vectors that maps vertex IDs to Feature SRAM (FSRAM) banks to equalize storage distribution and maintain uniform depth across banks, resolving imbalanced distribution issues [S3]. Feature vectors for an entire fine voxel are stored collectively instead of separately for each micro voxel, reducing the number of feature vectors needing storage per fine voxel from 512 to 125 [S3]. Features are stored in eight FSRAMs based on vertex IDs (0-7), using direct spatial indices as addresses [S3]. Direct mapping of vertex IDs to FSRAM IDs results in non-uniform depth of FSRAM due to imbalanced distribution of feature vectors across vertex types within a fine voxel, increasing placement and routing difficulty [S3].

## Operating characteristics
*   **Time Complexity:** Memory access is $O(1)$ per miniblock read, with constant-time skewing/reordering logic [S1, unofficial].
*   **Memory Complexity:** Requires padding volume dimensions to multiples of 32 voxels [S1, unofficial].
*   **Performance:** Enables burst rates of 4 $\times$ 133 million voxels per second (532 million voxels/sec) on VolumePro hardware with four 133 MHz memory interfaces, provided voxels are organized appropriately [S1, unofficial].
*   **Strengths:** Eliminates memory bank conflicts for adjacent voxels; maximizes SDRAM burst efficiency; supports parallel rendering pipelines [S1, unofficial].
*   **Limitations:** Requires specific hardware support (miniblock reorder logic, de-skewing network) [S1, unofficial]; limited to volumes with dimensions that can be padded to multiples of 32; supervolumes (larger than 256 voxels per edge) require software partitioning and edge duplication [S1, unofficial].
*   **When to use:** When rendering dense volumes on hardware with SDRAM-based memory interfaces and multiple parallel rendering pipelines [S1, unofficial].
*   **When not to use:** When hardware does not support the required de-skewing network or miniblock reordering logic; when memory bandwidth is not the bottleneck [S1, unofficial].

## Background
The method was introduced in the VolumePro real-time ray-casting system [S1, unofficial]. The system supported initial offsets of the base plane at sub-pixel accuracy and was used with VLI software for supersampled image blending [S1, unofficial]. The memory organization was designed to handle volumes up to 128 million 8-bit voxels or 64 million 12-bit voxels [S1, unofficial]. The system could only render volume data sets with a maximum of 256 voxels on each edge due to limited on-chip buffer size, requiring supervolume partitioning for larger datasets [S1, unofficial]. The vg500 ASIC contained the necessary hardware for miniblock arrangement and skewing [S1, unofficial].

## Sources
[S1] The VolumePro Real-Time Ray-Casting System, https://www.merl.com/publications/docs/TR99-19.pdf, fetched 2026-10-26 (unofficial)
[S2] A low-cost memory architecture for PCI-based interactive ray casting, https://doi.org/10.1145/311534.311566, fetched 2026-10-27
[S3] An Energy-Efficient Edge Coprocessor for Neural Rendering With Explicit Data Reuse Strategies, https://doi.org/10.1109/tvlsi.2025.3641653, fetched 2026-10-26
