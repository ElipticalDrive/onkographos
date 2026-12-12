# Voxel Data Structure Layout

Also called: Array2, Array2<T>, Structure Field Alignment, Voxel Field Ordering, vtkShearWarpVoxelData

## Overview
Voxel Data Structure Layout defines the memory layout and payload for a single voxel element in dense grid-based volume rendering and voxel engines [S1, unofficial][S2, S3]. It solves the problem of storing per-voxel attributes such as density, normals, and gradient magnitudes [S2, S3]. It differs from sibling structures like [Voxel Data Layout](4076-voxel-data-layout.md) (which focuses on array indexing) and [Paged Block Array](12102-paged-block-array.md) (which manages chunk allocation) by defining the actual payload content and memory footprint of a single voxel element [S1, unofficial][S2].

## How it works
**Inputs and Outputs:**
The method takes a set of required voxel attributes (e.g., scalar value, normal vector, gradient magnitude) and produces a contiguous memory structure (struct/class) that packs these attributes into a single voxel element [S2, S3]. The output is a definition of the struct fields, their types, and their ordering, which is then instantiated for every voxel in the dense grid [S1, unofficial][S3].

**Data Structures:**
The core data structure is a C-style struct or a template class that encapsulates the voxel payload [S2, S3]. The layout is determined by the specific rendering algorithm's requirements and hardware alignment constraints [S2].

**Numbered Steps:**
1.  **Identify Required Attributes:** Determine which fields are necessary for the rendering pipeline. Common fields include `Value` (or `Scalar`) for the primary volumetric data, `EncodedNormal` for precomputed surface normals, and `GradientMagnitude` for classification or boundary detection [S2, S3].
2.  **Select Data Types:** Choose appropriate integer or floating-point types for each attribute based on precision requirements and memory budget. Examples include `unsigned char` (8-bit) for scalar or gradient magnitude, `unsigned short` (16-bit) for encoded normals, and a template parameter `T` for the primary value [S2, S3].
3.  **Order Fields for Alignment and Performance:** Arrange fields to satisfy machine alignment restrictions, such as aligning 16-bit quantities to 2-byte boundaries and 32-bit quantities to 4-byte boundaries, to prevent compiler-inserted padding [S2]. Place fields required for the fast rendering path (e.g., shading) first, followed by fields used only for classification, allowing the renderer to access only the necessary subset of the voxel data and improving cache performance [S2].
4.  **Verify Layout:** Use `sizeof()` to verify the total size of the voxel structure matches expectations and that no unexpected padding exists [S2].
5.  **Instantiate and Access:** Create instances of the struct for each voxel in the dense grid. Access elements using 1D indexing based on the parent [Voxel Buffer Memory Layout and Loop Optimization](1598-voxel-buffer-memory-layout-and-loop-optimization.md) method, typically row-major (x is innermost) [S1, unofficial].

**Formulas:**
*   **1D Index Mapping:** For a 2D slice or planar view of the voxel data with dimensions $ni$ (width) and $nj$ (height), the element at coordinates $(i, j)$ maps to the 1D index:
    $$ index = i + ni \times j $$
    [S1, unofficial]
*   **Total Voxel Size:** The size of a single voxel in bytes is given by:
    $$ Size_{voxel} = \sum sizeof(Type_k) + Padding $$
    Where padding is inserted by the compiler to satisfy alignment requirements [S2].

**Parameters:**
*   **Field Types:** `unsigned char` (8-bit), `unsigned short` (16-bit), `float` (32-bit), `double` (64-bit), or template parameter `T` [S2, S3].
*   **Dimensions ($ni, nj$):** The width and height of the voxel grid or slice. Must be non-negative ($ni \ge 0, nj \ge 0$) [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Alignment Padding:** Failure to order fields correctly results in wasted memory due to compiler-inserted padding [S2].
*   **Bounds Checking:** Accessing voxel coordinates $(i, j)$ outside the valid range $[0, ni)$ or $[0, nj)$ triggers assertion failures [S1, unofficial].
*   **Cache Misses:** Storing all voxel data (including lower-layer data) in a single contiguous array causes cache misses when only frequently accessed data (e.g., top-layer voxels) is needed [S7, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Array2:
    """2D array wrapper matching VTK Array2<T> layout [S1, unofficial]."""
    def __init__(self, ni: int, nj: int, data: list = None):
        assert ni >= 0 and nj >= 0, "Dimensions must be non-negative"
        self.ni = ni
        self.nj = nj
        self.a = data if data is not None else [None] * (ni * nj)

    def resize(self, ni: int, nj: int):
        """Updates ni and nj and resizes the underlying array a to ni_*nj_ [S1, unofficial]."""
        assert ni >= 0 and nj >= 0
        self.ni = ni
        self.nj = nj
        self.a = [None] * (ni * nj)

    def clear(self):
        """Empties a and sets ni and nj to 0 [S1, unofficial]."""
        self.a = []
        self.ni = 0
        self.nj = 0

    def swap(self, other: 'Array2'):
        """Exchanges ni, nj, and a with another Array2 instance [S1, unofficial]."""
        self.ni, other.ni = other.ni, self.ni
        self.nj, other.nj = other.nj, self.nj
        self.a, other.a = other.a, self.a

    def __getitem__(self, index: tuple):
        """Element access operator with bounds checking via assert [S1, unofficial]."""
        i, j = index
        assert 0 <= i < self.ni, f"i out of bounds: {i} not in [0, {self.ni})"
        assert 0 <= j < self.nj, f"j out of bounds: {j} not in [0, {self.nj})"
        return self.a[i + self.ni * j]

    def __setitem__(self, index: tuple, value):
        i, j = index
        assert 0 <= i < self.ni, f"i out of bounds: {i} not in [0, {self.ni})"
        assert 0 <= j < self.nj, f"j out of bounds: {j} not in [0, {self.nj})"
        self.a[i + self.ni * j] = value

class vtkShearWarpVoxelData:
    """Voxel struct template for Shear-Warp rendering [S3].
    Fields: Value (T), EncodedNormal (unsigned short), GradientMagnitude (unsigned char).
    Ordered to satisfy alignment and shading priority [S2, S3]."""
    def __init__(self, value, encoded_normal: int, gradient_magnitude: int):
        self.Value = value
        self.EncodedNormal = encoded_normal
        self.GradientMagnitude = gradient_magnitude
```

## Subtopics

### [Voxel Data Structure](3982-voxel-data-structure.md)
Defines the memory layout and payload for a single voxel element. It differs from [Voxel Data Layout](4076-voxel-data-layout.md) (array indexing) and [Paged Block Array](12102-paged-block-array.md) (chunk allocation) by defining the actual payload content and memory footprint. Choose when per-voxel attribute packing is required.

### [Voxel Data Layout](4076-voxel-data-layout.md)
Defines the fundamental memory organization for dense voxel grids, mapping 3D spatial coordinates to a linear array or multi-dimensional tensor. It serves as the base layer for [Voxel Material Packing](4907-voxel-material-packing.md) and [Voxel Representation with Gaussian Lobes](4128-voxel-representation-with-gaussian-lobes.md) [G]. Choose for direct coordinate-to-memory mapping.

### [Voxel Data Planar De-interleaving](6794-voxel-data-planar-de-interleaving.md)
Converts an Array of Structures (AoS) layout into a Structure of Arrays (SoA) planar format to optimize global memory access patterns on GPUs and reduce storage overhead. Choose when GPU memory bandwidth is a bottleneck and AoS layout causes inefficient memory transactions.

### [Paged Block Array](12102-paged-block-array.md)
A dynamic array implementation that stores elements in fixed-size blocks (pages) to optimize memory allocation and cache locality. Choose when dynamic allocation and memory fragmentation are concerns.

### [Voxel Memory Layout & Stride Calculation](13519-voxel-memory-layout-stride-calculation.md)
Defines the mapping between 3D voxel coordinates and their linear offset in a contiguous memory buffer, establishing a row-major storage order where the $i$-coordinate varies fastest. Choose for efficient random access to volume data.

### [RenderList Data Structure](19560-renderlist-data-structure.md)
A secondary data structure used to store only preprocessed, relevant voxels, enabling efficient rendering and space leaping without relying on regular grid neighborhood assumptions. Choose when rendering volumes with intermixed clusters of relevant and irrelevant voxels.

### [Scion Layout Language](22862-scion-layout-language.md)
A declarative domain-specific language that decouples the logical definition of algebraic data types (ADTs) from their physical memory representation. Choose when independent optimization of storage and algorithms is required.

### SerializedArray Binary Layout
The binary layout for SerializedArray structures, including name, dtype, shape, and data [S4, unofficial].
**Layout:**
*   8 bytes: `uint64` name_size [S4, unofficial].
*   N bytes: `char` name (N = name_size) [S4, unofficial].
*   4 bytes: `uint32` dtype [S4, unofficial].
*   8 bytes: `uint64` shape_dim_count [S4, unofficial].
*   M*8 bytes: `uint64` shape dimensions (M = shape_dim_count) [S4, unofficial].
*   8 bytes: `uint64` data_byte_count [S4, unofficial].
*   K bytes: `uint8` data (K = data_byte_count) [S4, unofficial].

### Buffer View Linkage
The `voxelVolume.primitives.bufferView` field holds an integer index pointing into a separate `bufferViews` array [S5, unofficial]. Each entry in `bufferViews` contains an index into a `buffers` array, which ultimately stores the raw voxel data bytes [S5, unofficial].

### Hash Table Entry Memory Layout
**Parameters:**
*   Word size: 4 Byte [S6].
*   Morton code bits: 30 for non-adaptive, 60 for adaptive [S6].
*   Max particles per GPU: < 32M, allowing 25 bits for cell begin [S6].
**Layout:**
*   **Simulation Data Structure Entry:** 25-bit integer for cell begin, 6-bit integer for cell length, 1-bit indicator for embedded entry [S6]. Total 32 bits (4 Bytes) [S6]. Length 63 indicates lookup in separate list [S6].
*   **Rendering Data Structure Entry:** 2-bit case indicator, 30-bit Morton code (non-adaptive) or 60-bit (adaptive) [S6]. Stored in single 4B entry using union [S6].
*   **Rendering Hash Entry:** 25-bit integer for begin, 5-bit integer for length [S6]. Limits cells per hash entry to 32 [S6].

### Voxel Tile Data Packing
A data layout optimization for voxel maps to minimize memory latency by separating frequently accessed top-layer data from less frequently accessed lower-layer data [S7, unofficial].
**Layout:**
*   Top-layer tile data: Array of 32x32 bytes [S7, unofficial]. Each byte is packed as: 5 bits for height, 2 bits for top-most color, 1 bit for top-most shading [S7, unofficial].
**Pitfall:**
*   Accessing voxels below the top layer is less frequent [S7, unofficial]. Storing all voxel data in the main tile array causes cache misses when only the top layer is needed [S7, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
*   **Memory:** Not given in the sources.
*   **Time:** Access time is $O(1)$ for random access given the 1D index mapping [S1, unofficial]. Cache performance depends on field ordering and data locality [S2][S7, unofficial].

**Measured Performance:**
*   Not given in the sources.

**Scaling:**
*   Not given in the sources.

**Strengths and Limitations:**
*   **Strengths:** Simple implementation, efficient random access, cache-friendly if fields are ordered correctly [S2].
*   **Limitations:** Fixed memory footprint per voxel, potential for padding waste if not aligned properly [S2], cache misses if irrelevant data is accessed [S7, unofficial].

**When to Use:**
*   Use when per-voxel attributes are required and the rendering algorithm benefits from contiguous memory access [S2].
*   Use when alignment constraints are critical for performance [S2].

**When Not to Use:**
*   Use [Voxel Data Planar De-interleaving](6794-voxel-data-planar-de-interleaving.md) when GPU memory bandwidth is a bottleneck and AoS layout causes inefficient memory transactions [S1, unofficial].
*   Use [Paged Block Array](12102-paged-block-array.md) when dynamic allocation and memory fragmentation are concerns [S1, unofficial].

## Background
**Origin:**
The `vtkShearWarpVoxelData` struct template defines the layout for Shear-Warp rendering [S3]. VolPack specifies field ordering for alignment and shading priority [S2]. SPH simulations use 4-byte word-aligned hash table entries with bit-packed Morton codes [S6]. Game engines separate top-layer tile data to reduce cache misses [S7, unofficial].

**History and Development:**
Not given in the sources.

**Where it is Used:**
*   Volume rendering (Shear-Warp, ray casting) [S2, S3].
*   Smoothed Particle Hydrodynamics (SPH) simulations [S6].
*   Sparse voxel formats [S4, S5, unofficial].

## Sources
[S1] czq142857/NMC, https://github.com/czq142857/NMC, fetched 2026-10-26 (unofficial)
[S2] VolPack User's Guide, http://www-graphics.stanford.edu/software/volpack/vp_userguide.html, fetched 2026-10-28
[S3] vtkShearWarpVoxelData, https://davis.lbl.gov/Manuals/VTK-4.5/structvtkShearWarpVoxelData.html, fetched 2026-10-29
[S4] hectorpiteau/sparse-voxels, https://github.com/hectorpiteau/sparse-voxels, fetched 2026-10-24 (unofficial)
[S5] Voxel data format, https://github.com/enkisoftware/OpenVoxelFileFormat/issues/4, fetched 2026-10-27 (unofficial)
[S6] Multi‐Level Memory Structures for Simulating and Rendering Smoothed Particle Hydrodynamics, https://doi.org/10.1111/cgf.14090, fetched 2026-10-28
[S7] Building yet another 3D engine -- a devlog, of sorts - Playdate Developer Forum, https://devforum.play.date/t/building-yet-another-3d-engine-a-devlog-of-sorts/19197, fetched 2026-10-29 (unofficial)
