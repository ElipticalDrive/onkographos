# Binary Greedy Meshing with Packed Quads

Also called: BGM, Binary Greedy Mesher, Binary Greedy Meshing, Binary Greedy Plane, Binary Greedy Voxel Meshing, Greedy Cubic

## Overview
Binary Greedy Meshing (BGM) is a surface extraction method that generates maximal axis-aligned quads from a binary voxel volume by treating voxel slices as packed bitmasks and using bitwise operations to find and merge adjacent solid faces [S1, unofficial][S2, unofficial][S3, unofficial]. Unlike traditional greedy meshing which iterates over individual cells, BGM operates on packed integer rows, allowing it to skip empty space and expand rectangles in constant time per bit [S2, unofficial]. It builds on [Greedy face merging](8935-greedy-face-merging.md) but replaces the 2D mask scanning with bitwise arithmetic, significantly reducing clock cycles and memory bandwidth [S2, unofficial].

## How it works
BGM processes the voxel volume in two main phases: face culling to generate binary masks, and greedy expansion using bitwise operations. The algorithm typically operates on chunks of fixed size, commonly $16 \times 16 \times 16$ [S2, unofficial] or $32 \times 32 \times 32$ [S3, unofficial].

### Inputs and Outputs
- **Input**: A voxel volume $V$ of dimensions $D_x \times D_y \times D_z$, a boundary policy, and an optional merge key function. Each voxel has a material ID and a solid/empty status.
- **Output**: A list of quads, where each quad is defined by its origin $(x, y, z)$, normal direction $n \in \{0, \dots, 5\}$, width $w$, and height $h$.

### Data Structures
1. **Axis Columns (`axisCols`)**: A buffer storing the voxel presence for each axis. For a chunk of size $N$ with padding $P = N+2$, this buffer has size $P^2 \times 4 \times 3$ bytes [S2, unofficial]. It contains three $P \times P$ grids of 32-bit integers, one for each principal axis (X, Y, Z). Each bit in the integer represents a voxel position along the axis [S2, unofficial].
2. **Face Masks (`colFaceMasks`)**: A buffer storing exposed faces. Size $P^2 \times 4 \times 3 \times 2$ bytes [S2, unofficial]. For each axis, there are two masks per row (e.g., UP/DOWN, RIGHT/LEFT, BACK/FORWARD), corresponding to the two directions along that axis. Each mask is a $P \times P$ grid of 32-bit integers [S2, unofficial].
3. **Binary Planes (`data`)**: A hash table or nested array structure mapping `(axis, blockType, y)` to a binary plane buffer of size $N \times N \times 2$ bytes (16-bit integers per row for $N=16$) [S2, unofficial]. This stores the visible faces for a specific material type and slice [S2, unofficial].
4. **VoxelQuadEncoding**: An 8-byte (64-bit) packed record for instanced rendering [S3, unofficial].
    - **Geometry Word (32 bits)**: 28 bits used. $x, y, z$ coordinates (5 bits each, biased), width-1 and height-1 (5 bits each, biased), face direction (3 bits), 4 reserved bits [S3, unofficial].
    - **Material Word (32 bits)**: 8 bits used for material ID, aligned to 8-byte stride [S3, unofficial].

### Steps

1. **Build Axis Columns**:
   Iterate over all voxels $(x, y, z)$ in the chunk. For each solid voxel, set the corresponding bit in the `axisCols` buffer for the X, Y, and Z axes [S2, unofficial].
   - X-axis column index: $(x + z \cdot P) \cdot 4$
   - Y-axis column index: $(z + y \cdot P + P^2) \cdot 4$
   - Z-axis column index: $(x + y \cdot P + P^2 \cdot 2) \cdot 4$
   The bit position corresponds to the remaining coordinate [S2, unofficial].

2. **Cull Faces**:
   For each axis $a \in \{0, 1, 2\}$ and each row $i$ in the $P \times P$ grid:
   - Read the 32-bit column `col` from `axisCols` [S2, unofficial].
   - Compute the **UP/RIGHT/BACK** mask: $M_{up} = col \ \& \ \sim(col \ll 1)$ [S2, unofficial]. This identifies bits where a solid voxel is followed by an empty one in the positive direction [S2, unofficial].
   - Compute the **DOWN/LEFT/FORWARD** mask: $M_{down} = col \ \& \ \sim(col \gg 1)$ [S2, unofficial]. This identifies bits where a solid voxel is preceded by an empty one in the negative direction [S2, unofficial].
   - Write $M_{up}$ and $M_{down}$ to `colFaceMasks` [S2, unofficial].
   - Clear the edge bits (bit $N$) to avoid neighbor chunk interference [S1, unofficial][S2, unofficial].

3. **Generate Binary Planes**:
   For each axis $a \in \{0, \dots, 5\}$ (representing the 6 face directions), for each block type $b$, and for each slice $y$ (or $z$ depending on axis):
   - Read the face mask column `col` from `colFaceMasks` [S2, unofficial].
   - While `col` is not zero:
     - Find the least significant bit position $y$ using `trailing_zeros(col)` [S2, unofficial].
     - Clear the bit: `col = col & (col - 1)` [S2, unofficial].
     - Determine the voxel position $(x, z)$ based on the axis mapping $(0,1 \to x,y,z; 2,3 \to y,z,x; else \to x,z,y)$ [S2, unofficial].
     - If Ambient Occlusion (AO) is supported, compute a 9-bit AO index from the 3x3 neighborhood and combine it with the block type to form a key `p_index` [S1, unofficial].
     - Set the bit at position $x$ in the binary plane buffer for this key and slice [S1, unofficial][S2, unofficial].

4. **Greedy Mesh Binary Plane**:
   For each binary plane buffer (16-bit integers per row for $N=16$):
   - Iterate through each row $r$ from $0$ to $N-1$ [S2, unofficial].
   - Initialize $y = 0$ [S2, unofficial].
   - While $y < N$:
     - **Skip Air**: Calculate `airHeight` = `trailing_zeros(rowBits >> y)`. Update $y \leftarrow y + \text{airHeight}$ [S1, unofficial][S2, unofficial].
     - If $y \ge N$, break [S2, unofficial].
     - **Find Height**: Calculate `flippedRow` = $\sim(\text{rowBits} \gg y) \ \& \ 0xFFFF$. Calculate $h$ = `trailing_zeros(flippedRow)` [S2, unofficial].
     - **Create Mask**: $h\_as\_mask = (1 \ll h) - 1$. $mask = h\_as\_mask \ll y$ [S1, unofficial].
     - **Expand Width**: Initialize $w = 1$ [S1, unofficial].
       - While $r + w < N$:
         - Read `nextRowNum` from the buffer at $r + w$ [S2, unofficial].
         - Check if the bits in `nextRowNum` from $y$ to $y+h-1$ match $h\_as\_mask$: `nextRow = (nextRowNum >> y) & h_as_mask` [S2, unofficial].
         - If `nextRow != h_as_mask`, break [S2, unofficial].
         - Clear the used bits in `nextRowNum`: `newNextRowData = nextRowNum & ~mask` [S2, unofficial].
         - Write `newNextRowData` back to the buffer [S2, unofficial].
         - Increment $w$ [S1, unofficial].
     - **Emit Quad**: Add a quad with origin $(r, y)$, width $w$, height $h$ to the result list [S2, unofficial].
     - Update $y \leftarrow y + h$ [S2, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def binary_greedy_meshing(volume, dims, boundary_policy="air", merge_key=None):
    """
    volume: function (x, y, z) -> material_id
    dims: tuple (Dx, Dy, Dz)
    boundary_policy: "air" or "solid"
    merge_key: function (material_id, x, y, z) -> int. Default: identity.
    """
    if merge_key is None:
        merge_key = lambda m, x, y, z: m

    quads = []
    N = dims[0]
    P = N + 2
    
    # 1. Build Axis Columns
    axis_cols = [[[0] * P for _ in range(P)] for _ in range(3)]
    for z in range(dims[2]):
        for y in range(dims[1]):
            for x in range(dims[0]):
                if volume(x, y, z) is not None:
                    axis_cols[0][x][z] |= (1 << y)
                    axis_cols[1][z][y] |= (1 << x)
                    axis_cols[2][x][y] |= (1 << z)

    # 2. Cull Faces
    col_face_masks = [[[0] * P for _ in range(P)] for _ in range(6)]
    for axis in range(3):
        for row in range(P):
            for col in range(P):
                col_val = axis_cols[axis][row][col]
                up_mask = col_val & ~(col_val << 1)
                down_mask = col_val & ~(col_val >> 1)
                up_mask &= ~((1 << N) - 1)
                down_mask &= ~((1 << N) - 1)
                col_face_masks[2 * axis][row][col] = up_mask
                col_face_masks[2 * axis + 1][row][col] = down_mask

    # 3 & 4. Generate Binary Planes and Greedy Mesh
    for face_dir in range(6):
        for y_plane in range(N):
            for x_plane in range(N):
                mask_val = col_face_masks[face_dir][y_plane][x_plane]
                if mask_val == 0:
                    continue
                
                y = 0
                while y < N:
                    air_height = trailing_zeros(mask_val >> y)
                    y += air_height
                    if y >= N:
                        break
                    
                    flipped = ~(mask_val >> y) & 0xFFFFFFFF
                    h = trailing_zeros(flipped)
                    
                    h_mask = (1 << h) - 1
                    mask = h_mask << y
                    
                    w = 1
                    while y_plane + w < N:
                        next_val = col_face_masks[face_dir][y_plane + w][x_plane]
                        if (next_val >> y) & h_mask != h_mask:
                            break
                        col_face_masks[face_dir][y_plane + w][x_plane] &= ~mask
                        w += 1
                    
                    quads.append({
                        'origin': [x_plane, y_plane, face_dir // 2],
                        'normal': face_dir,
                        'width': w,
                        'height': h
                    })
                    y += h
    return quads

def trailing_zeros(n):
    if n == 0:
        return 32
    tz = 0
    while (n & 1) == 0:
        n >>= 1
        tz += 1
    return tz
```

### Parameters and Edge Cases
- **Chunk Size**: Typically 16 [S2, unofficial] or 32 [S3, unofficial].
- **Padding**: $P = N + 2$ to handle boundary conditions and neighbor chunks [S2, unofficial][S3, unofficial].
- **Extents Bias**: Width and height in the packed quad encoding should be stored as $w-1$ and $h-1$ (biased-by-one) to support full span extents (e.g., 32) [S3, unofficial].
- **AO Index**: If AO is used, the 9-bit AO index and block type must be packed into a key without collision [S1, unofficial].
- **Boundary Policy**: Out-of-bounds neighbors are treated as air or solid based on `boundary_policy` [G].

## Subtopics

### [Streaming Binary Greedy Meshing](3777-streaming-binary-greedy-meshing.md)
A performance-oriented variant that combines face visibility generation and greedy merging into a single streaming traversal, retaining only two rolling face data slices to improve cache locality.

## Operating characteristics
- **Time Complexity**: $O(N^3)$ for a chunk of size $N$, but with a very small constant factor due to bitwise operations [S2, unofficial].
- **Memory Complexity**: $O(N^2)$ for the face masks and binary planes, significantly less than traditional greedy meshing which may store $O(N^3)$ cell data [S2, unofficial].
- **Performance**: For a $16 \times 16$ chunk, BGM takes approximately 0.116ms, compared to 2.606ms for traditional greedy meshing [S2, unofficial].
- **Geometry Reduction**: Reduces triangle count by 1.88x to 2.60x compared to Marching Cubes, and reduces geometry bytes by 39.5x to 54.5x [S3, unofficial].
- **Strengths**: Extremely fast, low memory footprint, suitable for real-time voxel rendering [S2, unofficial].
- **Limitations**: Requires binary (solid/empty) voxel representation; continuous fields like SDFs are thresholded before meshing [S3, unofficial].

## Background
Binary Greedy Meshing was developed as an optimization for voxel graphics, leveraging bitwise operations to accelerate the greedy meshing process [S2, unofficial]. It is used in voxel engines such as those on Roblox and OloEngine [S2, unofficial][S3, unofficial]. The method addresses the high computational cost of traditional greedy meshing by operating on packed bitmasks rather than individual cells [S2, unofficial].

## Sources
[S1] Binary Greedy Voxel Meshing Algorithm, https://github.com/TanTanDev/binary_greedy_mesher_demo, fetched 2026-10-26 (unofficial)
[S2] AshR-03/Binary-Greedy-Mesher-For-Voxel-Graphic-Generation, https://github.com/AshR-03/Binary-Greedy-Mesher-For-Voxel-Graphic-Generation, fetched 2026-10-26 (unofficial)
[S3] Terrain: binary greedy meshing + packed quads for blocky voxel terrain (#727), https://github.com/drsnuggles8/OloEngineBase/pull/830, fetched 2026-10-27 (unofficial)
[S4] dmadevice/streaming-binary-greedy-meshing, https://github.com/dmadevice/streaming-binary-greedy-meshing, fetched 2026-10-27 (unofficial)
