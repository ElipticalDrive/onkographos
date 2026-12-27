# Simplified Parallel Voxelization
## Overview
Simplified Parallel Voxelization populates uniform voxel grids by processing only the eight corner points of an object's axis-aligned bounding box [S1, unofficial]. It solves the problem of efficiently assigning objects to grid cells on hardware with limited local storage and high parallelism, such as the PlayStation 3 Cell Processor [S1, unofficial]. Unlike hierarchical methods or complex rasterization-based approaches, it assumes grid cells are larger than the objects being voxelized, ensuring no false negatives while eliminating the need for edge or face traversal [S1, unofficial]. This approach is inherently parallelizable across the eight corners and requires no looping to determine points to process [S1, unofficial].

## How it works
**Inputs:**
- A set of objects, each defined by an axis-aligned bounding box [S1, unofficial].
- A uniform voxel grid with a fixed cell size $C$ [S1, unofficial].
- A scene object list where each object has a unique 2-byte index [S1, unofficial].

**Outputs:**
- A voxel grid where each cell contains a queue of object indices that intersect or reside within that cell [S1, unofficial].

**Data Structures:**
- **Voxel Grid:** A 3D array of voxels [S1, unofficial].
- **Voxel Queue:** Each voxel contains a fixed-size queue of 32 bytes [S1, unofficial]. This queue holds up to 16 references [S1, unofficial]. Each reference is a 2-byte index pointing to an object in the scene [S1, unofficial].
- **Object Index:** A 2-byte identifier for each object [S1, unofficial].

**Parameters:**
- **Grid Cell Size ($C$):** Must be larger than the objects being voxelized [S1, unofficial]. This ensures no false negatives and allows the simplified 8-corner method [S1, unofficial]. In the source implementation, grid cells were sized to fit within 150KB of local storage [S1, unofficial].

**Algorithm Steps:**
1. For each object $O_i$ in the scene:
    a. Compute the axis-aligned bounding box of $O_i$ [S1, unofficial].
    b. Identify the eight corner points of the bounding box [S1, unofficial].
    c. For each corner point $P_j$ ($j=1 \dots 8$):
        i. Determine the grid cell containing $P_j$ using integer division of coordinates by $C$ [G].
        ii. Access the queue associated with that grid cell [S1, unofficial].
        iii. Push the object's 2-byte index $I_i$ onto the queue [S1, unofficial].

**Push Operation Details:**
The push operation is optimized for SIMD hardware execution [S1, unofficial]. To push a 2-byte element $E$ onto a 32-byte queue $Q$:
1. Shift all 32 bytes of $Q$ left by 2 bytes (towards lower indices) [S1, unofficial].
2. Write $E$ into the first two bytes of the shifted queue [S1, unofficial].
3. This operation requires 6 SIMD logical instructions [S1, unofficial].

**Idempotency and Parallelism:**
- The eight corner points are voxelized independently and in parallel [S1, unofficial].
- If multiple corner points fall into the same voxel, the parallel push operations target the same queue [S1, unofficial]. Because the queue logic is fixed-size and deterministic, repeated pushes of the same value produce the identical final queue state [S1, unofficial]. This effectively deduplicates the object within the voxel without explicit checks [S1, unofficial].
- If all eight corners lie in different voxels, the object is added to eight different queues [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Constants
QUEUE_SIZE_BYTES = 32
INDEX_SIZE_BYTES = 2

def voxelize_object(object_index, bounding_box_corners, voxel_queues, cell_size):
    """
    Voxelizes a single object by its 8 bounding box corners.
    bounding_box_corners: list of 8 (x, y, z) tuples
    voxel_queues: 3D array mapping (vx, vy, vz) to bytearray of length 32
    cell_size: Grid cell size C, must be > max object dimension [S1, unofficial]
    """
    for corner in bounding_box_corners:
        # Determine voxel coordinates using integer division [G]
        vx = int(corner[0] // cell_size)
        vy = int(corner[1] // cell_size)
        vz = int(corner[2] // cell_size)
        
        # Get the queue for this voxel
        queue = voxel_queues[vx][vy][vz]
        
        # Shift all 32 bytes left by 2 bytes (towards index 0)
        for i in range(QUEUE_SIZE_BYTES - INDEX_SIZE_BYTES):
            queue[i] = queue[i + INDEX_SIZE_BYTES]
        
        # Write object_index to the first 2 bytes (little-endian)
        queue[0] = object_index & 0xFF
        queue[1] = (object_index >> 8) & 0xFF
```

**Edge Cases and Pitfalls:**
- **Object Size vs. Cell Size:** The method assumes grid cells are larger than the objects being voxelized [S1, unofficial]. Violating this assumption breaks the no-false-negative guarantee [S1, unofficial].
- **Queue Overflow:** The queue holds only 16 indices [S1, unofficial]. If more than 16 objects intersect a voxel, older objects are evicted by the shift operation [S1, unofficial].
- **Precision:** Floating-point to integer conversion for voxel coordinates must be consistent to avoid jitter or missed voxels [G].

## Operating characteristics
- **Time Complexity:** $O(N)$ where $N$ is the number of objects [S1, unofficial]. Each object requires constant time to process its eight corners [S1, unofficial].
- **Memory Usage:** Each voxel stores a fixed 32-byte queue [S1, unofficial]. Total memory scales with the number of voxels, constrained by the 150KB local storage limit per cell [S1, unofficial].
- **Performance:** Highly efficient on SIMD architectures like the Cell SPU due to fixed-point operations and lack of branching or looping [S1, unofficial]. The push operation is optimized to 6 SIMD instructions [S1, unofficial].
- **Strengths:** Simple implementation, no looping, inherent parallelism, and no false negatives under the size assumption [S1, unofficial].
- **Limitations:** Only works for objects smaller than grid cells [S1, unofficial]. Queue size is limited to 16 objects per voxel [S1, unofficial]. No spatial coherence optimization beyond simple grid lookup [S1, unofficial].
- **When to use:** Scenes with many small objects, limited local storage, and hardware supporting SIMD parallelism [S1, unofficial].
- **When not to use:** Scenes with large objects relative to grid cells, or when precise object-voxel intersection is required beyond corner containment [S1, unofficial].

## Background
This method was described in the context of implementing high-definition interactive animated ray tracing on the PlayStation 3's Cell Processor [S1, unofficial]. It was part of a solution for ray acceleration using Coherent Grid Traversal [S1, unofficial]. The design choices were driven by the constraints of the Cell SPE, which has limited local storage and benefits from fixed-size, loop-free operations [S1, unofficial]. The method is a simplification of more general voxelization techniques, trading accuracy for speed and parallelism under specific scene assumptions [S1, unofficial].

## Sources
[S1] High Definition Interactive Animated Ray Tracing on CELL Processor using Coherent Grid Traversal, https://userpages.cs.umbc.edu/olano/class/635-07-2/dchapm2.pdf, fetched 2026-10-25 (unofficial)
