# Sparse Chunk (Brick) Storage

Also called: Brick storage

## Overview
Sparse chunk storage replaces a dense voxel layer with a sparse hash map of fixed-size chunks to decouple scene resolution from memory usage, solving the sparsity problem where hollow shells or scattered objects waste memory in dense bounding boxes [S1, unofficial]. It differs from octrees by avoiding tree traversal for reads and split/merge operations on edits, instead using arithmetic addressing and a single level of adaptivity where uniform chunks are collapsed into a compact representation [S1, unofficial].

## How it works
**Inputs and outputs:**
- Input: A voxel coordinate $p$ (linearized index) and a voxel value (palette index) [S1, unofficial].
- Output: The voxel value at $p$, or empty if the chunk is absent [S1, unofficial].
- Data Structure: A `VoxelGrid` containing a hash map from chunk coordinates to `Chunk` enums [S1, unofficial].

**Data structures:**
The grid is defined as:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```rust
struct VoxelGrid {
    chunks: HashMap<IVec3, Chunk>
}
```
The `Chunk` enum has two variants [S1, unofficial]:
1. `Solid(u8)`: Represents a uniform chunk. Stores a single palette index `u8`. Implies all 4096 voxels in the chunk have this value [S1, unofficial].
2. `Dense(Box<[u8; 4096]>)`: Represents a non-uniform chunk. Stores a dense array of 4096 bytes (`u8`), corresponding to a $16 \times 16 \times 16$ grid [S1, unofficial].
An absent key in the map implies an empty chunk [S1, unofficial].

**Addressing:**
Voxel coordinates are mapped to chunk coordinates and local offsets using bitwise operations [S1, unofficial]:
- Chunk coordinate: $c = p \gg 4$ (right shift by 4 bits) [S1, unofficial].
- Local coordinate: $l = p \& 15$ (bitwise AND with 15) [S1, unofficial].

**Algorithm:**
1. **Lookup:** Given voxel $p$, calculate $c$ and $l$ [S1, unofficial]. Look up $c$ in `chunks` [S1, unofficial].
   - If $c$ is absent, the voxel is empty [S1, unofficial].
   - If $c$ is present, retrieve the `Chunk` [S1, unofficial].
     - If `Chunk` is `Solid(val)`, return `val` [S1, unofficial].
     - If `Chunk` is `Dense(arr)`, return `arr[l]` [S1, unofficial].
2. **Write:** Given voxel $p$ and value $v$:
   - Calculate $c$ and $l$ [S1, unofficial].
   - If $c$ is absent, create a new `Dense` chunk initialized to empty (all-zero), set `arr[l] = v`, and insert into `chunks` [S1, unofficial].
   - If $c$ is present:
     - If `Chunk` is `Solid(val)` and $v \neq val$, demote to `Dense`: allocate a new 4096-byte array, fill it with `val`, set `arr[l] = v`, and replace the map entry [S1, unofficial].
     - If `Chunk` is `Dense(arr)`, set `arr[l] = v` [S1, unofficial].
3. **Invariant Maintenance (Promotion/Demotion):**
   - After a write or bulk operation, check the modified chunk and its neighbors if necessary for meshing [S1, unofficial].
   - If a `Dense` chunk contains all empty voxels (value 0), remove it from `chunks` [S1, unofficial].
   - If a `Dense` chunk contains all voxels of one color `c`, replace it with `Solid(c)` [S1, unofficial].
   - If a `Solid` chunk is edited with a different value, it must be demoted to `Dense` before the edit to avoid stale data [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
from typing import Dict, Optional, Union

# Constants
CHUNK_SIZE = 16
CHUNK_VOXELS = CHUNK_SIZE ** 3  # 4096
EMPTY_VALUE = 0

class DenseChunk:
    def __init__(self):
        self.data = [EMPTY_VALUE] * CHUNK_VOXELS

    def get(self, local_idx: int) -> int:
        return self.data[local_idx]

    def set(self, local_idx: int, value: int):
        self.data[local_idx] = value

    def is_empty(self) -> bool:
        return all(v == EMPTY_VALUE for v in self.data)

    def is_uniform(self) -> Optional[int]:
        if not self.data:
            return None
        first = self.data[0]
        if all(v == first for v in self.data):
            return first
        return None

class SparseChunkGrid:
    def __init__(self):
        # Map from linearized chunk key to Union[Solid, DenseChunk]
        self.chunks: Dict[int, Union[int, DenseChunk]] = {}

    def _chunk_key(self, p: int) -> int:
        # p is a linearized voxel index; >> 4 computes the chunk coordinate
        return p >> 4

    def _local_idx(self, p: int) -> int:
        # & 15 computes the local offset within the chunk
        return p & 15

    def get_voxel(self, p: int) -> int:
        key = self._chunk_key(p)
        if key not in self.chunks:
            return EMPTY_VALUE
        chunk = self.chunks[key]
        if isinstance(chunk, int):
            return chunk
        return chunk.get(self._local_idx(p))

    def set_voxel(self, p: int, value: int):
        key = self._chunk_key(p)
        local_idx = self._local_idx(p)

        if key not in self.chunks:
            new_chunk = DenseChunk()
            new_chunk.set(local_idx, value)
            self.chunks[key] = new_chunk
            return

        chunk = self.chunks[key]

        if isinstance(chunk, int):
            if value == chunk:
                return
            dense = DenseChunk()
            for i in range(CHUNK_VOXELS):
                dense.data[i] = chunk
            dense.set(local_idx, value)
            self.chunks[key] = dense
        else:
            chunk.set(local_idx, value)

        self._maintain_invariant(key, self.chunks[key])

    def _maintain_invariant(self, key: int, chunk: Union[int, DenseChunk]):
        if isinstance(chunk, DenseChunk):
            if chunk.is_empty():
                del self.chunks[key]
            else:
                uniform_val = chunk.is_uniform()
                if uniform_val is not None:
                    self.chunks[key] = uniform_val
```

**Parameters:**
- Chunk size: $16^3$ voxels. This results in a dense chunk size of 4 KB (4096 bytes) [S1, unofficial].
- Palette index: 8-bit (`u8`), allowing 256 colors, with index 0 reserved as empty/air [S1, unofficial].

**Edge cases and pitfalls:**
- **Non-aligned translation:** Moving an object by a non-multiple of 16 requires touching every chunk in the object's grid, as rekeying the map is not sufficient for misaligned offsets [S1, unofficial].
- **Stale Solid chunks:** A `Solid` chunk represents a uniform color. If it becomes stale (e.g., partially edited), it must be demoted back to `Dense` to avoid reading the wrong color everywhere in that chunk [S1, unofficial].
- **Bulk fills:** For box fills, write `Solid` for interior chunks and only materialize the boundary chunks to avoid materializing a list of all cells in the box [S1, unofficial].

## Subtopics

### Missing Trixel Boxes
A data structure for representing sparse voxel data (trixels) by storing only the empty space (holes) as a collection of the smallest amount of the largest possible missing trixel cuboids, used to reduce memory usage and file size compared to storing filled voxels or missing voxels individually [S2, unofficial]. Each box is represented by a 3D vector for its size and a 3D point for its position [S2, unofficial]. The editor tries to keep these boxes as big as possible and their number as small as possible in realtime while you edit [S2, unofficial]. Algorithms for generating these boxes are not perfect; a 'best effort' scenario with superfluous boxes is acceptable as it has little effect on memory usage or file size [S2, unofficial].

## Operating characteristics
**Time and memory complexity:**
- **Read/Write:** $O(1)$ average case for hash map lookup, plus constant time for bitwise addressing. No tree traversal is required [S1, unofficial].
- **Memory:** Scales with the number of non-empty chunks. Dense chunks consume 4 KB each [S1, unofficial]. Solid chunks store only a hash key and a single integer [S1, unofficial].

**Measured performance:**
- **Hardware/Context:** Measured in the `rs-voxeler` codebase [S1, unofficial].
- **Meshing:** With chunk-level dirty tracking, a screenshot with one chunk dirty takes 13 ms, compared to 236 ms for full extraction [S1, unofficial].
- **Bulk Fill:** A full $256^3$ fill takes 486 ms [S1, unofficial].
- **Memory Usage:**
  - Terrain slab ($256 \times 5 \times 256$) with 327,680 voxels: 35 MB RSS, 1.0x allocation ratio [S1, unofficial].
  - Character ($32^3$) with 1,088 voxels: 29 MB RSS, 1.0x allocation ratio [S1, unofficial].
  - 256 scattered specks across the scene: 456 MB RSS, 65,536x allocation ratio (16,777,216 allocated cells for 256 voxels) [S1, unofficial].

**Strengths and limitations:**
- **Strengths:** Keeps dense-array code simplicity; confines complexity to one type; arithmetic addressing avoids tree traversal; chunk-level dirty tracking significantly speeds up meshing; bulk fills can be optimized by writing Solid for interior chunks [S1, unofficial].
- **Limitations:** Hash lookup plus branch is slower than bounds test plus array index for small scenes; non-aligned translations are expensive; compact content (like a solid slab) is already optimal with dense layers, so chunks provide no benefit and add overhead [S1, unofficial].
- **When to use:** When the scene has significant sparsity or hollow structures that would waste memory in dense bounding boxes [S1, unofficial].
- **When not to use:** When content is compact and fills most of its bounding box (e.g., a solid terrain slab), as dense layers are already optimal [S1, unofficial].

## Background
Sparse chunk storage was proposed by fpt on Sep 7, 2026, in Issue #18 of the `rs-voxeler` repository [S1, unofficial]. The proposal aimed to replace dense layer boxes with a sparse map of fixed-size chunks to decouple resolution from memory usage [S1, unofficial]. The storage swap was later re-evaluated and gated because compact content was already optimal with the existing dense layer design, but chunk-level dirty tracking was implemented as a separate optimization [S1, unofficial].

## Sources
[S1] Sparse chunk (brick) storage: decouple resolution from memory, https://github.com/fpt/rs-voxeler/issues/18, fetched 2026-10-26 (unofficial)
[S2] Behind Fez : Trixels (part two) – The Instruction Limit, https://theinstructionlimit.com/behind-fez-trixels-part-two, fetched 2026-10-28 (unofficial)
