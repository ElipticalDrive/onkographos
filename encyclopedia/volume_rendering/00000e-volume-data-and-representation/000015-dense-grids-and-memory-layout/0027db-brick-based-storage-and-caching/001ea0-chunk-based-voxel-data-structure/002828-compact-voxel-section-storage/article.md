# Compact Voxel Section Storage

Also called: Palette-based Voxel Storage, SectionStorage, Sparse Voxel Section Storage with Palette Indexing

## Overview
Compact Voxel Section Storage minimizes memory usage for dense 3D voxel grids by representing a fixed-size 16×16×16 section using three mutually exclusive modes: Empty (zero memory), Uniform (single material ID), and Palette (bit-packed indices into a material table) [S1, unofficial]. It sets itself apart from sibling methods like [Chunk-based Voxel Storage](2858-chunk-based-voxel-storage.md) by dynamically selecting the most compact representation per section and using variable-width bit-packing for sparse materials, rather than relying on static dense arrays or fixed-size sparse structures [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A sequence of 4096 voxel IDs (application-defined `u32`, where 0 represents air) [S1, unofficial].
- Output: A `SectionStorage` structure containing one of three representations [S1, unofficial].

**Data Structures:**
The main structure `SectionStorage` contains an enum `Representation` [S1, unofficial]:
- `Empty`: Holds no data.
- `Uniform(VoxelId)`: Holds a single `VoxelId` (4 bytes) [S1, unofficial].
- `Palette(Palette)`: Holds a `Palette` struct [S1, unofficial]:
  - `entries: Vec<PaletteEntry>`: A vector of unique materials [S1, unofficial].
  - `words: Vec<u64>`: Bit-packed storage for indices [S1, unofficial].
  - `bits: u8`: Number of bits per index (1–12) [S1, unofficial].

`PaletteEntry` layout (6 bytes total, packed sequentially) [S1, unofficial]:
- `id: VoxelId` (4 bytes)
- `count: u16` (2 bytes)

**Constants:**
- `SECTION_VOLUME`: 4096 (16×16×16) [S1, unofficial].
- `SECTION_EDGE`: 16 [S1, unofficial].

**Numbered Steps:**

1. **Initialization (`from_voxels`)**:
   - Validate input length equals `SECTION_VOLUME` [S1, unofficial].
   - Check if all blocks are identical. If yes, return `Uniform` (or `Empty` if ID is 0) [S1, unofficial].
   - Otherwise, proceed to Palette construction:
     - Iterate over all 4096 blocks.
     - For each block ID, find an existing slot in `entries` or create a new `PaletteEntry` with `count: 0` [S1, unofficial].
     - Increment `entries[slot].count` [S1, unofficial].
     - Store the slot index in a stack-allocated `indices` array of size `SECTION_VOLUME` [S1, unofficial].
     - Shrink `entries` vector to remove unused capacity [S1, unofficial].
     - Calculate `bits = index_bits(entries.len())` [S1, unofficial].
     - Allocate `words` vector of `u64` with size `word_count(bits)` [S1, unofficial].
     - Write indices into `words` using `write_index` [S1, unofficial].
     - Construct `Palette` with `entries`, `words`, and `bits` [S1, unofficial].

2. **Bulk Replacement (`replace_from_voxels`)**:
   - Validate `blocks.len() == SECTION_VOLUME` [S1, unofficial].
   - If all blocks are identical, call `fill(first)` [S1, unofficial].
   - Otherwise, ensure `data` is `Representation::Palette` [S1, unofficial].
   - Clear `entries` [S1, unofficial].
   - Use a stack-allocated `indices` array `[0_u16; SECTION_VOLUME]` [S1, unofficial].
   - Iterate `blocks`: find slot in `entries` or push new `PaletteEntry { id, count: 0 }` [S1, unofficial].
   - Increment count [S1, unofficial].
   - Store slot in `indices` [S1, unofficial].
   - Calculate new `bits` [S1, unofficial].
   - Resize `words` to `word_count(bits)` and fill with 0 [S1, unofficial].
   - Write indices to `words` [S1, unofficial].

3. **Read (`at_index`)**:
   - Match on `data` [S1, unofficial]:
     - If `Empty`, return `VoxelId::AIR` (0) [S1, unofficial].
     - If `Uniform`, return `*id` [S1, unofficial].
     - If `Palette`, read index from `words` using `read_index(palette.words, palette.bits, index)`, then return `palette.entries[slot].id` [S1, unofficial].

4. **Bit-Packed Read (`read_index`)**:
   - Calculate `bit = index * bits` [S1, unofficial].
   - Calculate `word = bit / 64` [S1, unofficial].
   - Calculate `offset = bit % 64` [S1, unofficial].
   - Extract `value = words[word] >> offset` [S1, unofficial].
   - If `offset + bits > 64`, OR with `words[word + 1] << (64 - offset)` [S1, unofficial].
   - Mask result with `(1 << bits) - 1` [S1, unofficial].

5. **Bit-Packed Write (`write_index`)**:
   - Calculate `bit`, `word`, `offset` [S1, unofficial].
   - Calculate `mask = (1 << bits) - 1` [S1, unofficial].
   - Clear bits in `words[word]` using `!(mask << offset)` [S1, unofficial].
   - OR with `value << offset` [S1, unofficial].
   - If `offset + bits > 64`, calculate `high_bits = offset + bits - 64` [S1, unofficial].
   - Calculate `high_mask = (1 << high_bits) - 1` [S1, unofficial].
   - Clear high bits in `words[word + 1]` using `!high_mask` [S1, unofficial].
   - OR with `value >> (64 - offset)` [S1, unofficial].

6. **Repacking (`repack`)**:
   - Allocate `words` of size `word_count(new_bits)` [S1, unofficial].
   - Iterate `index` from 0 to `SECTION_VOLUME` [S1, unofficial].
   - Read old value using `read_index(old, old_bits, index)` [S1, unofficial].
   - Write new value to new words using `write_index` with `new_bits` [S1, unofficial].

7. **Compaction (`compact`)**:
   - If not `Palette`, return false [S1, unofficial].
   - Count `live` entries where `count != 0` [S1, unofficial].
   - If `live == entries.len()` and `capacity == len()`, return false [S1, unofficial].
   - If `has_unused` (live < len):
     - Create `mapping` array [S1, unofficial].
     - Iterate `entries`: if `count != 0`, set `mapping[old_slot] = entries.len()` and push entry [S1, unofficial].
     - Calculate `bits = index_bits(live)` [S1, unofficial].
     - Allocate new `words` [S1, unofficial].
     - Iterate `index` 0 to `SECTION_VOLUME`: read old slot, write `mapping[slot]` to new words [S1, unofficial].
     - Replace `palette` [S1, unofficial].
   - Else (only shrink capacity): `shrink_to_fit` entries [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def read_index(words: list[int], bits: int, index: int) -> int:
    bit = index * bits
    word = bit // 64
    offset = bit % 64
    value = words[word] >> offset
    if offset + bits > 64:
        value |= words[word + 1] << (64 - offset)
    return value & ((1 << bits) - 1)

def write_index(words: list[int], bits: int, index: int, value: int) -> None:
    bit = index * bits
    word = bit // 64
    offset = bit % 64
    mask = (1 << bits) - 1
    words[word] &= ~(mask << offset)
    words[word] |= value << offset
    if offset + bits > 64:
        high_bits = offset + bits - 64
        high_mask = (1 << high_bits) - 1
        words[word + 1] &= ~high_mask
        words[word + 1] |= value >> (64 - offset)

def from_voxels(blocks: list[int]) -> dict:
    assert len(blocks) == 4096
    if all(b == blocks[0] for b in blocks):
        return {"type": "Uniform", "id": blocks[0]}
    
    entries = []
    indices = [0] * 4096
    
    for i, block_id in enumerate(blocks):
        slot = None
        for s, entry in enumerate(entries):
            if entry["id"] == block_id:
                slot = s
                break
        if slot is None:
            entries.append({"id": block_id, "count": 0})
            slot = len(entries) - 1
        entries[slot]["count"] += 1
        indices[i] = slot
    
    bits = (len(entries) - 1).bit_length()
    if bits == 0:
        bits = 1
    word_count = (4096 * bits + 63) // 64
    words = [0] * word_count
    
    for i in range(4096):
        write_index(words, bits, i, indices[i])
        
    return {"type": "Palette", "entries": entries, "words": words, "bits": bits}

def at_index(storage: dict, index: int) -> int:
    if storage["type"] == "Empty":
        return 0
    elif storage["type"] == "Uniform":
        return storage["id"]
    elif storage["type"] == "Palette":
        slot = read_index(storage["words"], storage["bits"], index)
        return storage["entries"][slot]["id"]
```

**Parameters:**
- `bits`: Number of bits per palette index. Calculated as `ceil(log2(entries.len()))`. Range is 1 to 12 bits [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Cross-word bit boundary**: When `offset + bits > 64`, the implementation must combine bits from `words[word]` and `words[word + 1]` to avoid data corruption [S1, unofficial].
- **Palette slot exhaustion**: When adding a new ID to a full palette, the code checks if a slot with `count == 0` exists before allocating a new slot. If no free slot exists and the palette is full, it triggers a repack to increase bit width [S1, unofficial].
- **High-entropy palettes**: If many unique materials exist, the palette overhead can exceed the memory cost of a dense `[u32; 4096]` array (16,384 bytes). The method does not automatically fall back to dense storage [S1, unofficial].

## Subtopics

### [Palette Compression with Reference Counting and Reuse](14211-palette-compression-with-reference-counting-and-reuse.md)
Palette Compression with Reference Counting and Reuse is a memory optimization technique for dense voxel grids that maps voxel types to a compact palette of entries, storing indices into the palette rather than full type values to save memory. It sets itself apart from sibling methods in the [Compact Voxel Section Storage](4219-compact-voxel-section-storage.md) tree by specifically handling mixed-material sections through dynamic palette management with reference counting, rather than relying on static empty or uniform modes [G].

### [Row-Packed Voxel Storage](20028-row-packed-voxel-storage.md)
Row-Packed Voxel Storage is a memory layout for voxel chunks that reduces memory overhead while maintaining constant-time row access by storing rows as either allocated (with an offset to uncompressed cell data) or unallocated (represented by a single material byte). It solves the problem of high memory consumption in dense voxel grids, particularly for large terrains with low vertical variation, by compressing uniform rows into a global lookup table rather than storing explicit data for every cell.

## Operating characteristics
**Time and Memory Complexity:**
- Read/Write: O(1) time complexity for accessing a single voxel, involving bit shifts and masks on 64-bit integers [S1, unofficial].
- Memory: O(1) bytes for Empty/Uniform modes. O(P + 4096*B/8) bytes for Palette mode, where P is palette size and B is bits per index [S1, unofficial].

**Measured Performance:**
On AMD Ryzen 7 5800H, Windows 11, Rust 1.99 [S1, unofficial]:
- Empty section: 0 B heap storage [S1, unofficial].
- Solid section: 0 B heap storage [S1, unofficial].
- Synthetic terrain: 1,048 B heap storage [S1, unofficial].
- Air/solid checkerboard: 528 B heap storage [S1, unofficial].
- 4,096 unique solid IDs: 38,912 B heap storage [S1, unofficial].
- Dense `[u32; 4096]` baseline: 16,384 bytes [S1, unofficial].

**Scaling:**
- Memory usage scales with the number of unique materials in a section. High-entropy sections may use more memory than dense arrays [S1, unofficial].
- No automatic fallback to dense storage for high-entropy cases [S1, unofficial].

**Strengths and Limitations:**
- Strengths: Significant memory savings for empty, uniform, or low-entropy sections. Efficient bit-packing for sparse materials.
- Limitations: High-entropy palettes can be larger than dense arrays. No automatic fallback. Cross-word bit handling adds complexity [S1, unofficial].

**When to Use:**
- Use for voxel worlds with large empty or uniform areas, or sections with limited material variety.
- Avoid when sections have high material entropy and memory overhead is critical [S1, unofficial].

## Background
Compact Voxel Section Storage was extracted and adapted from a local Rust/Vulkan voxel engine called `voxel-forge` [S1, unofficial]. It is designed to support greedy meshing and neighbor-aware rendering in infinite voxel worlds [S1, unofficial].

## Sources
[S1] PRoGG1111/voxel-forge, https://github.com/PRoGG1111/voxel-forge, fetched 2026-10-26 (unofficial)
[S2] Teardown Render Techniques - GitHub Pages, https://zacxalot.github.io/rendering/9-teardown/, fetched 2026-10-29 (unofficial)
