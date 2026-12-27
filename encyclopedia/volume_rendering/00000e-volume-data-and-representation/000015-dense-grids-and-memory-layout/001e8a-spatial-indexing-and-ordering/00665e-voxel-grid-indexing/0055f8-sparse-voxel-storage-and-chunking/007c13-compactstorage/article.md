# CompactStorage


## Overview
CompactStorage is a sparse voxel grid storage policy that packs active voxel values into a contiguous array indexed by a bitmask, significantly reducing memory overhead for sparse data at the cost of increased computational complexity per access [S1, unofficial]. It eliminates unused slots in the value array and stores child nodes by value rather than by pointer, avoiding per-leaf heap allocations and pointer indirection [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D voxel coordinate $(x, y, z)$ and a value of type `DataT`.
*   **Output:** The value associated with the coordinate, or insertion of the value into the sparse structure.

**Data Structures:**
The structure is a hierarchical tree where each node (leaf or inner) consists of two components:
1.  **Mask:** A bit array indicating which cells are active, stored with 64-bit word granularity [S1, unofficial]. The mask maintains a prefix sum array storing the cumulative count of active bits before each 64-bit word, requiring 16 bytes of metadata per leaf for an $8^3$ configuration [S1, unofficial].
2.  **Value Array:** A contiguous linear buffer containing exactly $N$ entries, where $N$ is the number of set bits (active cells) in the mask [S1, unofficial].

**Node Layouts:**
*   **Leaf Node:** Contains the Mask and the Value Array [S1, unofficial]. The value at bit position $k$ is stored at index `rank(k)` in the Value Array, where `rank(k)` is the number of active bits in the mask at positions $0 \dots k-1$ [S1, unofficial].
*   **Inner Node:** Contains the Mask and an array of child leaves stored **by value** (not by pointer) [S1, unofficial]. The children are ordered according to the active bits in the inner node's mask [S1, unofficial]. This eliminates per-leaf heap allocations and pointer indirection [S1, unofficial].

**Numbered Steps for Access/Insert:**
1.  **Coordinate Decomposition:** Decompose global coordinate $(x, y, z)$ into block coordinates $(cx, cy, cz)$ and local coordinates $(lx, ly, lz)$ using the parent's spatial partitioning rules [G].
2.  **Tree Traversal:** Traverse from the root to the target leaf [S1, unofficial].
    *   At each inner node, compute the child index based on the local block coordinates [G].
    *   Check the inner node's mask bit for that child [S1, unofficial]. If 0, the cell is inactive (return default or null) [G].
    *   If 1, access the child leaf stored by value at the corresponding position in the inner node's child array [S1, unofficial].
3.  **Leaf Indexing (Rank Lookup):**
    *   Compute the linear bit index $b$ of the cell within the leaf: $b = (lz \cdot S_y + ly) \cdot S_x + lx$ [G].
    *   Determine the word index $w = \lfloor b / 64 \rfloor$ and the bit offset $r = b \bmod 64$ [S1, unofficial].
    *   Retrieve the precomputed prefix sum for word $w-1$ (or 0 if $w=0$) [S1, unofficial].
    *   Perform a population count (popcount) on the mask word $w$ for bits $0 \dots r-1$ [S1, unofficial].
    *   The array index is: $\text{index} = \text{prefix\_sum}[w-1] + \text{popcount}(mask[w] \ \& \ ((1 \ll r) - 1))$ [S1, unofficial].
4.  **Value Access:** Read or write the value at `value_array[index]` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Self-contained implementation of CompactStorage leaf operations.
# DataT is a generic type parameter requiring a default constructor and noexcept move assignment [S1, unofficial].
# popcount uses Python's standard int.bit_count() [G].

def get_value(mask: list[int], prefix_sums: list[int], values: list[DataT], bit_index: int) -> DataT:
    """Retrieves the value for the cell at bit_index within the leaf."""
    word_idx = bit_index // 64
    bit_offset = bit_index % 64
    
    # Check if the cell is active
    if not (mask[word_idx] & (1 << bit_offset)):
        return DataT.default()
    
    # Calculate rank (index in the compact value array)
    base_count = prefix_sums[word_idx] if word_idx > 0 else 0
    mask_bits = (1 << bit_offset) - 1
    pop_count = (mask[word_idx] & mask_bits).bit_count()
    
    array_index = base_count + pop_count
    return values[array_index]

def set_value(mask: list[int], prefix_sums: list[int], values: list[DataT], bit_index: int, new_value: DataT) -> None:
    """Sets the value for the cell at bit_index. Activates cell if inactive."""
    word_idx = bit_index // 64
    bit_offset = bit_index % 64
    
    is_active = bool(mask[word_idx] & (1 << bit_offset))
    
    if is_active:
        # Cell is already active, update value directly
        base_count = prefix_sums[word_idx] if word_idx > 0 else 0
        mask_bits = (1 << bit_offset) - 1
        pop_count = (mask[word_idx] & mask_bits).bit_count()
        values[base_count + pop_count] = new_value
    else:
        # Cell is inactive: activate it and insert value
        insert_cell(mask, prefix_sums, values, bit_index, new_value)

def insert_cell(mask: list[int], prefix_sums: list[int], values: list[DataT], bit_index: int, new_value: DataT) -> None:
    """Activates the cell at bit_index and inserts the value.
    Reallocates the values array and shifts subsequent elements.
    In a full grid, this operation bumps the cache epoch to invalidate cached accessors [S1, unofficial]."""
    word_idx = bit_index // 64
    bit_offset = bit_index % 64
    
    # 1. Update Mask
    mask[word_idx] |= (1 << bit_offset)
    
    # 2. Update Prefix Sums (increment for all words >= word_idx)
    for i in range(word_idx, len(prefix_sums)):
        prefix_sums[i] += 1
        
    # 3. Calculate insertion rank (count of set bits strictly before bit_index)
    # Note: mask[word_idx] still has the bit at bit_offset as 0 here, 
    # so popcount correctly counts only bits before it.
    base_count = prefix_sums[word_idx-1] if word_idx > 0 else 0
    mask_bits = (1 << bit_offset) - 1
    pop_count = (mask[word_idx] & mask_bits).bit_count()
    insert_rank = base_count + pop_count
    
    # 4. Reallocate Values Array
    old_values = values
    new_values = [DataT.default()] * (len(old_values) + 1)
    
    # 5. Copy existing values to new positions
    for i in range(insert_rank):
        new_values[i] = old_values[i]
    new_values[insert_rank] = new_value
    for i in range(insert_rank, len(old_values)):
        new_values[i+1] = old_values[i]
        
    values.clear()
    values.extend(new_values)
```

**Parameters:**
*   **Leaf Size:** Default is $8^3 = 512$ cells [S1, unofficial].
*   **Mask Granularity:** 64-bit words, with 16 bytes of prefix sum metadata stored per leaf [S1, unofficial].
*   **Shape Constraint:** StaticShape only, with leaves and inner nodes limited to $32^3$ at most [S1, unofficial].
*   **Data Type Constraints:** `DataT` must provide a default constructor and a `noexcept` move assignment operator [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Pointer Validity:** Pointers returned by `value()` are valid only until a cell in the same leaf is turned on or off, which triggers reallocation [S1, unofficial].
*   **Dense Data Penalty:** For solid volumes or small grids updated repeatedly, CompactStorage is significantly slower (up to 4x) due to the cost of rank lookup and reallocation [S1, unofficial].
*   **Hardware Dependency:** Performance relies heavily on hardware popcount instructions. Without `-mpopcnt` (x86-64), a SWAR loop is used, which can be up to 26% slower for lookups [S1, unofficial].
*   **Cache Invalidation:** Adding a leaf to an inner node moves its siblings within the node's array, bumping a cache epoch that invalidates cached accessors [S1, unofficial]. Creating a new leaf invalidates all accessors of the grid [S1, unofficial].
*   **Unsupported Features:** `Serialize()` and `allocateLeafGrid()` are not supported [S1, unofficial].

## Operating characteristics
**Time Complexity:**
*   **Access/Insert:** $O(1)$ for tree traversal (fixed depth), but leaf operations are $O(C)$ worst-case where $C$ is the number of active cells in the leaf, due to potential reallocation and shifting of the value array when activating a previously inactive cell [S1, unofficial].
*   **Iteration:** $O(A)$ where $A$ is the number of active cells, as it iterates directly over the compact value array [S1, unofficial].

**Memory Complexity:**
*   **Storage:** Proportional to the number of active cells plus a small constant overhead for the mask (16 bytes per leaf) [S1, unofficial].
*   **Efficiency:** On sparse data, it uses significantly less memory than DenseStorage. Benchmarks show 14x less memory for float values and 28x less for 28-byte values on large sparse maps [S1, unofficial].

**Measured Performance:**
*   **Hardware:** Intel Core Ultra 7 255H, g++ 13, Release mode [S1, unofficial].
*   **Small Grids (1-4.5 MB, cache-resident):**
    *   Create: 1.9x-2.4x slower than DenseStorage.
    *   Update: 1.5x-1.6x slower than DenseStorage.
    *   Iterate: 41-45% faster than DenseStorage.
    *   Solid Volume Fill ($64^3$): 8.9 ms vs 0.7 ms for DenseStorage [S1, unofficial].
*   **Large Sparse Maps (42 submaps, 29.9M cells):**
    *   Insert: 1% faster (float) to 56% faster (28-byte) than DenseStorage.
    *   Random Read: 11-57% faster than DenseStorage.
    *   Iteration (`forEachCell`): 61-66% faster than DenseStorage [S1, unofficial].

**Strengths and Limitations:**
*   **Strengths:** Extremely memory efficient for sparse data; fast iteration over active cells; no pointer indirection for child nodes [S1, unofficial].
*   **Limitations:** Poor performance for dense data or frequent toggling of inactive cells; pointer invalidation on modification; limited to static shapes; no serialization support [S1, unofficial].

## Background
CompactStorage was introduced as part of the Bonxai library, a fast, hierarchical, sparse Voxel Grid implementation [S1, unofficial]. It was proposed in Pull Request #74 by Marcel Soler in October 2026, inspired by OpenVDB's mask-based node layout [S1, unofficial]. The goal was to reduce memory usage for LiDAR surface maps and SLAM applications where voxel occupancy is very low (e.g., 3% of cells active) [S1, unofficial].

## Sources
[S1] feat(core): CompactStorage, a VoxelGrid storage policy for sparse data, https://github.com/facontidavide/Bonxai/pull/74, fetched 2026-11-03 (unofficial)
