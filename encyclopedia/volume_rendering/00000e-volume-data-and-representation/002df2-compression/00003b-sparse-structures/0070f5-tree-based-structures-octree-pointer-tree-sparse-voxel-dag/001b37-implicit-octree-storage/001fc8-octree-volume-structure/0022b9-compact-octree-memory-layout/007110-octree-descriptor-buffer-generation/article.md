# Octree Descriptor Buffer Generation


## Overview
Octree Descriptor Buffer Generation is a recursive algorithm that constructs a compact, linear memory representation of a sparse voxel octree [S1, unofficial]. It solves the problem of efficiently storing node topology (validity and leaf status) and child pointers in a single buffer while handling large address spaces through a page-based far-pointer indirection mechanism [S1, unofficial]. It differs from standard pointer-based trees by using relative offsets and from flat grids by dynamically allocating space only for non-empty branches, building on the [Compact Octree Memory Layout](2828-compact-octree-memory-layout.md) structure [S1, unofficial].

## How it works
The algorithm traverses the voxel space recursively, generating a descriptor for each node [S1, unofficial]. It handles two types of pointers: relative pointers for children within the same memory page (distance $\le 0x8000$) and far (absolute) pointers for children outside this range [S1, unofficial].

### Inputs and Outputs
- **Input**: A 3D voxel grid, the root position $(0,0,0)$, and the initial block size `oct_dimensions/2` [S1, unofficial].
- **Output**: A linear buffer of `uint64_t` values (`descriptor_buffer`) containing the serialized octree descriptors [S1, unofficial].

### Data Structures
- **`descriptor_buffer`**: An array of `uint64_t` storing node descriptors [S1, unofficial].
- **Node Descriptor Bit Layout**: Bits 16–23 store the valid mask for 8 children. Bits 24–31 store the leaf mask. Lower bits store relative or far pointers to child descriptors [S1, unofficial].

### Parameters
- `MAX_RELATIVE_PTR`: `0x8000`. The maximum relative pointer distance. Distances greater than this require a far (absolute) pointer [S1, unofficial].
- `page_header_counter`: Initial value `0x8000`. Tracks remaining space in the current page before jumping to a new page header [S1, unofficial].
- `oct_dimensions`: The side length of the initial voxel block [S1, unofficial].

### Algorithm Steps
1. **Initialization**: Start recursion at the root with position $(0,0,0)$ and initial block size `oct_dimensions/2` [S1, unofficial]. Initialize `descriptor_buffer` as empty, `page_header_counter = 0x8000`, and `descriptor_position_array` as an empty list to track child descriptors and their positions [S1, unofficial].
2. **Base Case**: If `voxel_scale == 1`, query the 3D grid for the 8 subvoxels at the current position [S1, unofficial]. Set bits 16–23 (valid mask) to 1 for each present subvoxel [S1, unofficial]. Set bits 24–31 (leaf mask) to `0xFF` [S1, unofficial]. Push the descriptor to `descriptor_buffer` [S1, unofficial].
3. **Recursive Step**: For each of the 8 children (index $i = 0$ to $7$), call the recursion with `voxel_scale / 2` [S1, unofficial]. If the child is empty (leaf of non-valid values), set the leaf bit for child $i$ (bit $i + 16 + 8$) to 1 and leave the valid bit (bit $i + 16$) as 0 [S1, unofficial]. If the child is valid and not a leaf, set the valid bit (bit $i + 16$) to 1 and add the child's descriptor index and position to `descriptor_position_array` [S1, unofficial].
4. **Page Boundary Handling**: Calculate the worst-case insertion size as `descriptor_position_array.size() * 2` [S1, unofficial]. If `page_header_counter` is less than this size, move back to the page header, reset `page_header_counter` to `0x8000`, and write the current info section position to the page header [S1, unofficial].
5. **Far Pointer Calculation**: Iterate backwards through `descriptor_position_array` [S1, unofficial]. For each child, calculate the relative distance to the child's descriptor [S1, unofficial]. If the distance exceeds `0x8000`, write the absolute position of the child to the buffer as a far pointer and increment `far_pointer_count` [S1, unofficial].
6. **Write Child Pointers**: Iterate backwards through `descriptor_position_array` [S1, unofficial]. For each child, if the relative distance exceeds `0x8000`, set the `far_bit_mask` in the descriptor and store the offset to the far pointer block in the lower bits [S1, unofficial]. If the relative distance is greater than 0, store the relative distance directly in the lower bits [S1, unofficial].
7. **Finalize**: Push the constructed descriptor to `descriptor_buffer` [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_octree_buffer(voxel_grid, oct_dimensions):
    descriptor_buffer = []
    far_pointer_block = []
    page_header_counter = 0x8000
    MAX_RELATIVE_PTR = 0x8000
    far_pointer_count = 0

    # Standard grid access helper [G]
    def is_voxel_present(x, y, z):
        return voxel_grid.get((x, y, z), False)

    # Helper to check if a block of size `scale` is empty [G]
    def is_block_empty(pos, scale):
        for i in range(8):
            x = pos[0] + ((i >> 2) & 1) * scale
            y = pos[1] + ((i >> 1) & 1) * scale
            z = pos[2] + (i & 1) * scale
            if is_voxel_present(x, y, z):
                return False
        return True

    def generation_recursion(pos, voxel_scale):
        nonlocal page_header_counter, far_pointer_count

        if voxel_scale == 1:
            valid_mask = 0
            leaf_mask = 0xFF
            for i in range(8):
                x = pos[0] + ((i >> 2) & 1)
                y = pos[1] + ((i >> 1) & 1)
                z = pos[2] + (i & 1)
                if is_voxel_present(x, y, z):
                    valid_mask |= (1 << (i + 16))
            descriptor = valid_mask | leaf_mask
            descriptor_buffer.append(descriptor)
            return len(descriptor_buffer) - 1

        descriptor_position_array = []
        for i in range(8):
            child_pos = [
                pos[0] + ((i >> 2) & 1) * voxel_scale,
                pos[1] + ((i >> 1) & 1) * voxel_scale,
                pos[2] + (i & 1) * voxel_scale
            ]
            child_idx = generation_recursion(child_pos, voxel_scale // 2)

            if is_block_empty(child_pos, voxel_scale // 2):
                leaf_mask_bit = 1 << (i + 16 + 8)
                descriptor_position_array.append((child_idx, leaf_mask_bit, 0))
            else:
                valid_bit = 1 << (i + 16)
                descriptor_position_array.append((child_idx, 0, valid_bit))

        worst_case_size = len(descriptor_position_array) * 2
        if page_header_counter < worst_case_size:
            page_header_counter = 0x8000
            # Write current info section position to page header [G]

        valid_mask = 0
        leaf_mask = 0
        pointer_data = 0

        for idx in range(len(descriptor_position_array) - 1, -1, -1):
            child_idx, leaf_bit, valid_bit = descriptor_position_array[idx]
            if valid_bit:
                valid_mask |= valid_bit
            if leaf_bit:
                leaf_mask |= leaf_bit

            current_pos = len(descriptor_buffer)
            dist = abs(current_pos - child_idx)

            if dist > MAX_RELATIVE_PTR:
                far_ptr_offset = len(far_pointer_block)
                far_pointer_block.append(child_idx)
                far_pointer_count += 1
                pointer_data |= (1 << (idx * 2))
                pointer_data |= (far_ptr_offset << (idx * 2 + 1))
            elif dist > 0:
                pointer_data |= (dist << (idx * 2))

        descriptor = valid_mask | leaf_mask | pointer_data
        descriptor_buffer.append(descriptor)
        page_header_counter -= 1
        return len(descriptor_buffer) - 1

    generation_recursion([0, 0, 0], oct_dimensions // 2)
    return descriptor_buffer, far_pointer_block
```

### Edge Cases and Pitfalls
- **Precision**: Relative pointers are limited to `0x8000`. If the tree is very deep or sparse, far pointers are required [S1, unofficial].
- **Boundaries**: Page boundaries must be handled to ensure far pointers are correctly resolved [S1, unofficial].
- **Degenerate Input**: Empty grids result in a single root descriptor with no valid children [G].

## Operating characteristics
- **Time Complexity**: $O(N)$, where $N$ is the number of nodes in the octree [G].
- **Memory Complexity**: $O(N)$ for the descriptor buffer, plus overhead for far pointers [G].
- **Performance**: Efficient for sparse data due to compact layout [S1, unofficial].
- **Strengths**: Handles large address spaces with far pointers and maintains compact memory layout [S1, unofficial].
- **Limitations**: Complex pointer management and page boundary handling add overhead [S1, unofficial].
- **When to Use**: Sparse voxel octrees with large spatial extent [S1, unofficial].
- **When Not to Use**: Dense grids or small address spaces where relative pointers suffice [G].

## Background
The method is described in the GitHub repository [voxel-raycaster](https://github.com/MitchellHansen/voxel-raycaster) by Mitchell Hansen [S1, unofficial]. It is part of a hardware-accelerated voxel raycasting implementation [S1, unofficial].

## Sources
[S1] GitHub - MitchellHansen/voxel-raycaster: Hardware accelerated voxel ray ..., https://github.com/MitchellHansen/voxel-raycaster, fetched 2026-10-25 (unofficial)
