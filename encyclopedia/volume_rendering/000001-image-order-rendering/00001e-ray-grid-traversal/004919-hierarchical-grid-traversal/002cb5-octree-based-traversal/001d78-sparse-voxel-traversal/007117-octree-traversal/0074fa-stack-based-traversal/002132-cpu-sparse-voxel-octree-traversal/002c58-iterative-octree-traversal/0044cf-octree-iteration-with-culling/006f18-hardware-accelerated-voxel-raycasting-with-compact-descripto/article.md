# Hardware Accelerated Voxel Raycasting with Compact Descriptors

Also called: Compact Descriptor Octree Traversal, Octree Raycasting with Descriptor Buffer

## Overview
This method performs ray traversal of a Sparse Voxel Octree (SVO) by encoding the tree structure into a compact descriptor buffer, allowing the GPU to traverse the hierarchy without fetching individual node pointers [S1, unofficial]. It builds on [Octree Iteration with Culling](11319-octree-iteration-with-culling.md) by replacing the CPU-driven stack management with a hardware-friendly, bit-packed traversal state that minimizes memory bandwidth [S1, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
- Ray origin ($O$) and direction ($D$) in world space [S1, unofficial].
- Octree dimensions ($N$), assumed to be a power of two [S1, unofficial].
- Compact descriptor buffer containing the SVO structure [S1, unofficial].
- Voxel data buffer containing density/color values [S1, unofficial].

**Outputs:**
- Hit position, normal, and material data, or a failure status [S1, unofficial].

### Data Structures
The method relies on specific lookup tables and state structures defined in the source implementation [S1, unofficial].

**Lookup Tables:**
Two constant arrays of 8 `uint8_t` values are used for bit manipulation during traversal [S1, unofficial]:
1. `mask_8`: Maps child index (0-7) to a single bit mask.
   $$ \text{mask\_8} = \{0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80\} $$
2. `count_mask_8`: Maps child index (0-7) to a cumulative count mask (used for calculating offsets) [S1, unofficial].
   $$ \text{count\_mask\_8} = \{0x01, 0x03, 0x07, 0x0F, 0x1F, 0x3F, 0x7F, 0xFF\} $$

**Traversal State:**
The state is maintained in a stack-like structure to handle the hierarchy [S1, unofficial]:
- `idx_stack`: Array storing the bit mask of the current child index at each scale level.
- `parent_stack`: Array storing the descriptor value (or parent pointer) for each level.
- `parent_stack_index`: Array storing the index offset into the child descriptor array for each level.
- `scale`: Current depth level in the octree.
- `parent_stack_position`: Pointer to the current top of the stack.
- `oct_pos`: Current voxel position in the grid.
- `jump_power`: Distance multiplier for stepping through the grid, derived from the current scale [S1, unofficial].

### Algorithm Steps
1. **Initialization**:
   - Calculate `delta_t`, the distance to cross one voxel in each axis:
     $$ \Delta t_x = \frac{1.0}{|D_x|}, \quad \Delta t_y = \frac{1.0}{|D_y|}, \quad \Delta t_z = \frac{1.0}{|D_z|} $$
   - Determine `voxel_step` direction:
     $$ \text{voxel\_step}_x = \begin{cases} 1 & \text{if } D_x > 0 \\ -1 & \text{if } D_x < 0 \\ 0 & \text{otherwise} \end{cases} $$
     (Similarly for $y, z$) [S1, unofficial].
   - Calculate initial intersection distances to the first voxel boundary:
     $$ t_x = \Delta t_x \cdot ( \lceil O_x \rceil - O_x ) \cdot \text{voxel\_step}_x $$
     (Similarly for $y, z$) [S1, unofficial].
   - Correct for sign mirroring if $t < 0$:
     $$ t_x = t_x - \Delta t_x \cdot \text{step}(t_x < 0) $$
     (Similarly for $y, z$) [S1, unofficial].
   - Initialize `jump_power`:
     $$ \text{jump\_power} = 1 \ll (\log_2(N) - \text{scale}) $$
     (The source notes the logarithmic relation; the bit shift is standard for power-of-two grid scaling) [S1, unofficial][G].
   - Initialize `oct_pos` to the floor of the ray origin [G].

2. **Main Traversal Loop**:
   While `scale` $\ge 0$:
   a. **Determine Face Crossed**:
      Find the axis with the minimum intersection distance:
      $$ \text{face\_mask}_x = (t_x \le \min(t_y, t_z)) $$
      (Similarly for $y, z$) [S1, unofficial].
   b. **Update Intersection Distances**:
      $$ t_x = t_x + \Delta t_x \cdot |\text{face\_mask}_x| $$
      (Similarly for $y, z$) [S1, unofficial].
   c. **Step Voxel Position**:
      $$ \text{voxel\_pos} = \text{voxel\_pos} + \text{voxel\_step} \cdot \text{face\_mask} \cdot \text{jump\_power} $$
      [S1, unofficial].
   d. **Update Index Stack**:
      XOR the current scale's index stack with the mask corresponding to the crossed face:
      $$ \text{idx\_stack}[\text{scale}] \oplus= \text{this\_face\_mask} $$
      Where `this_face_mask` is `idx_set_x_mask`, `idx_set_y_mask`, or `idx_set_z_mask` depending on the axis [S1, unofficial].
   e. **Check Validity**:
      Retrieve the parent descriptor and check if the child indicated by `idx_stack[scale]` exists:
      $$ \text{is\_valid} = (\text{parent\_stack}[\text{parent\_stack\_position}] \gg 16) \& \text{mask\_8}[\text{idx\_stack}[\text{scale}]] $$
      [S1, unofficial].
   f. **Handle Invalid or Leaf**:
      If `!is_valid` or `scale` is 0 (leaf):
      - If invalid, pop the stack:
        $$ \text{jump\_power} *= 2 $$
        $$ \text{scale}-- $$
        $$ \text{parent\_stack\_position}-- $$
        Update `current_descriptor` from `parent_stack` [S1, unofficial].
      - If valid and not leaf, traverse down:
        $$ \text{jump\_power} /= 2 $$
        $$ \text{scale}++ $$
        [S1, unofficial].
   g. **Descent Logic (if valid and not leaf)**:
      - Calculate child count offset:
        $$ \text{count} = \text{count\_bits}((\text{uint8\_t})(\text{parent\_stack}[\text{parent\_stack\_position}] \gg 16) \& \text{count\_mask\_8}[\text{idx\_stack}[\text{scale}]]) - 1 $$
        [S1, unofficial].
      - Update parent stack index for next level:
        $$ \text{parent\_stack\_index}[\text{parent\_stack\_position} + 1] = \text{parent\_stack\_index}[\text{parent\_stack\_position}] + \text{count} $$
        [G].
      - Update `oct_pos` based on the child index bits:
        If the x-bit of the child index is set:
        $$ \text{oct\_pos}_x += \text{jump\_power} / 2 $$
        $$ \text{idx\_stack}[\text{scale}] |= \text{idx\_set\_x\_mask} $$
        (Repeat for y and z axes) [S1, unofficial].
   h. **Sample Voxel Data**:
      Fetch data at `voxel_pos`. If `voxel_data != 0`, return hit [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def traverse_ray(O, D, oct_dimensions, descriptor_buffer, voxel_buffer):
    # Initialization
    delta_t = 1.0 / abs(D)  # [G]
    voxel_step = sign(D)    # [S1, unofficial]
    intersection_t = delta_t * (ceil(O) - O) * voxel_step  # [S1, unofficial]
    # Correct negative t
    intersection_t -= delta_t * (intersection_t < 0.0)  # [S1, unofficial]
    
    scale = 0
    parent_stack_position = 0
    jump_power = 1 << (log2(oct_dimensions) - scale)  # [S1, unofficial][G]
    oct_pos = floor(O)  # [G]
    idx_stack = [0] * oct_dimensions  # [G]
    parent_stack = [0] * oct_dimensions  # [G]
    parent_stack_index = [0] * oct_dimensions  # [G]
    parent_stack[0] = descriptor_buffer[0]  # [G]
    
    while scale >= 0:
        # Determine face crossed
        face_mask = [intersection_t[i] <= min(intersection_t) for i in range(3)]  # [S1, unofficial]
        
        # Update intersection distances
        intersection_t += delta_t * [abs(f) for f in face_mask]  # [S1, unofficial]
        
        # Step voxel position
        voxel_pos = oct_pos + voxel_step * face_mask * jump_power  # [S1, unofficial]
        
        # Update index stack
        idx_stack[scale] ^= face_mask  # [S1, unofficial]
        
        # Check validity
        is_valid = (parent_stack[parent_stack_position] >> 16) & mask_8[idx_stack[scale]]  # [S1, unofficial]
        
        if not is_valid:
            # Pop stack
            jump_power *= 2
            scale -= 1
            parent_stack_position -= 1
            continue
            
        # Traverse down if not leaf
        if scale < log2(oct_dimensions) - 1:
            jump_power /= 2
            scale += 1
            
            # Calculate child count offset
            count = bin((parent_stack[parent_stack_position] >> 16) & count_mask_8[idx_stack[scale]]).count('1') - 1  # [S1, unofficial]
            
            # Update parent stack index
            parent_stack_index[parent_stack_position + 1] = parent_stack_index[parent_stack_position] + count  # [G]
            
            # Update oct_pos based on child index bits
            if idx_stack[scale] & 1: oct_pos.x += jump_power / 2
            if idx_stack[scale] & 2: oct_pos.y += jump_power / 2
            if idx_stack[scale] & 4: oct_pos.z += jump_power / 2
            
        # Sample voxel data
        voxel_data = voxel_buffer[voxel_pos]
        if voxel_data != 0:
            return voxel_pos, voxel_data  # [S1, unofficial]
```

### Parameters
- `jump_power`: Initial jump multiplier based on octree depth and current scale [S1, unofficial].
- `intersection_t`: Distance to the next voxel boundary intersection on each axis [S1, unofficial].

### Edge Cases and Pitfalls
- **Far Pointers**: When the relative distance exceeds `0x8000`, far pointers are used. The descriptor is ORed with `far_bit_mask` and the relative distance to the far pointer block [S1, unofficial].
- **Precision**: Floating point precision issues may arise near voxel boundaries; the sign correction step is critical for robustness [S1, unofficial].
- **Empty Branches**: The validity check handles empty branches by popping the stack, ensuring no invalid memory accesses occur [S1, unofficial].

## Operating characteristics
Not given in the sources.

## Background
This method is derived from the "voxel-raycaster" project by Mitchell Hansen [S1, unofficial]. It represents an implementation of hardware-accelerated raycasting techniques specifically tailored for sparse voxel octrees, leveraging GPU capabilities for efficient traversal [S1, unofficial].

## Sources
[S1] GitHub - MitchellHansen/voxel-raycaster: Hardware accelerated voxel ray ..., https://github.com/MitchellHansen/voxel-raycaster, fetched 2026-10-25 (unofficial)
