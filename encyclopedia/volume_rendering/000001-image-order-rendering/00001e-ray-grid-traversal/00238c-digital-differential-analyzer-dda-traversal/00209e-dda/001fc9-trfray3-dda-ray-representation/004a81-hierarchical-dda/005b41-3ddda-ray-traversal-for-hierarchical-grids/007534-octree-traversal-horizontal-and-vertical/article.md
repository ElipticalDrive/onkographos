# Octree Traversal (Horizontal and Vertical)
Also called: 3DDDA Octree Traversal

## Overview
This method defines the traversal logic for hierarchical octree structures using the 3DDDA ray representation [S1]. It solves the problem of efficiently navigating a sparse, multi-resolution volume representation by distinguishing between movement within a single node (horizontal traversal) and movement between nodes of different levels (vertical traversal) [S1]. It sets itself apart from simple cell decomposition by introducing vertical descent and ascent mechanisms that utilize 3DDDA state variables, while reusing the horizontal traversal logic unchanged [S1].

## How it works
The method relies on the 3DDDA ray representation [Parent](16833-3ddda-ray-traversal-for-hierarchical-grids.md). It operates on an octree where nodes are classified as HETERO-BRANCH, HETERO-LEAF, or HOMO [S1].

### Data Structures
*   **Node Numbering**: Octants within a node are ordered systematically following Yamaguchi et al. [S1]. Each digit of the binary node number corresponds to a cell index in the cell decomposition [S1]. For a single node, there are exactly two octants in each principal direction ($x, y, z$) [S1]. The indices satisfy $0 \leq i, j, k \leq 1$ [S1].
*   **Pointer Array**: An array `POINTER` stores pointers to child nodes [S1].
*   **Working Array**: A short working array of length equal to the number of levels in the tree [S1]. It stores pointers recorded during descent to facilitate ascent [S1].
*   **3DDDA State Variables**: Control terms (distance to next grid plane) [S1], inverse slopes (reciprocals of ray direction components) [S1], and octant size (current voxel size at the current level) [S1].

### Algorithm Steps

1.  **Horizontal Traversal (Intra-node)**:
    *   Traverse octants within the current node exactly as in a simple cell-decomposed structure [S1].
    *   When moving from one cell to an adjacent cell, update exactly one of the three indices ($i, j, k$) [S1].
    *   The new octant number is derived directly from the updated indices [S1].
    *   **Termination**: Horizontal traversal terminates when any index overflows or underflows (i.e., becomes $<0$ or $>1$), indicating the ray has left the current node [S1].

2.  **Vertical Traversal (Descent)**:
    *   Triggered when 3DDDA identifies a HETERO-BRANCH node [S1].
    *   Suspend 3DDDA execution [S1].
    *   Traverse downwards until a HETERO-LEAF or HOMO node is reached [S1].
    *   Determine the child node to enter using the current 3DDDA byproducts: control terms, inverse slopes, and octant size [S1].
    *   **State Update**: On each vertical movement from one level to the next, multiply or divide the relevant state variables by two. This is performed using fixed-point arithmetic [S1].
    *   Record the pointer from the `POINTER` array into the working array at the current level index [S1].

3.  **Vertical Traversal (Ascent)**:
    *   Triggered when horizontal traversal terminates due to index overflow/underflow [S1].
    *   Ascend the tree to identify the adjacent node [S1].
    *   Use the working array (populated during descent) to retrieve the correct parent pointers. The pointers are not linked backwards in the tree structure itself, so the working array is essential [S1].
    *   Resume 3DDDA execution in the new node [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def traverse_octree(ray_origin, ray_direction, root_node, tree_levels):
    # Initialize 3DDDA state variables [G: standard 3DDDA initialization]
    # control_terms: distance to next grid plane along each axis
    # inverse_slopes: reciprocal of ray direction components
    # octant_size: side length of the current node
    control_terms = [0.0, 0.0, 0.0]
    inverse_slopes = [1.0 / ray_direction[i] if ray_direction[i] != 0 else float('inf') for i in range(3)]
    octant_size = root_node.size
    current_node = root_node
    current_level = 0
    pointer_stack = [None] * tree_levels  # Working array for ascent [S1]

    while current_node is not None:
        # --- Horizontal Traversal ---
        # Indices for the 2x2x2 octants within the current node [S1]
        i, j, k = 0, 0, 0

        while True:
            # Process current octant (i, j, k) [G: standard voxel processing]
            octant_index = (i << 2) | (j << 1) | k
            # process_voxel(current_node, octant_index, control_terms, inverse_slopes, octant_size)

            # Advance 3DDDA state to next cell [G: standard 3DDDA step]
            # Find which axis has the smallest control term
            min_axis = 0
            if control_terms[1] < control_terms[min_axis]: min_axis = 1
            if control_terms[2] < control_terms[min_axis]: min_axis = 2

            # Update control term and index for the chosen axis
            control_terms[min_axis] += octant_size * inverse_slopes[min_axis]
            if min_axis == 0: i += 1
            elif min_axis == 1: j += 1
            else: k += 1

            # Check for horizontal exit (overflow/underflow) [S1]
            if i < 0 or i > 1 or j < 0 or j > 1 or k < 0 or k > 1:
                break  # Horizontal traversal terminated

        # --- Vertical Traversal Decision ---
        # Check if current node is a HETERO-BRANCH [S1]
        if current_node.type == 'HETERO_BRANCH':
            # Suspend 3DDDA execution [S1]
            # Record pointer for ascent [S1]
            pointer_stack[current_level] = current_node.pointer
            # Determine child using 3DDDA byproducts [S1]
            child_index = determine_child(control_terms, inverse_slopes, octant_size)
            # Move down
            current_node = current_node.children[child_index]
            current_level += 1
            # Update state variables (fixed-point mult/div by two) [S1]
            control_terms = update_state_vertical(control_terms, descent=True)
            inverse_slopes = update_state_vertical(inverse_slopes, descent=True)
            octant_size = update_state_vertical(octant_size, descent=True)
        else:
            # Horizontal exit occurred, must ascend [S1]
            if current_level == 0:
                break  # Reached root, ray is done
            # Retrieve parent pointer from working array [S1]
            parent_pointer = pointer_stack[current_level - 1]
            current_node = parent_pointer.parent
            current_level -= 1
            # Update state variables for ascent [S1]
            control_terms = update_state_vertical(control_terms, descent=False)
            inverse_slopes = update_state_vertical(inverse_slopes, descent=False)
            octant_size = update_state_vertical(octant_size, descent=False)
            # Determine adjacent sibling to enter next [G: standard sibling search]
            # (Implementation details omitted as sources do not specify exact sibling selection logic)
            # The ray re-enters the parent at the correct exit face.
            # Indices are reset to the exit face and horizontal traversal continues.
            pass # Loop continues to process horizontal traversal in new node

def determine_child(control_terms, inverse_slopes, octant_size):
    # Use 3DDDA byproducts to determine which child to enter [S1]
    # [G: Standard logic compares control_terms against octant_size/2 or uses sign of direction]
    # Returns integer 0-7
    return 0

def update_state_vertical(state, descent):
    # Multiply or divide by two on each vertical movement using fixed-point arithmetic [S1]
    if descent:
        return state / 2.0  # [G: Fixed-point division by two is a right bit shift]
    else:
        return state * 2.0  # [G: Fixed-point multiplication by two is a left bit shift]
```

### Parameters and Edge Cases
*   **Fixed-Point Arithmetic**: Multiplication/division by two during vertical traversal is implemented as bit shifts to avoid floating-point operations [S1].
*   **Precision**: The method avoids floating-point division or multiplication during horizontal traversal [S1].
*   **Node Types**: The algorithm distinguishes between HETERO-BRANCH (requires descent), HETERO-LEAF (leaf with data), and HOMO (uniform) nodes [S1].
*   **Boundary Handling**: Horizontal traversal explicitly checks for index overflow/underflow ($<0$ or $>1$) to detect node exit [S1]. The working array must be pre-allocated to `tree_levels` to prevent index errors during ascent [S1].

## Operating characteristics
*   **Complexity**: Horizontal traversal is identical to simple cell decomposition, requiring no modifications to 3DDDA [S1]. Vertical traversal adds overhead for descent/ascent but avoids expensive floating-point operations by using fixed-point arithmetic [S1].
*   **Performance**: Initial experiments on a VAX 11/750 showed significant optimization potential by removing subroutine calls and using integer logic [S1].
*   **Strengths**: Efficient traversal of hierarchical structures; avoids floating-point division/multiplication in the main loop [S1].
*   **Limitations**: Requires maintaining a working array for ascent; complex logic for determining child nodes during descent [S1].

## Background
The method was proposed by Yamaguchi et al. [S1]. It was implemented in FORTRAN 77 and tested on a Digital Equipment Corporation VAX 11/750 [S1]. The systematic ordering of octants was adopted from Yamaguchi et al. [S1].

## Sources
[S1] Arts: Accelerated ray-tracing system, https://ieeexplore.ieee.org/abstract/document/4056861/, fetched 2026-10-25
