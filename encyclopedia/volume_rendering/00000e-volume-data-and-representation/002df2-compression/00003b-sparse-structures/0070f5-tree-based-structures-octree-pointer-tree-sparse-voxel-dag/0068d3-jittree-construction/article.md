# JiTTree Construction
Also called: Just-in-time Tree, JIT Tree, Adaptive Hybrid Data Structure on GPU

## Overview
JiTTree Construction is a method for generating GPU-executable code from a hierarchical volume representation to optimize traversal and data access for sparse volumetric datasets [S1, unofficial]. It solves the problem of inefficient memory access and branch divergence in traditional sparse voxel structures by unrolling the tree traversal logic into a single, optimized kernel at runtime [S1, unofficial]. The generated code contains explicit coordinate comparison statements for internal nodes and direct pointer-based volume bricking for leaf nodes [S1, unofficial].

## How it works
The method consists of two distinct phases: CPU-based tree construction and GPU-based code generation [S1, unofficial].

### Inputs and Outputs
*   **Input:** A volumetric dataset and a chosen optimal brick type representation [S1, unofficial].
*   **Output:** An OpenCL kernel source code string containing the unrolled traversal logic and data access functions [S1, unofficial].

### Data Structures
The core data structure constructed on the CPU is a volumetric array of types used to guide the tree splitting process [S1, unofficial].
1.  **Volumetric Type Array:** An array representing the domain, fed into an algorithm that minimizes entropy with respect to the brick types [S1, unofficial].
2.  **Tree Representation:** A hierarchical structure where:
    *   **Internal Nodes:** Represent split planes (e.g., $x = \text{midX}$, $y = \text{midY}$, $z = \text{midZ}$) used to partition the space into sub-volumes [S1, unofficial].
    *   **Leaf Nodes:** Represent homogeneous regions containing a single brick type and hold pointers for volume bricking [S1, unofficial].

### Algorithm Steps

1.  Initialize a volumetric array of types after choosing the optimal brick type representation [S1, unofficial].
2.  Feed the array into an algorithm that minimizes entropy with respect to the brick types [S1, unofficial].
3.  Test all possible split planes through the volume [S1, unofficial].
4.  Split at the plane providing the solution with the lowest entropy [S1, unofficial].
5.  Recursively apply splitting until each leaf contains only a single type [S1, unofficial].
6.  Construct the tree representation on the CPU [S1, unofficial].
7.  Start a GPU code generator [S1, unofficial].
8.  Recursively traverse the tree representation and build OpenCL code [S1, unofficial].
9.  For internal nodes, build an if/else-statement that compares input coordinates with a split plane to identify traversal direction [S1, unofficial].
10. For leaf nodes, generate a local array holding pointers to do volume bricking with a single brick type [S1, unofficial].
11. Apply Single Branch Optimization: simplify if/else-statements by omitting unnecessary else-clauses, reversing conditions when the if-side is unnecessary, and moving return values to the end of the code [S1, unofficial].
12. Compile constants (brick size, volume size) into the code to allow compiler simplification through partial evaluation [S1, unofficial].
13. If the volume is represented by a single brick, JIT compilation removes bricking code and performs a single lookup into the type of the elemental data structure [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class SplitPlane:
    def __init__(self, axis, position):
        self.axis = axis
        self.position = position

class InternalNode:
    def __init__(self, split_plane, left_child, right_child):
        self.split_plane = split_plane
        self.left_child = left_child
        self.right_child = right_child

class LeafNode:
    def __init__(self, brick_type, is_empty=False):
        self.brick_type = brick_type
        self.is_empty = is_empty

def is_homogeneous(type_array):
    # [G] Standard check if all elements in a 3D array share the same type
    first = type_array[0][0][0]
    return all(type_array[i][j][k] == first for i in range(len(type_array)) for j in range(len(type_array[0])) for k in range(len(type_array[0][0])))

def count_types(type_array):
    # [G] Standard frequency counter for discrete types
    counts = {}
    for i in range(len(type_array)):
        for j in range(len(type_array[0])):
            for k in range(len(type_array[0][0])):
                t = type_array[i][j][k]
                counts[t] = counts.get(t, 0) + 1
    return list(counts.values())

def calculate_entropy(type_counts):
    # [G] Standard Shannon entropy calculation
    total = sum(type_counts)
    if total == 0:
        return 0.0
    entropy = 0.0
    for count in type_counts:
        if count > 0:
            p = count / total
            entropy -= p * math.log2(p)
    return entropy

def split_region(type_array, axis, position):
    # [G] Standard array slicing along a given axis for 3D data
    if axis == 0:
        return type_array[:position], type_array[position:]
    elif axis == 1:
        return [[row[:position] for row in col] for col in type_array], \
               [[row[position:] for row in col] for col in type_array]
    else:
        return [[[voxel[:position] for voxel in row] for row in col] for col in type_array], \
               [[[voxel[position:] for voxel in row] for row in col] for col in type_array]

def build_entropy_tree(type_array):
    # Steps 2-7: Recursive entropy minimization splitting
    if is_homogeneous(type_array):
        return LeafNode(brick_type=type_array[0][0][0])

    best_split = None
    min_entropy = float('inf')

    for axis in range(3):
        dim_size = len(type_array) if axis == 0 else (len(type_array[0]) if axis == 1 else len(type_array[0][0]))
        for pos in range(1, dim_size):
            sub1, sub2 = split_region(type_array, axis, pos)
            ent1 = calculate_entropy(count_types(sub1))
            ent2 = calculate_entropy(count_types(sub2))
            total_ent = ent1 + ent2
            if total_ent < min_entropy:
                min_entropy = total_ent
                best_split = SplitPlane(axis, pos)

    sub1, sub2 = split_region(type_array, best_split.axis, best_split.position)
    return InternalNode(
        split_plane=best_split,
        left_child=build_entropy_tree(sub1),
        right_child=build_entropy_tree(sub2)
    )

def generate_code(code_lines, node):
    # Steps 9-12: Recursive code generation
    if isinstance(node, LeafNode):
        # Generate local array holding pointers for volume bricking with single brick type [S1, unofficial]
        if node.is_empty:
            code_lines.append("return EMPTY;")
        else:
            code_lines.append(f"local_ptr = get_brick_pointers({node.brick_type});")
            code_lines.append(f"return lookup_volume(local_ptr, coords);")
    elif isinstance(node, InternalNode):
        split = node.split_plane
        # Single Branch Optimization: simplify if/else [S1, unofficial]
        if node.left_child.is_empty:
            # Reverse condition, omit else, move return to end [S1, unofficial]
            code_lines.append(f"if (coords[{split.axis}] >= {split.position}) {{")
            generate_code(code_lines, node.right_child)
            code_lines.append(f"}}")
            code_lines.append(f"return EMPTY;")
        elif node.right_child.is_empty:
            code_lines.append(f"if (coords[{split.axis}] < {split.position}) {{")
            generate_code(code_lines, node.left_child)
            code_lines.append(f"}}")
            code_lines.append(f"return EMPTY;")
        else:
            # Standard if/else comparing input coordinates with split plane [S1, unofficial]
            code_lines.append(f"if (coords[{split.axis}] < {split.position}) {{")
            generate_code(code_lines, node.left_child)
            code_lines.append(f"}} else {{")
            generate_code(code_lines, node.right_child)
            code_lines.append(f"}}")

def jit_tree_construction(volume_data, brick_types):
    # Step 1: Initialize volumetric array of types after choosing optimal brick type representation [S1, unofficial]
    type_array = [[[brick_types[v] for v in row] for row in slice] for slice in volume_data]
    
    # Step 8: Construct tree representation on CPU
    tree_root = build_entropy_tree(type_array)
    
    # Step 9: Start GPU code generator
    code = []
    
    # Step 10-12: Recursively traverse tree and build OpenCL code
    generate_code(code, tree_root)
    
    return "\n".join(code)
```

### Parameters and Edge Cases
*   **Compilation Time:** A major limiting factor. Code for larger trees can reach thousands of lines, taking minutes to compile [S1, unofficial].
*   **Hardware Differences:** Nvidia OpenCL compiler allowed unrolling up to several thousands of leaf nodes; Intel OpenCL compiler showed worse results in compile time [S1, unofficial].
*   **Single Brick Volumes:** If the volume is represented by a single brick, JIT compilation removes bricking code and performs a single lookup into the type of the elemental data structure [S1, unofficial].
*   **Constants:** Brick size and volume size are compiled into the code to allow compiler simplification through partial evaluation [S1, unofficial].

## Subtopics

### Single Branch Optimization
A code generation optimization technique used within JiTTree Construction. It simplifies the generated if/else statements by removing unnecessary branches. If one branch of a split is empty or redundant, the condition is reversed or omitted, and the return value is moved to the end of the block [S1, unofficial]. While this improves code readability and debuggability, performance measurements indicated no significant runtime benefit, likely because the OpenCL compiler automatically removes unnecessary branches [S1, unofficial].

## Operating characteristics
*   **Time Complexity (Construction):** The CPU-side tree construction involves recursive entropy minimization, which is computationally expensive as it tests all split planes [S1, unofficial].
*   **Time Complexity (Execution):** Runtime execution is fast, as the tree traversal is unrolled into direct comparisons and array lookups, avoiding pointer chasing and dynamic branching overhead [S1, unofficial].
*   **Memory Complexity:** The generated code size grows with the number of leaf nodes [S1, unofficial].
*   **Strengths:** Execution performance gains from unrolled traversal and low-level code modifications [S1, unofficial].
*   **Limitations:** Long compilation times (minutes for large trees); hardware-dependent compilation performance (Nvidia vs. Intel) [S1, unofficial].
*   **When to Use:** Static volumetric datasets where rendering performance is critical and compilation latency is acceptable [S1, unofficial].
*   **When Not to Use:** Not given in the sources.

## Background
JiTTree Construction was introduced in the thesis *Eine adaptive, hybride Datenstruktur für Volumen Datensätze auf der GPU* (An adaptive, hybrid data structure for volume datasets on the GPU) [S1, unofficial]. The work focuses on leveraging GPU capabilities by generating specialized code for sparse volume traversal, combining the benefits of adaptive spatial decomposition with just-in-time compilation techniques [S1, unofficial].

## Sources
[S1] Eine adaptive, hybride Datenstruktur für Volumen Datensätze auf der GPU, https://doi.org/10.34726/hss.2016.26562, fetched 2026-10-26 (unofficial)
