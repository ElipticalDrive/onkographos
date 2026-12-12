# JiTTree Construction
Also called: Just-in-time Tree Construction, JIT Tree

## Overview
JiTTree Construction is a method for generating GPU-executable code from a sparse voxel tree representation to accelerate volume rendering [S1, unofficial]. It solves the problem of inefficient tree traversal on GPUs by unrolling the hierarchical structure into a single kernel function where each node becomes a conditional branch [S1, unofficial]. It moves the traversal decision logic from runtime data structures to static compiled code, reducing dynamic branching overhead, though leaf nodes still use pointer arrays for volume bricking [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A constructed sparse voxel tree (typically a kd-tree or octree) where leaf nodes contain a single "brick type" (homogeneous data) [S1, unofficial].
*   **Output:** A single OpenCL kernel source code string representing the entire tree traversal logic [S1, unofficial].

**Data Structures:**
The method operates on a tree representation constructed on the CPU [S1, unofficial]. Tree nodes are categorized as:
1.  **Internal Nodes:** Store split planes used to partition the volume [S1, unofficial].
2.  **Leaf Nodes:** Represent homogeneous volumes (bricks) of a single data type and store a local array holding pointers for volume bricking [S1, unofficial].

**Steps:**
1.  **Initialization:** Initialize a volumetric array of types after choosing the optimal brick type representation [S1, unofficial].
2.  **Tree Construction:** Feed the type array into an entropy minimization algorithm on the CPU [S1, unofficial]. The algorithm tries all possible split planes through the volume and splits when the resulting two sub-volumes provide the solution with the lowest entropy [S1, unofficial]. The splitting is recursively applied until each leaf contains only a single type [S1, unofficial].
3.  **Code Generation Start:** Initiate a GPU code generator targeting OpenCL [S1, unofficial].
4.  **Recursive Traversal and Code Emission:** Recursively traverse the CPU-side tree representation to build the OpenCL code [S1, unofficial]:
    *   **For Internal Nodes:** Generate an `if/else` statement [S1, unofficial]. The code compares input coordinates with the split plane to identify the traversal direction [S1, unofficial].
    *   **For Leaf Nodes:** Generate a local array holding pointers to perform volume bricking with the single brick type associated with that leaf [S1, unofficial].
5.  **Optimization (Single Branch):** Apply simplifications to the generated `if/else` statements [S1, unofficial]:
    *   Omit `else` statements if the `if` branch is exhaustive or returns early [S1, unofficial].
    *   Reverse conditions if the `if` side is unnecessary, moving the return value to the end of the block [S1, unofficial].
    *   Compile constants (brick size, volume size) into the code to enable compiler partial evaluation [S1, unofficial].
    *   If the volume consists of a single brick, remove all bricking code and replace it with a single lookup into the elemental data structure type [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Node:
    def __init__(self, is_leaf, split_plane=None, left_child=None, right_child=None, brick_type=None, brick_size=0):
        self.is_leaf = is_leaf
        self.split_plane = split_plane
        self.left_child = left_child
        self.right_child = right_child
        self.brick_type = brick_type
        self.brick_size = brick_size

def get_voxel_type(x, y, z, data_array):
    return data_array[x][y][z]

def minimize_entropy_tree(type_array):
    if len(set(type_array)) == 1:
        return Node(is_leaf=True, brick_type=type_array[0], brick_size=len(type_array))
    best_split = find_split_plane_minimizing_entropy(type_array)
    left, right = split_volume(type_array, best_split)
    return Node(is_leaf=False, split_plane=best_split,
                left_child=minimize_entropy_tree(left),
                right_child=minimize_entropy_tree(right))

def get_brick_pointers(brick_type):
    return allocate_array_of_pointers(brick_type)

def sample_brick(pointers, coordinates):
    return pointers[map_coordinates_to_index(coordinates)]

def insert_constants(code_lines, brick_size, volume_size):
    return [line.replace("BRICK_SIZE", str(brick_size)).replace("VOLUME_SIZE", str(volume_size)) for line in code_lines]

def generate_jit_code(node, indent):
    lines = []
    pad = "    " * indent
    if node.is_leaf:
        # Leaf node: generate local array holding pointers for single brick type
        lines.append(f"{pad}local_ptr[{node.brick_size}] = get_brick_pointers({node.brick_type});")
        lines.append(f"{pad}return sample_brick(local_ptr, coordinates);")
    else:
        axis = node.split_plane.axis
        mid = node.split_plane.value
        coord = f"coord_{axis}"
        if node.left_child is None:
            # Single branch: reverse condition, omit else, move return to end
            lines.append(f"{pad}if ({coord} >= {mid}):")
            lines.extend(generate_jit_code(node.right_child, indent + 1))
            lines.append(f"{pad}return EMPTY;")
        elif node.right_child is None:
            # Single branch: omit else
            lines.append(f"{pad}if ({coord} < {mid}):")
            lines.extend(generate_jit_code(node.left_child, indent + 1))
            lines.append(f"{pad}return EMPTY;")
        else:
            # Internal node: if/else comparing input coordinates with split plane
            lines.append(f"{pad}if ({coord} < {mid}):")
            lines.extend(generate_jit_code(node.left_child, indent + 1))
            lines.append(f"{pad}else:")
            lines.extend(generate_jit_code(node.right_child, indent + 1))
    return lines

def build_jit_tree(volume_bounds, data_array):
    # 1. Initialize volumetric array of types after choosing optimal brick type representation
    type_array = [get_voxel_type(x, y, z, data_array) for x, y, z in volume_bounds]
    # 2. Construct tree on CPU via entropy minimization
    tree_root = minimize_entropy_tree(type_array)
    # 3. Start GPU code generator
    code = ["kernel void jit_render(global float* out) {"]
    code.extend(generate_jit_code(tree_root, 1))
    code.append("}")
    # 4. Compile constants (brick size, volume size) into code for partial evaluation
    code = insert_constants(code, brick_size=64, volume_size=512)
    return "\n".join(code)
```

**Parameters:**
*   **Brick Type:** The data type stored in leaf nodes (e.g., float, uint8) [S1, unofficial].
*   **Split Plane Strategy:** Entropy minimization is used to determine split locations [S1, unofficial].
*   **Compiled Constants:** Brick size and volume size are baked into the generated code to enable partial evaluation [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Compilation Time:** OpenCL compilation time is a significant limiting factor [S1, unofficial]. Code for larger trees can reach thousands of lines, taking minutes to compile [S1, unofficial].
*   **Compiler Variance:** Nvidia OpenCL compilers allowed unrolling up to several thousands of leaf nodes, while Intel OpenCL compilers showed worse compile time results [S1, unofficial].
*   **Single Brick Volumes:** If the volume is represented by a single brick, the JIT compilation completely removes bricking code and performs a single lookup into the type of the elemental data structure [S1, unofficial].

## Subtopics

### Single Branch Optimization
A code generation optimization technique where `if/else` statements in the tree traversal are simplified [S1, unofficial]. If the `else` branch is unnecessary, it is omitted [S1, unofficial]. If the `if` branch is unnecessary, the condition is reversed and the `else` is omitted, moving the return value to the end of the code block [S1, unofficial]. While this makes the code shorter and easier to read, performance measurements showed no benefit, likely because the OpenCL compiler removes unnecessary branches automatically [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** CPU construction time is dominated by the entropy minimization algorithm and recursive traversal for code generation [S1, unofficial]. Rendering time is fast post-compilation due to unrolled code, but high compilation latency offsets this benefit [S1, unofficial].
*   **Memory Complexity:** Generated code size scales with the number of nodes in the tree, reaching thousands of lines for large volumes [S1, unofficial].
*   **Strengths:** Unrolled traversal avoids dynamic branching overhead; partial evaluation simplifies constant-based logic; no dynamic memory allocation during rendering [S1, unofficial].
*   **Limitations:** High OpenCL compilation latency; code size becomes unwieldy for very large trees; compiler-dependent performance [S1, unofficial].
*   **When to use:** Suitable for static volumes where the tree structure does not change frequently, allowing compilation cost to amortize over many render frames [S1, unofficial].
*   **When not to use:** Unsuitable for highly dynamic volumes requiring frequent tree updates or rapid iteration due to compilation delays [S1, unofficial].

## Background
JiTTree Construction was introduced in a thesis on adaptive, hybrid data structures for volume datasets on the GPU [S1, unofficial]. It leverages Just-In-Time (JIT) compilation techniques to generate optimized OpenCL kernels from sparse voxel tree representations, with evaluations performed on Nvidia and Intel hardware [S1, unofficial].

## Sources
[S1] Eine adaptive, hybride Datenstruktur für Volumen Datensätze auf der GPU, https://doi.org/10.34726/hss.2016.26562, fetched 2026-10-26 (unofficial)
