# JiTTree Construction


## Overview
JiTTree Construction generates GPU-executable OpenCL code from a hierarchical volume representation built on the CPU [S1, unofficial]. It unrolls tree traversal logic into a single kernel by generating conditional statements for internal nodes and direct lookup code for leaf nodes [S1, unofficial]. The method embeds constants like brick and volume sizes into the generated code to enable compiler partial evaluation [S1, unofficial].

## How it works
**Inputs:**
1. A volumetric dataset.
2. A chosen "brick type" representation (a discrete set of data types used to represent local volume content) [S1, unofficial].

**Outputs:**
1. A compiled OpenCL kernel containing the unrolled traversal logic [S1, unofficial].
2. The kernel contains embedded constants (brick size, volume size) and data pointers [S1, unofficial].

**Data Structures:**
1. **Volumetric Array of Types:** An initial array representing the volume, where each element is assigned a type from the chosen brick type set [S1, unofficial].
2. **Entropy-Minimized Tree:** A hierarchical structure built by recursively splitting the volumetric array to minimize the entropy of brick types in the resulting sub-volumes [S1, unofficial]. The recursion stops when each leaf contains only a single type [S1, unofficial].

**Algorithm Steps:**
1. Initialize a volumetric array of types after choosing the optimal brick type representation [S1, unofficial].
2. Construct the tree representation on the CPU by recursively evaluating all possible split planes and selecting the one that yields the lowest combined entropy of brick types in the resulting sub-volumes [S1, unofficial]. Recursion stops when each leaf contains only a single type [S1, unofficial].
3. Start a GPU code generator [S1, unofficial].
4. Recursively traverse the constructed tree to build OpenCL code [S1, unofficial].
5. For internal nodes, generate an `if/else` statement that compares input coordinates with a split plane to identify the traversal direction [S1, unofficial].
6. For leaf nodes, generate a local array holding pointers to perform volume bricking with a single brick type [S1, unofficial].
7. Apply single-branch optimizations to simplify `if/else` statements [S1, unofficial].
8. Compile constants (brick size, volume size) into the code to allow compiler simplification through partial evaluation [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def jit_tree_construct(volume_data, brick_types):
    # Step 1: Initialize a volumetric array of types after choosing the optimal brick type representation
    type_array = [brick_types[voxel] for voxel in volume_data]
    
    # Step 2: Construct the tree representation on the CPU
    tree = build_entropy_tree(type_array)
    
    # Step 3: Start a GPU code generator
    # Step 4: Recursively traverse the tree representation and build OpenCL code
    kernel_code = generate_kernel(tree)
    
    # Step 7: Apply single-branch optimizations
    kernel_code = simplify_branches(kernel_code)
    
    # Step 8: Compile constants (brick size, volume size) into the code
    kernel_code = embed_constants(kernel_code, brick_size=64, volume_size=512)
    
    return kernel_code

def build_entropy_tree(data):
    # Recursively split data to minimize entropy of brick types
    if len(set(data)) == 1:
        return LeafNode(brick_type=data[0])
    
    best_split = None
    min_entropy = float('inf')
    
    # The algorithm tries all possible split planes through the volume
    for plane in all_possible_split_planes(data):
        left_data, right_data = split_data(data, plane)
        entropy = calculate_entropy(left_data) + calculate_entropy(right_data)
        if entropy < min_entropy:
            min_entropy = entropy
            best_split = plane
            
    left_data, right_data = split_data(data, best_split)
    left_tree = build_entropy_tree(left_data)
    right_tree = build_entropy_tree(right_data)
    return InternalNode(split_plane=best_split, left=left_tree, right=right_tree)

def generate_kernel(node):
    # Recursively generate OpenCL code
    if node.is_leaf():
        # Leaf node code: generate a local array holding pointers to do volume bricking with a single brick type
        code = f"local_ptr = get_pointer_to_brick_data({node.brick_type});\nreturn lookup_volume_bricks(local_ptr, input_coords);"
        return code
    else:
        # Internal node code: if/else-statement compares input coordinates with a split plane to identify traversal direction
        condition = f"{node.split_plane.axis} < {node.split_plane.value}"
        true_code = generate_kernel(node.left)
        false_code = generate_kernel(node.right)
        code = f"if ({condition}) {{\n{true_code}\n}} else {{\n{false_code}\n}}"
        return code

def simplify_branches(code):
    # Simplifications of if/else-statements: omit else if unnecessary, reverse condition if if-side unnecessary, move return to end
    # Not given in the sources.
    return code

def embed_constants(code, brick_size, volume_size):
    # Compile constants into the code to allow compiler simplification through partial evaluation
    return code.replace("BRICK_SIZE", str(brick_size)).replace("VOLUME_SIZE", str(volume_size))

def all_possible_split_planes(data):
    # Not given in the sources.
    return []

def split_data(data, plane):
    # Not given in the sources.
    return [], []

def calculate_entropy(data):
    # Standard Shannon entropy calculation
    counts = {k: data.count(k) for k in set(data)}
    probs = [c / len(data) for c in counts.values()]
    return -sum(p * (2.0 ** p) for p in probs)
```

**Parameters:**
- **Brick Types:** The set of discrete data types used to represent volume content. The choice affects the tree structure and entropy [S1, unofficial].
- **Volume Size:** Embedded into the kernel for compiler optimization [S1, unofficial].
- **Brick Size:** Embedded into the kernel for compiler optimization [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Compilation Time:** OpenCL compilation time is a significant limiting factor. Code for larger trees can reach thousands of lines, taking minutes to compile [S1, unofficial].
- **Hardware Variance:** Nvidia OpenCL compilers can handle unrolling up to several thousand leaf nodes, while Intel compilers show worse results in terms of compile time [S1, unofficial].
- **Single Brick Volumes:** If the volume is represented by a single brick, the JIT compilation completely removes bricking code and performs a single lookup into the type of the elemental data structure [S1, unofficial].

## Subtopics

### Single Branch Optimization
A code generation optimization that simplifies `if/else` statements in the tree traversal logic [S1, unofficial]. If an `else` branch is unnecessary, it is omitted [S1, unofficial]. If the `if`-side is unnecessary, the condition is reversed and the return value is moved to the end of the code block [S1, unofficial]. Measuring performance showed no benefits, likely because the OpenCL compiler automatically removes unnecessary branches, but the simplification is applied for debug purposes to make the code shorter and easier to read [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Construction time is dominated by CPU-side tree building (entropy minimization) and GPU-side code generation [S1, unofficial]. OpenCL compilation time is a significant limiting factor, taking minutes for large trees [S1, unofficial].
- **Memory Complexity:** The generated kernel code size scales with the number of nodes in the tree, reaching thousands of lines for larger volumes [S1, unofficial].
- **Performance:** The approach unrolls traversal into a single kernel, embedding constants like brick and volume sizes to enable compiler partial evaluation [S1, unofficial]. Nvidia OpenCL compilers can handle unrolling up to several thousand leaf nodes, while Intel compilers show worse compile time results [S1, unofficial].
- **Strengths:** Compiler optimizations via embedded constants; simplified leaf access for single-type bricks [S1, unofficial].
- **Limitations:** Long compilation times; hardware variance in compiler performance [S1, unofficial].
- **When to Use:** Not given in the sources.
- **When Not to Use:** Not given in the sources.

## Background
JiTTree Construction was proposed in the context of adaptive, hybrid data structures for volume datasets on the GPU [S1, unofficial]. It leverages the Just-In-Time (JIT) compilation capabilities of OpenCL to generate optimized traversal code from a CPU-constructed tree [S1, unofficial].

## Sources
[S1] Eine adaptive, hybride Datenstruktur für Volumen Datensätze auf der GPU, https://doi.org/10.34726/hss.2016.26562, fetched 2026-10-26 (unofficial)
