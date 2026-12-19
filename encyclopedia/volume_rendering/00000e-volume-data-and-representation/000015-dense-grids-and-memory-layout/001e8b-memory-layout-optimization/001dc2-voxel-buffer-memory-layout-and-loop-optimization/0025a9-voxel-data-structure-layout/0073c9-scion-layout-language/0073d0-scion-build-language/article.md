# Scion Build Language

Also called: Build specification

## Overview
The Scion Build Language is a declarative language for specifying the transformation from logical trees to physical representations [S1]. It defines the constructor: how to populate physical storage from a logical term [S1]. It serves as the counterpart to the Scion Layout Language, which defines the destructor (physical → logical) [S1]. Together, they express a bidirectional mapping between logical and physical representations [S1]. What sets it apart from its siblings is its explicit control over memory materialization order (preorder/postorder) and its ability to compute relative offsets and pack auxiliary metadata directly into reference types during construction [S1]. Unlike single-phase construction methods that build specialized layouts directly during tree construction, Scion adopts a two-phase approach, treating the logical tree as immutable input to cleanly separate topology optimization from physical layout optimization [S1].

## How it works

### Inputs and Outputs
*   **Input:** A logical tree structure (Abstract Data Type) assumed to be fixed and immutable [S1].
*   **Output:** A physical memory layout populated according to the build specification and the corresponding layout definition [S1].

### Data Structures
The language operates on terms within a recursive Algebraic Data Type (ADT) [S1]. Key internal concepts include:
*   **Reference (`this`):** A unique identifier for the current term, typically an index into a contiguous array [S1].
*   **Variant Signatures:** Declarations containing the original fields from the logical ADT [S1].
*   **Indirect Groups:** Arrays of data (e.g., primitives) stored separately from node headers [S1].

### Syntax and Primitives

#### 1. Node Declaration
A build block declares the layout order and the variant signature [S1].
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
build NodeName[order=pre] {
    build VariantSignature {
        # Body
    }
}
```
*   `order=pre`: Emits the parent node before recursively visiting children [S1].
*   `order=post`: Emits the parent node after all descendants have been visited [S1].
*   Note: `order` affects only memory layout, not dependency resolution [S1].

#### 2. Field Construction
*   **Copy:** `build field_name` copies a field from the logical tree to the physical storage [S1].
*   **Literal Assignment:** `build field_name = value` stores a literal value (e.g., discriminant tags) [S1].
*   **Recursive Construction:** Fields with recursive ADT types are constructed in a recursive, depth-first manner [S1]. For example, `build left` fully materializes the left child and all its descendants before subsequent statements execute [S1].

#### 3. Structural Primitives
*   **`this`:** Refers to the unique reference (index) of the current term [S1].
*   **`append(x, n)`:** Appends `n` elements of `x` to an indirect group. Returns the starting position. The location is automatically inferred by the layout mapping [S1].
*   **`return e`:** Produces the reference to the constructed term. `e` must evaluate to the reference type declared in the layout specification [S1].

#### 4. Reference Manipulation
*   **Relative Offsets:** Compute offsets using `this` [S1]. Example: `build c_o = R - this` computes the offset to the right child `R` relative to the current node [S1].
*   **Metadata Packing:** Slice the reference to store auxiliary information in unused bits [S1]. Example: `this[48:63] = metadata` stores metadata in bits 48–63 of a 64-bit pointer [S1].

### Pseudocode
The following pseudocode implements the PBRTv4 LinearBVH build specification [S1]. The PBRTv4 example assumes a logical tree with `Interior` and `Leaf` variants [S1].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Global state for the build process
current_node_index = 0
indirect_storage = {}

def build_linear_bvh(root_node):
    """Constructs the physical layout for the PBRTv4 LinearBVH example [S1]."""
    def build_interior(node):
        nonlocal current_node_index
        this_idx = current_node_index
        current_node_index += 1

        # build bounds; build nprims = 0;
        node_data = {'bounds': node.bounds, 'nprims': 0}

        # build left; (recursive, depth-first)
        build_interior(node.left)

        # let R: u32 = build right;
        right_idx = current_node_index
        build_interior(node.right)

        # build c_o = R - this;
        node_data['c_o'] = right_idx - this_idx

        # return this;
        return this_idx

    def build_leaf(node):
        nonlocal current_node_index
        this_idx = current_node_index
        current_node_index += 1

        # build bounds; build nprims;
        node_data = {'bounds': node.bounds, 'nprims': node.nprims}

        # build p_o = append(data, nprims);
        # append(x, n) appends n elements of x to an indirect group, returning the starting position [S1]
        if 'primitives' not in indirect_storage:
            indirect_storage['primitives'] = []
        start_pos = len(indirect_storage['primitives'])
        indirect_storage['primitives'].extend(node.data)
        node_data['p_o'] = start_pos

        # return this;
        return this_idx

    # Root specification executes before variant-specific procedures [S1]
    # Root initialization if needed

    build_interior(root_node)
```

### Parameters and Edge Cases
*   **Consistency:** A field appearing in a layout’s split branch of a group must be populated by a corresponding build statement. Conversely, every build statement must target a field that exists in the layout [S1].
*   **Dependency Resolution:** The parent node may compute fields that depend on values from its children in preorder layouts if those values have already been constructed [S1].
*   **Precision:** Slicing references (e.g., `this[48:63] = metadata`) stores auxiliary information in unused bits of pointer types [S1]. For example, a pointer type may only use 48 bits within a 64-bit field, leaving 12 bits that can be used to store auxiliary information [S1].

## Operating characteristics

### Time and Memory Complexity
*   **Time:** Not given in the sources.
*   **Memory:** Depends on the physical layout defined by the Scion Layout Language. The two-phase approach incurs additional latency and memory overhead from intermediate naïve layout construction compared to single-phase methods [S1].

### Strengths and Limitations
*   **Strengths:** Cleanly separates tree topology optimization from physical layout optimization, simplifying end-to-end construction [S1]. Enables layout-specific encodings (e.g., discriminant tags, relative offsets) that are absent from the logical representation [S1].
*   **Limitations:** Requires the tree topology to be fixed before layout specialization begins, which is natural for static scenes but less suitable for dynamic scenes where construction costs are not amortized [S1].

### When to Use
*   Use when you need to decouple logical tree structure from physical memory layout [S1].
*   Use for static scenes where construction costs are amortized over many traversal queries [S1].
*   Use when you need to pack auxiliary metadata into reference types or compute relative offsets during construction [S1].

## Background

### Origin
The Scion Build Language was introduced in the paper "Decoupling Data Layouts from Bounding Volume Hierarchies" [S1]. It is part of the Scion framework, which provides a declarative approach to BVH construction [S1].

### History and Development
Prior work used single-phase construction to build specialized physical layouts directly during tree construction [S1]. Scion adopts a two-phase approach, assuming the tree topology is fixed before layout specialization begins [S1]. This approach was chosen to simplify end-to-end construction by separating topology optimization from physical layout optimization [S1].

## Sources

[S1] Decoupling Data Layouts from Bounding Volume Hierarchies, https://arxiv.org/pdf/2511.15028, fetched 2026-10-29
