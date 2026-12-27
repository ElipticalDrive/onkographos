# Scion Build Language

Also called: Build specification

## Overview
The Scion Build Language is a declarative language for specifying the transformation from logical trees to physical representations [S1]. It defines the constructor: how to populate physical storage from a logical term [S1]. It serves as the counterpart to the [Scion Layout Language](22862-scion-layout-language.md), which defines the destructor (physical → logical) [S1]. Together, they express a bidirectional mapping between logical and physical representations [S1]. What sets it apart from its siblings is its explicit control over memory materialization order (preorder/postorder) and its ability to compute relative offsets and pack auxiliary metadata directly into reference types during construction [S1]. Unlike single-phase construction methods that build specialized layouts directly during tree construction, Scion adopts a two-phase approach, treating the logical tree as immutable input to cleanly separate topology optimization from physical layout optimization [S1].

## How it works

**Inputs and Outputs**
The input is a logical tree structure (Abstract Data Type) assumed to be fixed and immutable before layout specialization begins [S1]. The output is a physical memory layout populated according to the build specification and the corresponding layout definition [S1].

**Data Structures**
The language operates on terms within a recursive Algebraic Data Type (ADT) [S1]. Key internal concepts include:
*   **Reference (`this`):** A unique identifier for the current term, typically an index into a contiguous array [S1].
*   **Variant Signatures:** Declarations containing the original fields from the logical ADT [S1].
*   **Indirect Groups:** Arrays of data (e.g., primitives) stored separately from node headers [S1].
*   **Node Fields:** `bounds` (AABB), `nprims` (u16), `left`/`right` (BVH references), `c_o` (relative offset), `p_o` (indirect array start), and `data` (Triangle[nprims]) [S1].
*   **Bit Packing:** Unused bits in pointer types can store auxiliary information, such as 12 bits in a 64-bit field [S1].

**Construction Steps**
1. Declare the tree layout order in the build specification (e.g., `order=pre` for preorder traversal) [S1].
2. Declare variant signatures containing the original fields from the logical ADT [S1].
3. Execute structural primitives recursively in a depth-first manner for fields with recursive ADT types [S1].
4. Use the `this` identifier to reference the unique index of the current term [S1].
5. Compute relative offsets or pack metadata using `this` and slicing operations [S1].
6. Use `append(x, n)` to append `n` elements of `x` to an indirect group, returning the starting position inferred by the layout mapping [S1].
7. Return the constructed term's reference via `return` statements [S1].

**Formulas**
*   Relative offset calculation: `offset = child_ref - this` [S1].
*   Reference slicing for metadata: `this[48:63] = metadata` [S1].

**Parameters**
*   `order` attribute: Controls materialization order relative to children [S1]. `order=pre` emits the parent node before recursively visiting children [S1]. `order=post` emits the parent node after all descendants have been visited [S1].

**Edge Cases and Pitfalls**
*   **Consistency:** A field appearing in a layout’s split branch of a group must be populated by a corresponding build statement, and every build statement must target a field that exists in the layout [S1].
*   **Dependency Resolution:** The `order` attribute affects only memory layout, not dependency resolution [S1]. The parent node may compute fields that depend on values from its children in preorder layouts if those values have already been constructed [S1].
*   **Precision:** Slicing references stores auxiliary information in unused bits of pointer types [S1]. For example, a pointer type may only use 48 bits within a 64-bit field, leaving 12 bits that can be used to store auxiliary information [S1].

**Pseudocode**
The following pseudocode implements the PBRTv4 LinearBVH build specification [S1]. The PBRTv4 example assumes a logical tree with `Interior` and `Leaf` variants [S1]. Index tracking for contiguous array layout is implemented using standard Python state management [G].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# PBRTv4 LinearBVH build specification [S1]
current_idx = 0
indirect_storage = []

def build_linear_bvh(root):
    def build_interior(node):
        nonlocal current_idx
        this = current_idx
        current_idx += 1

        # build bounds; build nprims = 0;
        node['bounds'] = node.bounds
        node['nprims'] = 0

        # build left; (recursive, depth-first)
        build_interior(node.left)

        # let R: u32 = build right;
        right_ref = current_idx
        build_interior(node.right)

        # build c_o = R - this;
        node['c_o'] = right_ref - this

        # return this;
        return this

    def build_leaf(node):
        nonlocal current_idx
        this = current_idx
        current_idx += 1

        # build bounds; build nprims;
        node['bounds'] = node.bounds
        node['nprims'] = node.nprims

        # build p_o = append(data, nprims);
        start_pos = len(indirect_storage)
        indirect_storage.extend(node.data)
        node['p_o'] = start_pos

        # return this;
        return this

    # Root specification executes before variant-specific procedures [S1]
    build_interior(root)
```

## Operating characteristics

### Time and Memory Complexity
*   **Time:** Not given in the sources.
*   **Memory:** Depends on the physical layout defined by the Scion Layout Language. The two-phase approach incurs additional latency and memory overhead from intermediate naïve layout construction compared to single-phase methods [S1].

### Measured Performance and Scaling
*   Not given in the sources.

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
Prior work has used two strategies for construction of acceleration structures, including single-phase construction that builds specialized physical layouts directly during tree construction [S1]. Scion adopted a two-phase approach, assuming the tree topology is fixed before layout specialization begins [S1]. This approach was chosen to simplify end-to-end construction by separating topology optimization from physical layout optimization [S1].

## Sources

[S1] Decoupling Data Layouts from Bounding Volume Hierarchies, https://arxiv.org/pdf/2511.15028, fetched 2026-10-29
