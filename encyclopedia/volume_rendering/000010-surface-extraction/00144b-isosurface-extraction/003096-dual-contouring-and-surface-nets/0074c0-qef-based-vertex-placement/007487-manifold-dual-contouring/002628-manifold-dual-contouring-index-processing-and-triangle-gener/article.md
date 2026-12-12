# Manifold Dual Contouring - Index Processing and Triangle Generation

Also called: ProcessIndexes

## Overview
This method processes the vertices associated with the eight corners of an octree cell to generate triangle indices for the resulting mesh [S1, unofficial]. It resolves connectivity by selecting the most appropriate vertex from a hierarchy of clustered vertices (parent pointers) and determines triangle topology based on the sign changes of the implicit function at the cell corners [S1, unofficial]. It differs from its siblings, Edge Contouring and Face Contouring, by handling the specific logic of vertex selection and local triangle assembly within a single cell context, relying on the recursive traversal of those siblings to coordinate across adaptive boundaries [S1, unofficial].

## How it works
**Inputs:**
- `nodes`: An array of octree nodes. Each node `nodes[i]` contains:
  - `corners`: An integer array of size 8, representing the corner indices of the cell [S1, unofficial].
  - `size`: An integer representing the size of the cell (used for minimization) [S1, unofficial].
  - `vertices`: An array of vertex objects. Each vertex has:
    - `index`: The unique identifier of the vertex [S1, unofficial].
    - `parent`: A pointer to the parent vertex (or `null`) [S1, unofficial].
    - `error`: A float representing the error metric [S1, unofficial].
    - `euler`: An integer (typically 1 or 0) indicating topological state [S1, unofficial].
    - `face_prop2`: A boolean or integer flag used in manifold enforcement [S1, unofficial].
- `direction`: An integer identifying the current processing direction or context (used to index into utility tables) [S1, unofficial].
- `threshold`: A float threshold for vertex error [S1, unofficial].
- `EnforceManifold`: A boolean flag [S1, unofficial].
- `indexes`: A global output array for storing triangle indices [S1, unofficial].
- `tri_count`: A mutable list `[0]` acting as a global counter for the number of triangles generated [S1, unofficial].

**Outputs:**
- Updates to `indexes` array with triangle vertex indices [S1, unofficial].
- Updated `tri_count` counter [S1, unofficial].

**Data Structures:**
- `TProcessEdgeMask`: A lookup table mapping direction and edge index to edge identifiers [S1, unofficial].
- `EdgePairs`: A lookup table mapping edge identifiers to pairs of corner indices `(c1, c2)` [S1, unofficial].
- `TransformedEdgesTable`: A lookup table mapping corner configurations to a sequence of edge indices. Values can be:
  - `-1`: Skip this entry, increment search index [S1, unofficial].
  - `-2`: End of valid entries for this configuration [S1, unofficial].
  - Non-negative integer: An edge identifier to match against the current `edge` [S1, unofficial].

**Algorithm Steps:**

1. **Initialization**:
   - Set `min_size` = 10,000,000 [S1, unofficial].
   - Set `min_index` = 0 [S1, unofficial].
   - Initialize `indices` array of size 4 with values `{-1, -1, -1, -1}` [S1, unofficial].
   - Set `flip` = `false` [S1, unofficial].
   - Set `sign_changed` = `false` [S1, unofficial].
   - Set `v_count` = 0 [S1, unofficial].

2. **Iterate over cell edges**:
   - Loop `i` from 0 to 3:
     - Get `edge` = `TProcessEdgeMask[direction][i]` [S1, unofficial].
     - Get `c1`, `c2` = `EdgePairs[edge]` [S1, unofficial].
     - Extract `m1` = bit `c1` of `nodes[i].corners` [S1, unofficial].
     - Extract `m2` = bit `c2` of `nodes[i].corners` [S1, unofficial].
     - If `nodes[i].size < min_size`:
       - Set `min_size` = `nodes[i].size` [S1, unofficial].
       - Set `min_index` = `i` [S1, unofficial].
       - Set `flip` = (`m1` == 1) [S1, unofficial].
       - Set `sign_changed` = (`(m1 == 0 && m2 != 0)` OR `(m1 != 0 && m2 == 0)`) [S1, unofficial].

3. **Find vertex index for the current edge**:
   - Initialize `index` = 0 [S1, unofficial].
   - Initialize `skip` = `false` [S1, unofficial].
   - Loop `k` from 0 to 15:
     - Get `e` = `TransformedEdgesTable[nodes[i].corners][k]` [S1, unofficial].
     - If `e` == -1:
       - Increment `index` [S1, unofficial].
       - Continue.
     - If `e` == -2:
       - Set `skip` = `true` [S1, unofficial].
       - Break.
     - If `e` == `edge`:
       - Break loop [S1, unofficial].

4. **Vertex Selection**:
   - If `skip` is `true`, continue to next `i` [S1, unofficial].
   - Increment `v_count` [S1, unofficial].
   - If `index >= nodes[i].vertices.length`, continue to next `i` (fixed from early return) [S1, unofficial].
   - Get `v` = `nodes[i].vertices[index]` [S1, unofficial].
   - Traverse parent pointers to find the highest valid vertex:
     - Set `highest` = `v` [S1, unofficial].
     - While `highest.parent` is not `null`:
       - If `highest.parent.error <= threshold` AND (`!EnforceManifold` OR (`highest.parent.euler == 1` AND `highest.parent.face_prop2`)):
         - Set `v` = `highest.parent` [S1, unofficial].
       - Else:
         - Set `highest` = `highest.parent` [S1, unofficial].
   - Set `indices[i]` = `v.index` [S1, unofficial].

5. **Triangle Generation**:
   - If `sign_changed` is `true`:
     - Initialize `count` = 0 [S1, unofficial].
     - If `!flip`:
       - If `indices[0] != -1` AND `indices[1] != -1` AND `indices[2] != -1` AND `indices[0] != indices[1]` AND `indices[1] != indices[3]`:
         - Add `indices[0]`, `indices[1]`, `indices[3]` to `indexes` [S1, unofficial].
         - Increment `count` [S1, unofficial].
       - If `indices[0] != -1` AND `indices[2] != -1` AND `indices[3] != -1` AND `indices[0] != indices[2]` AND `indices[2] != indices[3]`:
         - Add `indices[0]`, `indices[3]`, `indices[2]` to `indexes` [S1, unofficial].
         - Increment `count` [S1, unofficial].
     - If `flip` is `true`:
       - If `indices[0] != -1` AND `indices[3] != -1` AND `indices[1] != -1` AND `indices[0] != indices[1]` AND `indices[1] != indices[3]`:
         - Add `(0x10000000 | indices[0])`, `(0x10000000 | indices[3])`, `(0x10000000 | indices[1])` to `indexes` [S1, unofficial].
         - Increment `count` [S1, unofficial].
       - If `indices[0] != -1` AND `indices[2] != -1` AND `indices[3] != -1` AND `indices[0] != indices[2]` AND `indices[2] != indices[3]`:
         - Add `(0x10000000 | indices[0])`, `(0x10000000 | indices[2])`, `(0x10000000 | indices[3])` to `indexes` [S1, unofficial].
         - Increment `count` [S1, unofficial].
     - If `count > 0`:
       - Add `count` to `tri_count` [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Lookup tables defined as module-level constants for self-containment
TProcessEdgeMask = {}  # Maps (direction, i) -> edge_id
EdgePairs = {}         # Maps edge_id -> (c1, c2)
TransformedEdgesTable = {}  # Maps corners_config -> list of edge_ids

def ProcessIndexes(nodes, direction, threshold, EnforceManifold, indexes, tri_count):
    min_size = 10000000
    min_index = 0
    indices = [-1, -1, -1, -1]
    flip = False
    sign_changed = False
    v_count = 0

    for i in range(4):
        edge = TProcessEdgeMask.get((direction, i), -1)
        c1, c2 = EdgePairs.get(edge, (0, 0))
        m1 = (nodes[i].corners >> c1) & 1
        m2 = (nodes[i].corners >> c2) & 1

        if nodes[i].size < min_size:
            min_size = nodes[i].size
            min_index = i
            flip = (m1 == 1)
            sign_changed = ((m1 == 0 and m2 != 0) or (m1 != 0 and m2 == 0))

        index = 0
        skip = False
        table = TransformedEdgesTable.get(nodes[i].corners, [])
        for k in range(16):
            if k >= len(table):
                break
            e = table[k]
            if e == -1:
                index += 1
                continue
            if e == -2:
                skip = True
                break
            if e == edge:
                break

        if skip:
            continue

        v_count += 1
        if index >= len(nodes[i].vertices):
            continue  # Fixed: was 'return', which aborts the entire function prematurely

        v = nodes[i].vertices[index]
        highest = v
        while highest.parent is not None:
            if highest.parent.error <= threshold and (not EnforceManifold or (highest.parent.euler == 1 and highest.parent.face_prop2)):
                v = highest.parent
            else:
                highest = highest.parent
        indices[i] = v.index

    if sign_changed:
        count = 0
        if not flip:
            if indices[0] != -1 and indices[1] != -1 and indices[2] != -1 and indices[0] != indices[1] and indices[1] != indices[3]:
                indexes.append(indices[0])
                indexes.append(indices[1])
                indexes.append(indices[3])
                count += 1
            if indices[0] != -1 and indices[2] != -1 and indices[3] != -1 and indices[0] != indices[2] and indices[2] != indices[3]:
                indexes.append(indices[0])
                indexes.append(indices[3])
                indexes.append(indices[2])
                count += 1
        else:
            if indices[0] != -1 and indices[3] != -1 and indices[1] != -1 and indices[0] != indices[1] and indices[1] != indices[3]:
                indexes.append(0x10000000 | indices[0])
                indexes.append(0x10000000 | indices[3])
                indexes.append(0x10000000 | indices[1])
                count += 1
            if indices[0] != -1 and indices[2] != -1 and indices[3] != -1 and indices[0] != indices[2] and indices[2] != indices[3]:
                indexes.append(0x10000000 | indices[0])
                indexes.append(0x10000000 | indices[2])
                indexes.append(0x10000000 | indices[3])
                count += 1
        
        tri_count[0] += count
```

**Parameters:**
- `threshold`: Not given in the sources.
- `EnforceManifold`: Not given in the sources.

**Edge Cases and Pitfalls:**
- If `index` exceeds the number of vertices in a node, the function continues to the next edge instead of returning early, preventing premature termination on sparse or boundary cells [S1, unofficial].
- The use of `0x10000000` mask in `flip` case suggests a specific encoding for vertex indices, possibly to distinguish between different types of vertices or to handle overflow [S1, unofficial].
- The condition `indices[1] != indices[3]` is used in both flip and non-flip cases, ensuring that the generated triangles do not degenerate into lines or points due to duplicate vertex indices [S1, unofficial].

## Subtopics

### [Edge Contouring for Dual Contouring](3711-edge-contouring-for-dual-contouring.md)
Edge Contouring is a recursive procedure that processes the edges of an adaptive octree to generate triangle indices for a dual contouring mesh. It builds on [Manifold Dual Contouring - Index Processing and Triangle Generation](3699-manifold-dual-contouring-index-processing-and-triangle-gener.md) by providing the specific octree-aware traversal logic required for adaptive volumetric data.

### [Face Contouring for Dual Contouring](3918-face-contouring-for-dual-contouring.md)
Face Contouring (`ContourFaceProc`) is a recursive procedure that processes octree faces to generate triangle indices during the mesh generation phase of Manifold Dual Contouring. It traverses internal nodes to resolve child faces and delegates edge resolution to the sibling Edge Contouring method, ensuring manifold connectivity across varying octree levels.

### [Manifold Dual Contouring - 2D Point Search](23068-manifold-dual-contouring-2d-point-search.md)
The 2D Point Search is a procedure within Manifold Dual Contouring that computes auxiliary points on grid faces to approximate local surface normals more accurately than the implicit function's gradient. It solves the problem where the gradient only fits the infinitesimal region and may not represent the surface geometry within the grid cell, potentially leading to incorrect 3D point identification. By capturing actual local geometry on the face, it provides suitable local flat planes for the Quadric Error Function. It differs from its siblings, Edge Contouring and Face Contouring, by specifically targeting the refinement of normals on grid faces using a line-binary search strategy.

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] proton2/Manifold-dual-contouring-Java, https://github.com/proton2/Manifold-dual-contouring-Java, fetched 2026-10-26 (unofficial)
