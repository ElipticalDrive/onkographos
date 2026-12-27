# Supercursor

Also called: Fragrance-based Cursors, Hypertree Grid Cursor System, Hypertree Grid Filters, cursor with neighborhood information [S1, unofficial]

## Overview
A supercursor is a compound structure that extends a standard hypertree cursor by maintaining real-time neighborhood information for the cell it references [S1, unofficial]. It solves the problem of efficiently accessing adjacent cells in an Adaptive Mesh Refinement (AMR) hypertree grid, where neighbors may reside in different hypertrees or exist at varying refinement levels [S1, unofficial]. Unlike a standard cursor that tracks a single cell path, a supercursor tracks neighborhood information based on the chosen cursor fragrance type (e.g., VonNeumann or Moore), enabling algorithms like outside boundary extraction that require checking cell adjacency [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** A hypertree grid containing multiple hypertrees, the index of the target hypertree, and the desired cursor fragrance type [S1, unofficial].
- **Output:** A supercursor instance pointing to a specific cell and holding a set of references to its neighbors [S1, unofficial].

**Data Structures:**
The supercursor is a compound structure containing:
1. **Central Cursor:** A standard hypertree cursor that holds a reference to the hypertree and the vertex identifier of the current cell [S1, unofficial].
2. **Neighborhood Information:** A collection of references to neighbor cells, which may point to cells within the same hypertree or in adjacent hypertrees [S1, unofficial]. The structure maintains references to neighbors based on the cursor's fragrance type, which mixes Movement, Geometric, and Topological capabilities [S1, unofficial]. Concrete types include `VonNeumannSuperCursor` (neighbors in 1D by points, 2D by edges, 3D by faces) and `MooreSuperCursor` (neighbors by points, edges, and faces) [S1, unofficial].

**Numbered Steps:**
1. **Initialization:** When created, the central cursor references the cell root of the considered hypertree, and neighborhood information corresponds to the different root cells of the neighbor hypertrees [S1, unofficial].
2. **Traversal (Descending):** When the central cursor descends to a child, the supercursor updates its neighborhood information using pre-computed traversal tables [S1, unofficial]. Neighbors of the new cell can be a mix of cells on the same level (coarse or leaf cells) or from previous levels (which are necessarily leaf cells relative to the current finer grid) [S1, unofficial].
3. **Neighbor Reference Management:** A neighbor may be referenced multiple times by the same supercursor, which occurs specifically when the neighbor is a leaf cell at the level immediately above (coarser than) the supercursor's current level [S1, unofficial].

**Parameters:**
- $d$: Dimension of the grid (e.g., 1, 2, 3) [S1, unofficial].
- $f$: Fan-out factor (number of children per cell, e.g., 2 or 3) [S1, unofficial].

**Edge Cases and Pitfalls:**
- Neighbors may be referenced multiple times by the same supercursor when the neighbor is a leaf cell at the level above the supercursor's current level [S1, unofficial].
- When a supercursor cursor points to a coarse cell (not a leaf), it must be descended into the adequate child of the parent cell neighbor, requiring the Child Cursor to Child Index Table [S1, unofficial].
- Projective transformations and arbitrary rotations cannot be supported because they do not preserve axis-alignment of rectilinear hypertree grids [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Supercursor:
    def __init__(self, grid, target_hypertree_index, cursor_type):
        self.grid = grid
        self.type = cursor_type
        # Initialization: central cursor references the cell root of the considered hypertree
        self.cursors = [grid.create_cursor(target_hypertree_index, root=True)]
        # Neighborhood information corresponds to the different root cells of the neighbor hypertrees
        for neighbor_ht_index in grid.get_neighbor_hypertrees(target_hypertree_index):
            self.cursors.append(grid.create_cursor(neighbor_ht_index, root=True))

    def get_number_of_cursors(self):
        return len(self.cursors)

    def get_cursor(self, index):
        return self.cursors[index]

    def set_cursor(self, index, cursor):
        self.cursors[index] = cursor

    def is_leaf(self, cursor):
        return cursor.is_leaf

    def get_depth(self):
        return self.cursors[0].depth

    def get_neighbor(self, index):
        return self.cursors[index]

    def descend_to_child(self, child_index):
        # Algorithm 5.3: SuperCursorToChild(s, i)
        n = self.get_number_of_cursors()
        # Step 2: copy all cursors to temporary storage to avoid memory stomping
        c = [self.get_cursor(j) for j in range(n)]
        
        # Step 5-6: Retrieve pre-computed traversal tables for this supercursor type and dimension
        C = self.grid.get_child_cursor_to_child_table(self.type, child_index)
        P = self.grid.get_child_cursor_to_parent_cursor_table(self.type, child_index)
        
        for j in range(n):
            k = P[j]
            self.set_cursor(j, c[k])  # Step 7: update cursor reference
            if not self.is_leaf(c[k]):  # Step 8
                # Step 9: descend into adequate child if neighbor is coarse
                self.get_cursor(j).descend_to_child(C[j])

    def is_owner(self, corner_index):
        # Algorithm 5.4: IsOwner(s, i)
        delta = self.get_depth()
        omega = 1.5 * (2 ** (self.grid.dimension - 1))
        for j in range(2 ** self.grid.dimension):
            k = self.grid.corner_neighbor_cursors_table[self.grid.dimension][corner_index][j]
            c = self.get_neighbor(k)
            if c.is_masked or not self.is_leaf(c) or (k > omega and c.level == delta):
                return False
        return True
```

## Operating characteristics
**Time and Memory Complexity:**
- **Memory:** The supercursor stores references to neighbor cells, with the exact count depending on the dimension and cursor fragrance type (e.g., VonNeumann or Moore) [S1, unofficial]. The Virtual Dual method avoids dual cell replication by assigning ownership of dual vertices to a single leaf among the 2^d neighbors of a primal vertex [S1, unofficial].
- **Time:** Initialization sets the central cursor and neighborhood references for adjacent hypertrees [S1, unofficial]. Traversal updates iterate once over all cursors in the supercursor [S1, unofficial].

**Strengths and Limitations:**
- **Strengths:** Enables efficient implementation of algorithms requiring local topology, such as boundary extraction, without repeatedly querying the global grid structure [S1, unofficial].
- **Limitations:** Must handle cross-hypertree references and varying refinement levels, which requires pre-computed traversal tables [S1, unofficial]. Projective transformations and arbitrary rotations cannot be supported because they do not preserve axis-alignment of rectilinear hypertree grids [S1, unofficial].

**When to Use:**
- Use when implementing visualization filters or analysis algorithms that require checking cell adjacency, such as outside boundary extraction [S1, unofficial].

## Background
The supercursor was devised and implemented to support visualization algorithms on hypertree grids, which represent AMR simulations with rectilinear geometry [S1, unofficial]. It addresses the gap in hypertree grid-aware filters, which historically had less coverage than unstructured mesh filters [S1, unofficial]. The concept is defined within the Hypertree Grid data structure, where the grid is decomposed into multiple hypertrees to manage large-scale AMR data [S1, unofficial]. Traversal tables for supercursors are generated once at construction time using a Python script that produces 2804 entries filling 24 possible tables for all combinations of $d$ and $f$ [S1, unofficial].

## Sources
[S1] Efficient visualization and analysis of large-scale, tree-based, adaptive mesh refinement simulations with rectilinear geometry, https://cea.hal.science/cea-03501320v1, fetched 2026-10-26 (unofficial)
