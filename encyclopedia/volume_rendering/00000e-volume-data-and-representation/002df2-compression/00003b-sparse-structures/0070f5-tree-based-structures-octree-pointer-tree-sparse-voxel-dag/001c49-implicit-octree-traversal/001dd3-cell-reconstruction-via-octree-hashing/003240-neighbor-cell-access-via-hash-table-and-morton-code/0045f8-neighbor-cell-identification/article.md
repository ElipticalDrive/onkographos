# Neighbor Cell Identification

Also called: Neighbor Enumeration, Neighboring Cell Identification, Region Adjacency Search

## Overview
Neighbor Cell Identification is an algorithm to identify all polyhedral cells adjacent to the cell containing a query point $\mathbf{x}$, handling boundaries via barycentric masks and sign vectors [S1]. It constructs a complete set of parent regions by combining grid-based neighbors (from the tetrahedral hierarchy) and ReLU-based neighbors (from the MLP activation boundaries) [S1]. Unlike [Neighbor Cell Access via Hash Table and Morton Code](6715-neighbor-cell-access-via-hash-table-and-morton-code.md), which targets face-adjacent cells in irregular octrees using spatial coordinates and Morton codes, this method operates on a multi-resolution tetrahedral grid combined with a neural network representation, identifying topological adjacency across both geometric and activation boundaries [S1].

## How it works
**Inputs and Outputs:**
- Input: Query point $\mathbf{x}$; precomputed region indicator $\mathbf{r}(\mathbf{x}) \in \mathbb{Z}^{4L}$; barycentric mask $\mathbf{m}(\mathbf{x}) \in \{0, 1\}^{4L}$; sign-vector $\mathbf{s}^{(m)}_k(\mathbf{x})$ from the ReLU MLP; lookup table of neighbor configurations [S1].
- Output: Set of region indicators $A(\mathbf{x})$ representing all adjacent parent regions [S1].

**Data Structures:**
- **Region Indicator $\mathbf{r}(\mathbf{x})$**: Encodes the intersection of tetrahedra containing $\mathbf{x}$ across all levels $L$ [S1]. It is a concatenation of levelwise tetra indices: $\mathbf{r}(\mathbf{x}) = \mathbf{r}^{(0)}(\mathbf{x}) \oplus \mathbf{r}^{(1)}(\mathbf{x}) \oplus \cdots \oplus \mathbf{r}^{(L-1)}(\mathbf{x})$ [S1].
- **Barycentric Mask $\mathbf{m}(\mathbf{x})$**: A binary vector where an entry is zero if $\mathbf{x}$ lies on the corresponding boundary of the tetrahedron at that level [S1].
- **Sign-Vector $\mathbf{s}^{(m)}_k(\mathbf{x})$**: Represents the activation state of the ReLU MLP at point $\mathbf{x}$ [S1].
- **Lookup Table**: Precomputed entries for each level $\ell$ [S1]. Each entry contains an anchor displacement $\Delta_i \in \mathbb{Z}^3$ and a tetra offset $t_i \in \{0, \dots, 5\}$ [S1].

**Steps:**
1. **Grid Neighbor Enumeration**:
   - For each resolution level $\ell \in \{0, \dots, L-1\}$, inspect the barycentric mask $\mathbf{m}^{(\ell)}(\mathbf{x})$ [S1].
   - If one or more entries of $\mathbf{m}^{(\ell)}(\mathbf{x})$ are zero, $\mathbf{x}$ lies on the corresponding boundary of tetrahedron $T^{(\ell)}(\mathbf{x})$ [S1].
   - Enumerate neighboring tetrahedra at level $\ell$ by perturbing the current tetra index $r^{(\ell)}(\mathbf{x})$ according to the zero pattern in $\mathbf{m}^{(\ell)}(\mathbf{x})$ [S1].
   - Use the precomputed lookup table. The pair $(\Delta_0, t_0) = ([0, 0, 0], t^{(\ell)}(\mathbf{x}))$ represents the current tetrahedron $T^{(\ell)}(\mathbf{x})$ [S1]. Other entries specify neighbors [S1].
   - Calculate the tetra index of the $i$-th neighbor at level $\ell$:
     $$ r^{(\ell)}_i(\mathbf{x}) = a^{(\ell)}(\mathbf{x}) + \Delta_i, t_i $$
     where $a^{(\ell)}(\mathbf{x})$ is the anchor position derived from the region indicator [S1].
   - Let $K_\ell$ be the number of neighboring tetrahedra (including self) at level $\ell$ [S1]. The total number of grid neighbors is $N_{\text{grid}} = K_0 K_1 \dots K_{L-1}$ [S1].
   - Form the set of grid-based neighboring regions $A_{\text{grid}}(\mathbf{x})$ by concatenating levelwise tetra indices for every combination:
     $$ \mathbf{r}_n(\mathbf{x}) = \mathbf{r}_p^{(0)}(\mathbf{x}) \oplus \mathbf{r}_q^{(1)}(\mathbf{x}) \oplus \cdots \oplus \mathbf{r}_r^{(L-1)}(\mathbf{x}) $$
     $$ A_{\text{grid}}(\mathbf{x}) = \{ \mathbf{r}_0(\mathbf{x}), \dots, \mathbf{r}_{N_{\text{grid}}-1}(\mathbf{x}) \} $$
     where $\mathbf{r}_j^{(\ell)}(\mathbf{x})$ is the tetra index of the $j$-th neighboring tetrahedron at level $\ell$ [S1].

2. **ReLU Neighbor Enumeration**:
   - Perturb the sign-vector $\mathbf{s}^{(m)}_k(\mathbf{x})$ at its zero entries to produce all adjacent ReLU regions [S1].
   - Let $n_0$ be the number of zero entries in $\mathbf{s}^{(m)}_k(\mathbf{x})$ [S1]. The number of adjacent ReLU regions is $N_{\text{relu}} = 2^{n_0}$ [S1].
   - Construct the set of perturbed sign-vectors:
     $$ \mathcal{A}_{\text{relu}}(\mathbf{x}) = \{ \mathbf{s}_{(k,0)}^{(m)}(\mathbf{x}), \dots, \mathbf{s}_{(k,N_{\text{relu}}-1)}^{(m)}(\mathbf{x}) \} $$
     where $\mathbf{s}_{(k,i)}^{(m)}(\mathbf{x})$ is the sign-vector of the $i$-th adjacent region [S1].

3. **Combine Neighbor Sets**:
   - Combine grid-based and ReLU-based neighbors to get the complete set of parent regions:
     $$ A(\mathbf{x}) = \{ \mathbf{r}_i(\mathbf{x}) \oplus \mathbf{s}^{(m)}_{(k,j)}(\mathbf{x}) \mid \mathbf{r}_i(\mathbf{x}) \in A_{\text{grid}}(\mathbf{x}), \mathbf{s}^{(m)}_{(k,j)}(\mathbf{x}) \in \mathcal{A}_{\text{relu}}(\mathbf{x}) \} $$
     [S1].

4. **Region Equivalence Test**:
   - For two query points $\mathbf{x}_a$ and $\mathbf{x}_b$, if $A(\mathbf{x}_a)$ and $A(\mathbf{x}_b)$ share a common element, the points lie within or on the boundary of the same region [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def identify_neighbor_cells(x, r_x, m_x, s_k_x, lookup_table, L):
    """
    Identify all polyhedral cells adjacent to the cell containing x.
    
    Args:
        x: Query point.
        r_x: Region indicator vector of length 4L.
        m_x: Barycentric mask vector of length 4L.
        s_k_x: Sign-vector from ReLU MLP.
        lookup_table: List of lists. lookup_table[l] contains tuples (delta, tetra_offset).
        L: Number of resolution levels.
        
    Returns:
        A_x: Set of region indicators for all adjacent parent regions.
    """
    A_grid = []
    
    # Step 1: Grid Neighbor Enumeration
    level_neighbor_lists = []
    for l in range(L):
        # Extract level l data (assuming 4 elements per level for index and mask)
        r_l = r_x[4*l : 4*l+4]
        m_l = m_x[4*l : 4*l+4]
        
        # Decode current tetra index into anchor and offset
        # Assuming r_l is structured as (anchor_x, anchor_y, anchor_z, offset)
        anchor_l = (r_l[0], r_l[1], r_l[2])
        offset_l = r_l[3]
        
        neighbors_l = []
        # Add self (anchor displacement [0,0,0], offset t^(l)(x))
        neighbors_l.append((anchor_l, offset_l))
        
        # Find zero entries in mask to determine boundary adjacency
        zero_indices = [i for i, val in enumerate(m_l) if val == 0]
        
        # Iterate through lookup table entries for this level
        # The sources do not specify the exact mapping between zero patterns and lookup table entries; 
        # iteration over the precomputed table covers all valid neighbors for face/edge/vertex adjacency [G].
        for delta, tetra_offset in lookup_table[l]:
            new_anchor = (anchor_l[0] + delta[0], anchor_l[1] + delta[1], anchor_l[2] + delta[2])
            neighbors_l.append((new_anchor, tetra_offset))
            
        level_neighbor_lists.append(neighbors_l)
        
    # Generate all combinations of levelwise neighbors
    # N_grid = K_0 * K_1 * ... * K_{L-1}
    def generate_combinations(index, current_combo):
        if index == L:
            # Combine level indices into a single region indicator
            combined = []
            for anchor, offset in current_combo:
                combined.extend(list(anchor) + [offset])
            A_grid.append(tuple(combined))
            return
        for neighbor in level_neighbor_lists[index]:
            generate_combinations(index + 1, current_combo + [neighbor])
            
    generate_combinations(0, [])
    
    # Step 2: ReLU Neighbor Enumeration
    zero_sign_indices = [i for i, val in enumerate(s_k_x) if val == 0]
    n_0 = len(zero_sign_indices)
    N_relu = 2 ** n_0
    
    A_relu = []
    for i in range(N_relu):
        s_perturbed = list(s_k_x)
        # Flip signs at zero entries based on binary representation of i
        for bit in range(n_0):
            if (i >> bit) & 1:
                s_perturbed[zero_sign_indices[bit]] *= -1
        A_relu.append(tuple(s_perturbed))
        
    # Step 3: Combine Neighbor Sets
    A_x = set()
    for r_i in A_grid:
        for s_j in A_relu:
            # Combine grid and ReLU parts (concatenation or XOR as per definition)
            combined_region = r_i + s_j
            A_x.add(combined_region)
            
    return A_x
```

**Parameters and Edge Cases:**
- $L$: Number of resolution levels.
- $n_0$: Number of zero entries in the sign-vector.
- Precision: The method relies on exact detection of zero entries in $\mathbf{m}(\mathbf{x})$ and $\mathbf{s}^{(m)}_k(\mathbf{x})$ [S1]. Numerical precision issues near boundaries may lead to incorrect neighbor identification [G].
- Degenerate Input: If $\mathbf{x}$ is exactly on a vertex or edge shared by multiple cells, the barycentric mask will have multiple zero entries, requiring the enumeration of all corresponding neighbors [S1].

## Subtopics

### [Level Set Identification](22939-level-set-identification.md)
Level Set Identification is a quantitative method for locating topologically connected sets of cells within adaptive mesh refinement (AMR) datasets, where connectivity spans grid and refinement boundaries. It processes grids individually and merges labels across patches using a join tree to resolve cross-grid connections.

## Operating characteristics
- **Time Complexity**: The complexity depends on the number of levels $L$ and the number of zero entries in the barycentric mask and sign-vector [S1]. The number of grid neighbors is $N_{\text{grid}} = K_0 K_1 \dots K_{L-1}$, and the number of ReLU neighbors is $N_{\text{relu}} = 2^{n_0}$ [S1]. The total number of regions to check is $N_{\text{grid}} \times N_{\text{relu}}$ [S1].
- **Memory Complexity**: Requires storage for the region indicator, barycentric mask, sign-vector, and the lookup table [S1].
- **Strengths**: Handles both geometric and activation boundaries; provides a complete set of adjacent regions for region equivalence testing [S1].
- **Limitations**: Computationally expensive for high-resolution grids and points near complex boundaries due to the combinatorial explosion of neighbors [S1].
- **When to Use**: When precise identification of all adjacent regions (both geometric and ReLU-based) is required, such as in isosurface extraction or region equivalence testing [S1].

## Background
Neighbor Cell Identification is part of the TetraSDF method, which uses a multi-resolution tetrahedral grid combined with a neural network for analytic isosurface extraction [S1]. The method was introduced in the paper "TetraSDF: Analytic Isosurface Extraction with Multi-resolution Tetrahedral Grid" [S1]. It addresses the challenge of identifying adjacent cells in a hybrid geometric-neural representation, enabling accurate isosurface extraction and region equivalence testing [S1].

## Sources
[S1] TetraSDF: Analytic Isosurface Extraction with Multi-resolution Tetrahedral Grid, https://arxiv.org/abs/2511.16273v4, fetched 2026-10-26
