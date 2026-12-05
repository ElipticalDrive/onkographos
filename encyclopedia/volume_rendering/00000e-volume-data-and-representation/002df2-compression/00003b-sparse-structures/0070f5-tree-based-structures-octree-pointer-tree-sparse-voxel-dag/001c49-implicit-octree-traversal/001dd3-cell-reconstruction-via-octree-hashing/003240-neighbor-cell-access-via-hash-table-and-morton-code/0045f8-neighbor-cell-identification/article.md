# Neighbor Cell Identification

Also called: Neighbor Enumeration, Neighboring Cell Identification, Region Adjacency Search

## Overview
Neighbor Cell Identification is an algorithm to identify all polyhedral cells adjacent to the cell containing a query point $\mathbf{x}$, handling boundaries via barycentric masks and sign vectors [S1]. It constructs a complete set of parent regions by combining grid-based neighbors (from the tetrahedral hierarchy) and ReLU-based neighbors (from the MLP activation boundaries) [S1]. Unlike [Neighbor Cell Access via Hash Table and Morton Code](6715-neighbor-cell-access-via-hash-table-and-morton-code.md), which targets face-adjacent cells in irregular octrees using spatial coordinates and Morton codes, this method operates on a multi-resolution tetrahedral grid combined with a neural network representation, identifying topological adjacency across both geometric and activation boundaries [S1].

## How it works
**Inputs and Outputs:**
- Input: Query point $\mathbf{x}$; precomputed region indicator $\mathbf{r}(\mathbf{x}) \in \mathbb{Z}^{4L}$; barycentric mask $\mathbf{m}(\mathbf{x}) \in \{0, 1\}^{4L}$; sign-vector $\mathbf{s}^{(m)}_k(\mathbf{x})$ from the ReLU MLP; lookup table of neighbor configurations.
- Output: Set of region indicators $A(\mathbf{x})$ representing all adjacent parent regions.

**Data Structures:**
- **Region Indicator $\mathbf{r}(\mathbf{x})$**: Encodes the intersection of tetrahedra containing $\mathbf{x}$ across all levels $L$. It is a concatenation of levelwise tetra indices: $\mathbf{r}(\mathbf{x}) = \mathbf{r}^{(0)}(\mathbf{x}) \oplus \mathbf{r}^{(1)}(\mathbf{x}) \oplus \cdots \oplus \mathbf{r}^{(L-1)}(\mathbf{x})$ [S1].
- **Barycentric Mask $\mathbf{m}(\mathbf{x})$**: A binary vector where an entry is zero if $\mathbf{x}$ lies on the corresponding boundary of the tetrahedron at that level [S1].
- **Sign-Vector $\mathbf{s}^{(m)}_k(\mathbf{x})$**: Represents the activation state of the ReLU MLP at point $\mathbf{x}$ [S1].
- **Lookup Table**: Precomputed entries for each level $\ell$. Each entry contains an anchor displacement $\Delta_i \in \mathbb{Z}^3$ and a tetra offset $t_i \in \{0, \dots, 5\}$ [S1].

**Steps:**
1. **Grid Neighbor Enumeration**:
   - For each resolution level $\ell \in \{0, \dots, L-1\}$, inspect the barycentric mask $\mathbf{m}^{(\ell)}(\mathbf{x})$.
   - If one or more entries of $\mathbf{m}^{(\ell)}(\mathbf{x})$ are zero, $\mathbf{x}$ lies on the corresponding boundary of tetrahedron $T^{(\ell)}(\mathbf{x})$ [S1].
   - Enumerate neighboring tetrahedra at level $\ell$ by perturbing the current tetra index $r^{(\ell)}(\mathbf{x})$ according to the zero pattern in $\mathbf{m}^{(\ell)}(\mathbf{x})$.
   - Use the precomputed lookup table. The pair $(\Delta_0, t_0) = ([0, 0, 0], t^{(\ell)}(\mathbf{x}))$ represents the current tetrahedron $T^{(\ell)}(\mathbf{x})$. Other entries specify neighbors [S1].
   - Calculate the tetra index of the $i$-th neighbor at level $\ell$:
     $$ r^{(\ell)}_i(\mathbf{x}) = a^{(\ell)}(\mathbf{x}) + \Delta_i, t_i $$
     where $a^{(\ell)}(\mathbf{x})$ is the anchor position derived from the region indicator [S1].
   - Let $K_\ell$ be the number of neighboring tetrahedra (including self) at level $\ell$. The total number of grid neighbors is $N_{\text{grid}} = K_0 K_1 \dots K_{L-1}$ [S1].
   - Form the set of grid-based neighboring regions $A_{\text{grid}}(\mathbf{x})$ by concatenating levelwise tetra indices for every combination:
     $$ \mathbf{r}_n(\mathbf{x}) = \mathbf{r}_p^{(0)}(\mathbf{x}) \oplus \mathbf{r}_q^{(1)}(\mathbf{x}) \oplus \cdots \oplus \mathbf{r}_r^{(L-1)}(\mathbf{x}) $$
     $$ A_{\text{grid}}(\mathbf{x}) = \{ \mathbf{r}_0(\mathbf{x}), \dots, \mathbf{r}_{N_{\text{grid}}-1}(\mathbf{x}) \} $$
     where $\mathbf{r}_j^{(\ell)}(\mathbf{x})$ is the tetra index of the $j$-th neighboring tetrahedron at level $\ell$ [S1].

2. **ReLU Neighbor Enumeration**:
   - Perturb the sign-vector $\mathbf{s}^{(m)}_k(\mathbf{x})$ at its zero entries to produce all adjacent ReLU regions [S1].
   - Let $n_0$ be the number of zero entries in $\mathbf{s}^{(m)}_k(\mathbf{x})$. The number of adjacent ReLU regions is $N_{\text{relu}} = 2^{n_0}$ [S1].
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
        lookup_table: Precomputed neighbor configurations for each level.
        L: Number of resolution levels.
        
    Returns:
        A_x: Set of region indicators for all adjacent parent regions.
    """
    A_grid = []
    
    # Step 1: Grid Neighbor Enumeration
    # Extract levelwise tetra indices from r_x
    # r_x is concatenation of r^(0), ..., r^(L-1)
    level_indices = []
    for l in range(L):
        # Extract index for level l from r_x
        # Assuming r^(l) is stored in a specific format within r_x
        r_l = extract_level_index(r_x, l) 
        level_indices.append(r_l)
        
    # Generate all combinations of neighbors across levels
    # K_l is the number of neighbors at level l (including self)
    # This requires iterating through all valid neighbor configurations
    # determined by the zero pattern in m_x at each level
    
    # For each level, determine valid neighbors based on m_x
    level_neighbor_lists = []
    for l in range(L):
        # Get barycentric mask for level l
        m_l = extract_level_mask(m_x, l)
        
        # Get current tetra index for level l
        r_l = level_indices[l]
        
        # Find zero entries in m_l to determine boundary adjacency
        zero_entries = find_zero_indices(m_l)
        
        # Use lookup table to find neighbors
        # The lookup table provides (delta, tetra_offset) for each neighbor type
        neighbors_l = []
        
        # Add self (anchor displacement [0,0,0], offset t^(l)(x))
        # Note: The exact mapping from r_l to anchor and offset depends on implementation
        # Assuming r_l contains the necessary info to derive anchor a^(l)(x) and offset t^(l)(x)
        anchor_l, offset_l = decode_tetra_index(r_l)
        
        # Add self
        neighbors_l.append((anchor_l, offset_l))
        
        # Add neighbors based on zero entries in m_l
        # The lookup table maps the zero pattern to specific (delta, offset) pairs
        # This part requires the specific structure of the lookup table
        # For simplicity, assume we iterate through all entries in lookup_table[l]
        # and check if they correspond to the boundary defined by zero_entries
        for entry in lookup_table[l]:
            delta, tetra_offset = entry
            # Check if this neighbor is valid based on the boundary condition
            # This check depends on the specific logic of how m_l zeros map to neighbors
            if is_valid_neighbor(zero_entries, delta, tetra_offset):
                new_anchor = anchor_l + delta
                new_offset = tetra_offset
                neighbors_l.append((new_anchor, new_offset))
                
        level_neighbor_lists.append(neighbors_l)
        
    # Generate all combinations of levelwise neighbors
    # N_grid = K_0 * K_1 * ... * K_{L-1}
    for combination in product(*level_neighbor_lists):
        # combination is a tuple of (anchor, offset) pairs for each level
        # Construct the full region indicator for this combination
        r_n = combine_level_indices(combination)
        A_grid.append(r_n)
        
    # Step 2: ReLU Neighbor Enumeration
    # Count zero entries in s_k_x
    n_0 = count_zeros(s_k_x)
    N_relu = 2 ** n_0
    
    # Generate all perturbed sign-vectors
    A_relu = []
    for i in range(N_relu):
        # Perturb s_k_x at zero entries to get s_(k,i)
        s_perturbed = perturb_sign_vector(s_k_x, i, n_0)
        A_relu.append(s_perturbed)
        
    # Step 3: Combine Neighbor Sets
    A_x = set()
    for r_i in A_grid:
        for s_j in A_relu:
            # Combine grid and ReLU parts
            # The combination operation is concatenation or XOR as per definition
            # Assuming XOR or concatenation based on the formula r_i ⊕ s_j
            combined_region = combine_regions(r_i, s_j)
            A_x.add(combined_region)
            
    return A_x

def is_valid_neighbor(zero_entries, delta, tetra_offset):
    """
    Check if a neighbor defined by delta and tetra_offset is valid
    based on the zero entries in the barycentric mask.
    This function depends on the specific logic of the lookup table.
    """
    # Placeholder for the specific logic
    # In practice, this would check if the neighbor corresponds to the boundary
    # defined by the zero entries
    return True # Placeholder
```

**Parameters and Edge Cases:**
- $L$: Number of resolution levels.
- $n_0$: Number of zero entries in the sign-vector.
- Precision: The method relies on exact detection of zero entries in $\mathbf{m}(\mathbf{x})$ and $\mathbf{s}^{(m)}_k(\mathbf{x})$. Numerical precision issues near boundaries may lead to incorrect neighbor identification [S1].
- Degenerate Input: If $\mathbf{x}$ is exactly on a vertex or edge shared by multiple cells, the barycentric mask will have multiple zero entries, requiring the enumeration of all corresponding neighbors [S1].

## Subtopics

### [Level Set Identification](22939-level-set-identification.md)
Level Set Identification is a quantitative method for locating topologically connected sets of cells within adaptive mesh refinement (AMR) datasets, where connectivity spans grid and refinement boundaries. It processes grids individually and merges labels across patches using a join tree to resolve cross-grid connections.

## Operating characteristics
- **Time Complexity**: The complexity depends on the number of levels $L$ and the number of zero entries in the barycentric mask and sign-vector. The number of grid neighbors is $N_{\text{grid}} = K_0 K_1 \dots K_{L-1}$, and the number of ReLU neighbors is $N_{\text{relu}} = 2^{n_0}$. The total number of regions to check is $N_{\text{grid}} \times N_{\text{relu}}$ [S1].
- **Memory Complexity**: Requires storage for the region indicator, barycentric mask, sign-vector, and the lookup table. The lookup table size depends on the number of neighbor configurations per level [S1].
- **Strengths**: Handles both geometric and activation boundaries; provides a complete set of adjacent regions for region equivalence testing [S1].
- **Limitations**: Computationally expensive for high-resolution grids and points near complex boundaries due to the combinatorial explosion of neighbors [S1].
- **When to Use**: When precise identification of all adjacent regions (both geometric and ReLU-based) is required, such as in isosurface extraction or region equivalence testing [S1].
- **When Not to Use**: When only face-adjacent cells in an irregular octree are needed, or when computational efficiency is critical and approximate adjacency is acceptable [S1].

## Background
Neighbor Cell Identification is part of the TetraSDF method, which uses a multi-resolution tetrahedral grid combined with a neural network for analytic isosurface extraction [S1]. The method was introduced in the paper "TetraSDF: Analytic Isosurface Extraction with Multi-resolution Tetrahedral Grid" [S1]. It addresses the challenge of identifying adjacent cells in a hybrid geometric-neural representation, enabling accurate isosurface extraction and region equivalence testing [S1].

## Sources
[S1] TetraSDF: Analytic Isosurface Extraction with Multi-resolution Tetrahedral Grid, https://arxiv.org/abs/2511.16273v4, fetched 2026-10-26
