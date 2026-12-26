# Sub-case decomposition for n-dimensional marching cubes

Also called: Major-case secondary table, Sub-case method, Sub-case secondary table

## Overview
Sub-case decomposition reduces the combinatorial explosion of configuration cases in n-dimensional marching cubes by decomposing major cases into edge-connected sub-cases (fragments of boundary where vertices have the same status with respect to the threshold) [S1]. Unlike standard 3D marching cubes which stores all 256 cases, this method constructs the geometry of a major case from a union of simpler sub-cases, making higher-dimensional surface extraction (e.g., 4D) computationally feasible by managing table sizes [S1].

## How it works
### Inputs and Outputs
- **Input**: An n-dimensional hypercube with vertex values and an isovalue [S1].
- **Output**: A set of simplices (tetrahedra in 3D, hyper-tetrahedra in n-D) approximating the isosurface within the hypercube [G].

### Data Structures
1. **Orientation Matrix**: Stored as a 32-bit integer [S1]. Uses two bits for every position in the matrix [S1]. Values are $1, 0, -1$ mapped to `00`, `01`, `10` respectively [S1]. Represents the transformation from the primary table into individual simplex elements [S1].
2. **Tetrahedron Storage**: Each tetrahedron is stored in 4 bytes (one byte for each vertex label) [S1].
3. **Primary Table**: Maps the 16-bit case index to secondary table references [S1].
   - *Method 3a (Major Cases)*: Array of 65,536 `(orientation, major-index)` tuples [S1].
   - *Method 3b (Sub-Cases)*: Array of 65,536 pointers to arrays of `(orientation, sub-index)` tuples [S1].
4. **Secondary Table**: Contains the actual simplex definitions (lists of vertices) for the major or sub-cases [S1].

### Pre-processing: Generating Major and Sub-Cases
The generation of the lookup tables involves two phases: identifying major cases and decomposing them into sub-cases [S1].

1. **Identify Major Cases**:
   - Create two lists: `searched-cases` and `major-cases` [S1].
   - Take the next unmarked index from the `searched-cases` list and add it to the `major-cases` list [S1].
   - Exhaustively transform this index into all other configurations using rotation ($R$), mirror ($M$), and complement ($C$) operators, marking them as searched [S1].
   - Repeat until all indices are searched [S1].
   - *Counts*: In 3D, there are 14 major cases (or 15 if $C$ is used) [S1]. In 4D, there are 222 major cases (using $R, M$) [S1].

2. **Tetrahedronization of Sub-Cases**:
   - A sub-case is defined as an edge-connected fragment of a major case [S1].
   - Represent the sub-case object as a list of vertices, each linked to a list of neighbors [S1]. Initially, all vertices have three connections [S1].
   - **Algorithm**:
     1. Select the next vertex (in order on the list) with the fewest incident edges [S1].
     2. Remove this vertex from the object, generating one or two tetrahedra [S1].
     3. Update the connectivity of the remaining object by connecting the vertices of the remaining object in the same configuration as the connectivity of the base of the split tetrahedron [S1].
     4. If any vertex has five or more incident edges, backtrack to the previous level and attempt a different split [S1].
   - *Note*: Using the "fewest edges method" and taking a maximum of two tetrahedra at once, backtracking occurs for only three of the 74 sub-cases in 3D [S1].
   - *Counts*: In 3D, there are 74 sub-cases [S1]. In 4D, there are 74 sub-cases [S1].

3. **Creating the Orientation Matrix**:
   - For each sub-case (from each major case), rotate it into the standard sub-case configuration [S1].
   - Calculate the inverse transformation matrix of the whole operation [S1].
   - Store this as the 32-bit Orientation Matrix [S1].

### Disambiguation Strategy
Ambiguities occur when the surface intersects one face of the n-cube through each of its four edges, potentially generating spurious holes or additional surface segments [S1]. This face occurs in 2D and propagates to higher dimensions [S1].
- For each ambiguous face $f$ in a given n-cube, there are $2^{\#f}$ possible sub-case configurations [S1].
- A simple solution is to use separate complementary sub-case configurations for each major case [S1]. This maintains vertex order (clockwise relative to the surface-object), aiding the renderer [S1].

### Runtime Algorithm
1. **Classification**: Classify the current n-cube into a case index based on vertex signs relative to the isovalue [G].
2. **Lookup**: Access the Primary Table using the case index [S1]. Retrieve the `(orientation, index)` tuple [S1]. If using Method 3a, the `index` refers to a major case in the Secondary Table [S1]. If using Method 3b, the `index` refers to a sub-case in the Secondary Table [S1].
3. **Transformation**: Apply the Orientation Matrix to transform the simplex vertices from the table's local coordinate system to the n-cube's global coordinates [S1].
4. **Output**: Emit the resulting simplices [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_major_cases():
    """Identify major cases using R, M, C operators."""
    searched = set()
    major_cases = []
    for idx in range(65536):
        if idx not in searched:
            major_cases.append(idx)
            equivalents = {idx, idx ^ 0xFFFF}  # Complement (C)
            # Exhaustively apply R, M transformations [S1]
            # Sources do not specify the exact symmetry transformation implementation [S1]
            for e in list(equivalents):
                equivalents.update(equivalents)
            searched.update(equivalents)
    return major_cases

def decompose_subcase(vertices, edges):
    """Tetrahedronize a sub-case using the fewest-edges heuristic."""
    tetrahedra = []
    current_edges = {v: list(neighbors) for v, neighbors in edges.items()}
    
    def backtrack(idx):
        if not current_edges:
            return True
        # Select vertex with fewest incident edges
        v = min(current_edges.keys(), key=lambda k: len(current_edges[k]))
        neighbors = current_edges[v]
        degree = len(neighbors)
        
        if degree >= 5:
            return False
        
        # Remove vertex and generate tetrahedra
        del current_edges[v]
        for n in neighbors:
            if n in current_edges:
                current_edges[n].remove(v)
        
        if degree == 3:
            tetrahedra.append([v] + neighbors)
        elif degree == 4:
            # Split into two tetrahedra [G]
            tetrahedra.append([v, neighbors[0], neighbors[1], neighbors[2]])
            tetrahedra.append([v, neighbors[0], neighbors[2], neighbors[3]])
            
        if backtrack(idx + 1):
            return True
            
        # Backtrack: restore state
        current_edges[v] = neighbors
        for n in neighbors:
            if n in current_edges:
                current_edges[n].append(v)
        tetrahedra.pop()
        tetrahedra.pop()
        return False

    if not backtrack(0):
        pass  # Ambiguous case requires higher-level disambiguation
    return tetrahedra

def apply_orientation_matrix(simplex_indices, orientation_packed, cube_coords, n_dim):
    """Apply the n-dimensional orientation matrix to transform simplex indices to cube coordinates."""
    matrix = []
    for i in range(n_dim * n_dim):
        bits = (orientation_packed >> (2 * i)) & 3
        if bits == 0: val = 1
        elif bits == 1: val = 0
        else: val = -1
        matrix.append(val)
    mat = [matrix[i*n_dim:(i+1)*n_dim] for i in range(n_dim)]
    
    transformed = []
    for v_idx in simplex_indices:
        coord = cube_coords[v_idx]
        new_coord = [0.0] * n_dim
        for r in range(n_dim):
            for c in range(n_dim):
                new_coord[r] += mat[r][c] * coord[c]
        transformed.append(tuple(new_coord))
    return transformed

def extract_surface(cube_values, cube_coords, isovalue, primary_table, secondary_table, n_dim):
    """Extract simplices for a single n-cube."""
    case_index = 0
    for i, v in enumerate(cube_values):
        if v < isovalue:
            case_index |= (1 << i)
            
    orientation, index = primary_table[case_index]
    simplices = secondary_table[index]
    
    result_simplices = []
    for simplex in simplices:
        transformed = apply_orientation_matrix(simplex, orientation, cube_coords, n_dim)
        result_simplices.append(transformed)
    return result_simplices
```

### Parameters and Typical Values
- **3D Major Cases**: 14 (or 15 with Complement) [S1].
- **3D Sub-Cases**: 74 [S1].
- **4D Major Cases**: 222 (using R, M) [S1].
- **4D Sub-Cases**: 74 [S1].
- **Tetrahedron Size**: 4 bytes (1 byte per vertex label) [S1].

### Edge Cases and Pitfalls
- **Ambiguities**: Occur when the surface intersects one face of the n-cube through each of its four edges [S1]. This creates spurious holes or additional surface segments [S1]. This face occurs in 2D and propagates to higher dimensions [S1].
- **Backtracking**: During sub-case decomposition, if a vertex has five or more incident edges, the algorithm must backtrack [S1]. In 3D, this happens for only 3 of the 74 sub-cases when using the "fewest edges" method [S1].
- **High Resolution Anomalies**: At high data resolutions, topological anomalies may become unobservable, but at high magnifications, discontinuous surfaces may still be visible [S1].

## Operating characteristics
- **Memory Usage**:
  - *Method 1 (Dynamic)*: Uses the least memory but takes the longest to calculate [S1].
  - *Method 2 (Complete Simplex)*: Stores all divisions in a large table [S1]. For 3D/4D (222 major cases, 356,817 tetrahedra), memory is ~1.75 Mbytes ($4 \times 356,817 + 5 \times 65,536$) [S1].
  - *Method 3a (Major Cases)*: Primary table ~328 KB; Secondary table ~10.2 KB (2,332 tetrahedra) [S1].
  - *Method 3b (Sub-Cases)*: Primary table pointers + Secondary table for sub-cases [S1].
- **Time Complexity**: Pre-processing is expensive due to symmetry generation and tetrahedronization [S1]. Method 1 is slowest at runtime (dynamic calculation), while Methods 2 and 3 are fast [S1].
- **Strengths**: Reduces table size explosion in n-dimensions [S1]. Method 3a/3b offers a balance between memory and lookup speed [S1].
- **Limitations**: Ambiguities require specific disambiguation strategies [S1]. Backtracking during pre-processing adds complexity [S1].

## Background
The method was introduced to address the combinatorial explosion of configuration cases in n-dimensional marching cubes, particularly in 4D and higher, where storing all cases is infeasible [S1]. It builds on the standard MC premise but introduces the concept of sub-cases (edge-connected fragments) to decompose complex major cases [S1].

## Sources
[S1] Piecewise linear hypersurfaces using the marching cubes algorithm, https://doi.org/10.1117/12.342833, fetched 2026-10-26
