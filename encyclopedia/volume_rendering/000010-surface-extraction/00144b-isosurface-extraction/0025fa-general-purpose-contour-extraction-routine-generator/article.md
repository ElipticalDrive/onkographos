# General-purpose Contour Extraction Routine Generator

Also called: ndarray-extract-contour

## Overview
The General-purpose Contour Extraction Routine Generator is a code generator that produces a JavaScript function to extract surfaces from multi-dimensional `ndarray` data structures [S1, unofficial]. It solves the problem of efficiently traversing grid cells and generating vertices and faces based on phase comparisons between adjacent cells [S1, unofficial]. It differs from static implementations like [Marching Cubes](23845-marching-cubes.md) by dynamically generating the extraction loop at runtime based on the array's dimensionality, iteration order, and callback signatures, allowing for flexible integration with various phase and vertex generation logic [S1, unofficial].

## How it works
The method operates by generating a specialized JavaScript function (`extractContour`) that iterates over the input arrays [S1, unofficial]. The generator analyzes the input configuration to optimize memory access patterns and loop structures [S1, unofficial].

### Inputs and Outputs
**Inputs to the Generator:**
*   `order`: An array specifying the iteration order of the array dimensions (e.g., `[1,0]` for 2D, `[2,1,0]` for 3D) [S1, unofficial].
*   `arrayArguments`: The number of input `ndarray` objects to process (e.g., `2`) [S1, unofficial].
*   `scalarArguments`: The number of extra scalar arguments passed to the `phase`, `vertex`, and `cell` callbacks (e.g., `1`) [S1, unofficial].
*   `phase`: A function `phase(a, b, s)` that computes the phase of a grid cell given array components and scalars [S1, unofficial].
*   `vertex`: A callback `vertex(x, y, ..., a00, ..., p00, ..., s)` invoked when a boundary crossing is detected. It receives grid coordinates, array values at cell corners, phases of nearby cells, and scalars [S1, unofficial].
*   `cell`: A callback `cell(v0, v1, ..., a0, ..., p0, ..., s)` invoked to add a face/cell. It receives vertex coordinates, array values, and phases for the front/back cells [S1, unofficial].

**Output:**
*   A compiled JavaScript function that, when called with the input arrays and scalars, executes the contour extraction and invokes the provided callbacks [S1, unofficial].

### Data Structures
The generated code manages several internal variables and memory pools:
*   **Shape/Stride/Offset Pointers**: For each array `i`, variables `shape(i)`, `data(i)`, `offset(i)`, and `stride(i,j)` are extracted from the `ndarray` object properties [S1, unofficial].
*   **Delta Offsets**: For each array `i` and cube corner bitmask `j` (from `1` to `2^dimension - 1`), `delta(i,j)` is precomputed as the sum of strides for set bits in the bitmask, allowing random access to cell vertices [S1, unofficial].
*   **Step Variables**: `step(i, order[j])` calculates the memory step size for each dimension based on the specified `order`, accounting for wrapping around dimensions with size 1 [S1, unofficial].
*   **Phase/Vertex Pool**: Two `Uint32` arrays, `PHASES` and `VERTEX_IDS`, are allocated using `mallocUint32` [S1, unofficial]. The pool size is `2 * \prod_{i=0}^{dimension-2} shape(order[i])` [S1, unofficial].
*   **Pointers**: `POINTER` tracks the current index in the phase/vertex pool. `VERTEX_COUNT` tracks the total number of generated vertices [S1, unofficial].
*   **Precomputed Deltas**: `pdelta(j)` and `qcube(j)` are precomputed for efficient phase lookup and iteration direction handling [S1, unofficial].

### Algorithm Steps
1.  **Validation**: The generator checks that `order` is an array, `arrayArguments` $\ge 1$, `scalarArguments` $\ge 0$, and `vertex`, `cell`, `phase` are functions. It throws an error if `order.length < 2` [S1, unofficial].
2.  **Signature Analysis**: Determine `typesig` based on `args.getters`. If `true`, use `.get()` method for array access; if `false`, use direct bracket access `[]` [S1, unofficial].
3.  **Variable Assembly**:
    *   Create variable names for array data `data(i)`, offsets `offset(i)`, strides `stride(i,j)`, and pointers `pointer(i)` [S1, unofficial].
    *   Compute `delta(i,j)` for each cube corner `j` by summing strides for set bits in the bitmask [S1, unofficial].
    *   Compute `step(i, order[j])` for iteration steps [S1, unofficial].
    *   Initialize `index(i) = 0` for all dimensions [S1, unofficial].
4.  **Pool Allocation**:
    *   Calculate `POOL_SIZE = 2 * \prod_{i=0}^{dimension-2} shape(order[i])` [S1, unofficial].
    *   Allocate `PHASES` and `VERTEX_IDS` arrays of size `POOL_SIZE` [S1, unofficial].
    *   Initialize `POINTER = 0` and `VERTEX_COUNT = 0` [S1, unofficial].
5.  **Loop Generation**: Recursively generate nested loops via `createLoop` based on `order` [S1, unofficial].
6.  **Cell Processing** (for each grid cell):
    *   **Read Local Data**: Read the value of the current cell corner (bitmask 0) into `cube(i,0)` for all arrays `i` [S1, unofficial].
    *   **Compute Phase**: Call `phase(cube(i,0), ..., scalars)` and store the result in `PHASES[POINTER]` and `pcube(0)` [S1, unofficial].
    *   **Read Neighbor Phases**: For each other cube corner `j` (1 to $2^d-1$), read `PHASES[POINTER + pdelta(j)]` into `pcube(j)` [S1, unofficial].
    *   **Check Boundary Crossing**: If `pcube(0) !== pcube(j)` for any `j`, a boundary exists [S1, unofficial].
    *   **Generate Vertex**:
        *   Read data values for all cube corners using `delta(i,j)` offsets [S1, unofficial].
        *   Call `vertex(x, y, ..., cube(i,j), ..., pcube(j), ..., scalars)` [S1, unofficial].
        *   Store `VERTEX_COUNT` in `VERTEX_IDS[POINTER]` and increment `VERTEX_COUNT` [S1, unofficial].
    *   **Generate Cell (Face)**:
        *   For each dimension `j`, check if the face perpendicular to `j` is crossed. This is determined by comparing the phase of the "base" corner (all bits set) with the "edge" corner (all bits set except `j`) [S1, unofficial].
        *   If `pcube(base) !== pcube(subset)`, call `face` with the vertex IDs of the face corners, array values, and phases [S1, unofficial].
    *   **Increment Pointer**: `POINTER += 1` [S1, unofficial].
7.  **Iteration Management**: After processing a slice, flip `pdelta` and `qcube` variables using a temporary variable to handle iteration direction changes [S1, unofficial].
8.  **Cleanup**: Free the `PHASES` and `VERTEX_IDS` pools using `freeUint32` [S1, unofficial].

### Pseudocode
The following pseudocode represents the logic of the *generated* function, rewritten in Python-like syntax for clarity.

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def extract_contour(arrays, scalars, order, phase_func, vertex_func, cell_func):
    dimension = len(order)
    if dimension < 2:
        raise ValueError("Dimension must be at least 2")
    
    array_args = len(arrays)
    scalar_args = len(scalars)
    
    # Extract array properties
    shapes = [arrays[0].shape[d] for d in range(dimension)]
    strides = [[arrays[i].stride[d] for d in range(dimension)] for i in range(array_args)]
    offsets = [arrays[i].offset for i in range(array_args)]
    data_ptrs = [arrays[i].data for i in range(array_args)]
    
    # Precompute steps for iteration
    steps = [[0] * dimension for _ in range(array_args)]
    for i in range(array_args):
        for idx, d in enumerate(order):
            step_val = strides[i][d]
            if idx > 0:
                prev_d = order[idx - 1]
                step_val -= strides[i][prev_d] * shapes[prev_d]
            steps[i][idx] = step_val
            
    # Precompute deltas for cube corners
    deltas = [[0] * (1 << dimension) for _ in range(array_args)]
    for i in range(array_args):
        for j in range(1, 1 << dimension):
            d_val = 0
            for k in range(dimension):
                if j & (1 << k):
                    d_val += strides[i][k]
            deltas[i][j] = d_val
            
    # Precompute pdelta for phase buffer offsets
    pdelta = [0] * (1 << dimension)
    for j in range(1, 1 << dimension):
        pdelta[j] = bin(j).count('1')
        
    # Pool allocation
    pool_size = 2
    for i in range(dimension - 2, -1, -1):
        pool_size *= shapes[order[i]]
    phases = [0] * pool_size
    vertex_ids = [0] * pool_size
    pointer = 0
    vertex_count = 0
    
    # Recursive grid traversal
    def iterate_cells(dim_idx, current_pointer, current_coords):
        nonlocal pointer, vertex_count
        
        if dim_idx < 0:
            # Process grid cell
            cube_vals = [[0] * (1 << dimension) for _ in range(array_args)]
            for i in range(array_args):
                cube_vals[i][0] = data_ptrs[i][offsets[i] + current_pointer]
                
            phase_args = [cube_vals[i][0] for i in range(array_args)] + list(scalars)
            pcube_0 = phase_func(*phase_args)
            phases[current_pointer] = pcube_0
            
            pcube = [0] * (1 << dimension)
            pcube[0] = pcube_0
            for j in range(1, 1 << dimension):
                pcube[j] = phases[current_pointer + pdelta[j]]
                
            has_boundary = any(pcube[0] != pcube[j] for j in range(1, 1 << dimension))
            
            if has_boundary:
                for i in range(array_args):
                    for j in range(1, 1 << dimension):
                        cube_vals[i][j] = data_ptrs[i][offsets[i] + current_pointer + deltas[i][j]]
                        
                vertex_args = list(current_coords)
                for i in range(array_args):
                    for j in range(1 << dimension):
                        vertex_args.append(cube_vals[i][j])
                vertex_args.extend(pcube)
                vertex_args.extend(scalars)
                vertex_func(*vertex_args)
                
                vertex_ids[current_pointer] = vertex_count
                vertex_count += 1
                
                base = (1 << dimension) - 1
                corner_phase = pcube[base]
                for j in range(dimension):
                    subset = base ^ (1 << j)
                    edge_phase = pcube[subset]
                    if corner_phase != edge_phase:
                        face_vertex_ids = []
                        k = subset
                        while k > 0:
                            face_vertex_ids.append(vertex_ids[current_pointer + pdelta[k]])
                            k = (k - 1) & subset
                        face_vertex_ids.append(vertex_ids[current_pointer])
                        
                        face_array_vals = []
                        for k in range(array_args):
                            if j & 1:
                                face_array_vals.extend([cube_vals[k][base], cube_vals[k][subset]])
                            else:
                                face_array_vals.extend([cube_vals[k][subset], cube_vals[k][base]])
                                
                        face_phases = [corner_phase, edge_phase]
                        face_scalars = list(scalars)
                        cell_func(*face_vertex_ids, *face_array_vals, *face_phases, *face_scalars)
                
        return
        
        dim = order[dim_idx]
        shape_dim = shapes[dim]
        for loop_idx in range(shape_dim):
            if loop_idx == 0:
                new_coords = current_coords + [1]
                new_pointer = current_pointer
            else:
                new_coords = current_coords + [loop_idx]
                new_pointer = current_pointer
                for arr_idx in range(array_args):
                    new_pointer += steps[arr_idx][dim_idx]
                    
            iterate_cells(dim_idx - 1, new_pointer, new_coords)
            
            if loop_idx < shape_dim - 1:
                for arr_idx in range(array_args):
                    current_pointer += steps[arr_idx][dim_idx]
                    
    iterate_cells(dimension - 1, 0, [])
    
    # Cleanup
    # In the generated JavaScript, freeUint32 is called on PHASES and VERTEX_IDS.
```

### Parameters and Typical Values
*   `order`: Typically matches the memory layout of the input array (e.g., `[2,1,0]` for row-major 3D) [S1, unofficial].
*   `arrayArguments`: Usually 1 or 2, depending on whether multiple fields are needed for phase calculation [S1, unofficial].
*   `scalarArguments`: Often 0 or 1 (e.g., an isosurface level) [S1, unofficial].

### Edge Cases and Pitfalls
*   **Dimension Constraint**: The dimension must be at least 2. If `order.length < 2`, the generator throws an error [S1, unofficial].
*   **Precision**: The method relies on exact equality checks (`!==`) for phase values. Floating-point precision issues may cause missed boundaries or artifacts if phases are not computed consistently [S1, unofficial].
*   **Memory Pool Size**: The pool size is fixed at generation time. If the grid dimensions change, the generator must be re-run [S1, unofficial].

## Subtopics

### Isosurface Extraction API
Provides a higher-level interface built on top of this generator, offering a nicer API for common use cases [S1, unofficial].

### Surface Nets
An example of a nicer interface built using this module, demonstrating its flexibility [S1, unofficial].

### Marching Cubes
A specific isosurface extraction algorithm that can be implemented using this generator by providing appropriate `phase`, `vertex`, and `cell` callbacks [S1, unofficial].

## Operating characteristics
*   **Time Complexity**: Proportional to the number of grid cells, as each cell is visited once [S1, unofficial].
*   **Memory Complexity**: Proportional to the size of the phase/vertex pool, which is `2 * \prod_{i=0}^{dimension-2} shape(order[i])` [S1, unofficial].
*   **Strengths**: Highly flexible; allows custom phase functions and vertex/cell generation logic. Optimizes memory access patterns based on iteration order [S1, unofficial].
*   **Limitations**: The generated code is JavaScript-specific. The interface is described as "horrible" and complex, making it difficult to use directly without understanding the internal structure [S1, unofficial]. Not suitable for general use unless the user knows exactly what they are doing [S1, unofficial].
*   **When to Use**: When a custom contour extraction routine is needed for multi-dimensional `ndarray` data in JavaScript, and flexibility in phase/vertex generation is required [S1, unofficial].

## Background
The General-purpose Contour Extraction Routine Generator is part of the `scijs` ecosystem, specifically the `ndarray-extract-contour` library [S1, unofficial]. It was designed to provide a flexible internal component for contour extraction in JavaScript, allowing other libraries like `surface-nets` to build higher-level interfaces on top of it [S1, unofficial]. The library is not peer-reviewed and is considered unofficial [S1, unofficial].

## Sources
[S1] scijs/ndarray-extract-contour, https://github.com/scijs/ndarray-extract-contour, fetched 2026-10-27 (unofficial)
