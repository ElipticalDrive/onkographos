# Streaming Tetrahedral Mesh Format

Also called: Interleaved vertex-cell format, OBJ-compatible streaming format, Streaming mesh format, Streaming mesh representation

## Overview
The Streaming Tetrahedral Mesh Format is a disk layout for tetrahedral meshes that interleaves vertex definitions and cell references to enable coherent sequential access and out-of-core processing [S1]. Unlike traditional formats that require the entire vertex list in memory for dereferencing, this format allows vertices to be introduced and finalized sequentially, significantly limiting the memory footprint during streaming simplification [S1]. It extends the OBJ file format to support tetrahedral cells and vertex finalization via negative indices [S1].

## How it works
**Inputs and Outputs**
Input is a tetrahedral mesh defined by vertices and cells [S1]. Output is a stream of text records representing vertices and cells in an interleaved order [S1].

**Data Structures**
The format uses two record types:
1. **Vertex Record**: Defines a vertex with four scalar values: $x, y, z$ (3D position) and $f$ (scalar field value) [S1].
2. **Cell Record**: Defines a tetrahedral cell by indexing four vertices [S1].

**Vertex Indexing and Finalization**
Vertices are introduced sequentially into an in-core active set when needed [S1]. A vertex is finalized when it is no longer used by removing it from the active set and referencing it via a negative index in subsequent cells [S1]. This negative indexing scheme is backward compatible with the OBJ format [S1].

**Numbered Steps**
1. Initialize an empty in-core active set of vertices [S1].
2. Store vertices and elements in an interleaved sequence rather than a vertex list followed by an element list [S1].
3. For each vertex encountered: if not in the active set, write the vertex record `v x y z f`, add it to the active set, and assign it a positive stream index [S1].
4. For each tetrahedral cell: reference its four vertices [S1]. For each referenced vertex, use its positive stream index if it is currently active, or a negative index if it has been finalized [S1]. Write the cell record `t v1 v2 v3 v4` [S1].
5. After processing a cell, remove any referenced vertices that are no longer required by subsequent cells from the active set, finalizing them via negative indexing [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def write_streaming_tet_mesh(vertices, cells, output):
    """
    Writes a tetrahedral mesh in the streaming format.
    vertices: List of (x, y, z, f) tuples.
    cells: List of tuples of original vertex indices.
    output: File-like object.
    """
    active_set = {}  # Maps original vertex index to stream index
    stream_index = 0

    for cell in cells:
        # Introduce vertices not yet in the stream
        for v_idx in cell:
            if v_idx not in active_set:
                v = vertices[v_idx]
                output.write(f"v {v[0]} {v[1]} {v[2]} {v[3]}\n")
                active_set[v_idx] = stream_index
                stream_index += 1

        # Determine indices for the cell record
        cell_indices = []
        for v_idx in cell:
            stream_pos = active_set[v_idx]
            # Use positive index if active, negative if finalized [S1]
            if stream_pos in active_set.values():
                cell_indices.append(str(stream_pos + 1))  # OBJ uses 1-based indexing [G]
            else:
                # Vertex finalized: compute relative negative index [G]
                # Standard streaming OBJ extensions use a relative negative index [G]
                rel_index = -(stream_index - stream_pos)
                cell_indices.append(str(rel_index))

        output.write(f"t {' '.join(cell_indices)}\n")

        # Finalize vertices no longer needed by future cells [S1]
        # The exact trigger for finalization depends on the mesh traversal order
        # and front width constraints [S1].
        # A full implementation requires lookahead or a precomputed usage map.
        # active_set = {k: v for k, v in active_set.items() if k in next_cell}
```

**Parameters**
*   **Front Width**: The maximum number of concurrently active vertices in the in-core active set [S1].
*   **Front Span**: The maximum index difference (plus one) of the concurrently active vertices [S1].

**Edge Cases and Pitfalls**
*   The front width gives a lower bound on the memory required for dereferencing and processing the mesh [S1].
*   A low front span allows faster implementation and efficient indexing [S1].
*   Precision, boundary conditions, and degenerate input handling: Not given in the sources.

## Operating characteristics
*   **Memory Complexity**: Memory usage is bounded by the front width, which is typically much smaller than the total number of vertices [S1].
*   **Measured Performance**: The source does not provide specific performance numbers, but notes that low front span allows for faster implementation [S1].
*   **Strengths**: Low memory footprint, backward compatibility with OBJ, suitable for out-of-core processing [S1].
*   **Limitations**: Requires careful management of the active set and finalization logic [S1].
*   **When to Use**: Streaming large tetrahedral meshes for visualization or simplification with limited memory [S1].
*   **When Not to Use**: Not given in the sources.

## Background
The format was developed by Isenburg and Lindstrom for triangle meshes and extended to tetrahedral meshes by the authors of "Streaming Simplification of Tetrahedral Meshes" [S1]. It builds on the OBJ file format, extending it to handle tetrahedral cells and vertex finalization [S1]. The format is used in the context of out-of-core isosurface extraction and mesh simplification [S1].

## Sources
[S1] Streaming Simplification of Tetrahedral Meshes, https://doi.org/10.1109/tvcg.2007.21, fetched 2026-11-04
