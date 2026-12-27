# Ghost Cell Stitching for Node-Centered AMR

Also called: Ghost Cell Stitching

## Overview
Ghost Cell Stitching is a technique for handling Adaptive Mesh Refinement (AMR) data in visualization frameworks by marking coarse cells that are refined at a lower level as "ghost" cells [S1, unofficial][S3, unofficial]. This method allows structured grids to retain their native form, enabling proper trilinear interpolation at patch boundaries and hanging nodes without converting the data into an unstructured grid [S1, unofficial][S3, unofficial]. It is specifically designed for node-centered AMR data, where both sides of a level boundary form structured node-centered grids that naturally lend to trilinear interpolation [S2, unofficial]. By preserving the structured layout, it avoids the memory overhead and interpolation artifacts associated with removing refined cells or creating unstructured meshes [S1, unofficial][S3, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
- AMR dataset consisting of multiple patches (boxes) at various refinement levels [S4].
- Simulation-derived abutment information describing how boxes connect [S4].
- Scalar field values associated with grid nodes or cells [S4].

**Outputs:**
- A structured grid representation where boundary cells are augmented with "ghost" cells [S1, unofficial][S3, unofficial].
- A ghost flag array marking each cell as non-ghost, boundary ghost, or invalidation ghost [S4].
- Stitch cells (in the context of isosurface extraction) that bridge coarse and fine levels [S4].

### Data Structures
1.  **Ghost Flag Array**: An array of flags, one per grid cell, specifying whether the cell is a ghost cell [S4]. If flagged as ghost, the flag also specifies the type:
    -   **Boundary Ghost**: Cells added to provide surrounding data for interpolation or stitch cell generation [S4].
    -   **Invalidation Ghost**: Cells marked as invalid because a more accurate data representation (finer level) is available [S4].
2.  **BoxAbutment**: A data structure where `BoxAbutment[B]` lists the boxes $B_0, B_1, \dots, B_{n-1}$ that box $B$ abuts with, along with the locations of those abutments [S4]. This includes abutment for boxes at the same refinement level and nesting for boxes at different refinement levels [S4].
3.  **BoxToProcessingElement**: A map indicating which processing element (PE) each box resides on, used for parallel communication [S4].

### Steps
The method involves generating ghost data to fill boundaries between patches and levels, followed by visualization processing, and finally cleanup [S1, unofficial][S3, unofficial][S4].

1.  **Initialize (Parallel Setup)**:
    -   Each processing element identifies which boxes it has loaded [S4].
    -   Processing elements exchange information to create the `BoxToProcessingElement` map [S4].

2.  **Pack (Message Construction)**:
    -   Every processing element iterates over the boxes it owns [S4].
    -   For each box $B$, determine its abutting patches $B_i$ using `BoxAbutment[B]` [S4].
    -   For each $B_i$, extract one layer of cells in the abutment region [S4].
    -   Convert this layer into a message containing the destination box, the data, and the location of that data on the destination patch [S4].
    -   Append this message to the overall message buffer for the processing element designated by `BoxToProcessingElement[B_i]` [S4].

3.  **Exchange (Communication)**:
    -   Each processing element sends its messages to others [S4].
    -   This is typically implemented using an MPI `Alltoallv` command [S4].

4.  **Unpack (Ghost Cell Population)**:
    -   Every processing element extends its boxes with ghost cells using the incoming messages [S4].
    -   The values in these ghost cells must satisfy specific conditions to ensure consistent stitch cell generation [S4]:
        -   **Domain Boundaries**: If a ghost cell coincides with the boundary of the domain, no ghost data is needed [S4].
        -   **Adjacent Box Values**: If a ghost cell coincides with the cell of an adjacent box in the same level, the ghost cell is filled with the value from that adjacent box [S4].
        -   **Coarse Parent Values**: If no neighboring box overlapping the ghost cell exists in the same level, the ghost cell is filled with the value from the cell it refines in the parent level ($i-1$) [S4]. Since a level is always completely contained in its parent level, such a cell always exists [S4].
        -   **Level Dependency**: When generating ghost data for a box in level $i$, only data from level $i$ and parent level $i-1$ are considered [S4]. Data from finer levels ($>i$) is ignored [S4].
    -   A single layer of ghost cells around a box is always sufficient to determine appropriate stitch cell vertex values [S4].

5.  **Visualization Processing**:
    -   Most algorithms operate identically on ghost and non-ghost cells, ignoring the ghost markings during processing [S1, unofficial][S3, unofficial].
    -   The ghost flag array is used by visualization algorithms (e.g., Marching Cubes) to blank out ghost cells, preventing artifacts like cracked isosurfaces at hanging nodes [S1, unofficial][S4].

6.  **Cleanup**:
    -   After all algorithms have been applied, a module walks the data set and removes all cells or geometry resulting from a ghost cell [S1, unofficial][S3, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_ghost_cells(owned_boxes, BoxAbutment, BoxToProcessingElement, my_pe):
    """
    Generates ghost cells for AMR data in a parallel environment.
    """
    # Phase 1: Initialize (BoxToProcessingElement is pre-computed or exchanged)
    
    # Phase 2: Pack
    messages = {}
    for box in owned_boxes:
        for patch in BoxAbutment[box]:
            dest_pe = BoxToProcessingElement[patch]
            if dest_pe not in messages:
                messages[dest_pe] = []
            ghost_data = extract_boundary_layer(box, patch)
            msg = {
                'dest_box': patch,
                'data': ghost_data,
                'location': get_abutment_location(box, patch)
            }
            messages[dest_pe].append(msg)

    # Phase 3: Exchange
    received_messages = mpi_alltoallv(messages)

    # Phase 4: Unpack
    for box in owned_boxes:
        for msg in received_messages.get(my_pe, []):
            if msg['dest_box'] == box:
                fill_ghost_cells(box, msg['data'], msg['location'])

def extract_boundary_layer(box, patch):
    """Returns one layer of cells in the abutment region."""
    return box.boundary_cells(patch)

def get_abutment_location(box, patch):
    """Returns spatial coordinates of the abutment region."""
    return box.abutment_coords(patch)

def mpi_alltoallv(messages):
    """Simulates MPI Alltoallv communication."""
    received = {}
    for dest_pe, msgs in messages.items():
        if dest_pe not in received:
            received[dest_pe] = []
        received[dest_pe].extend(msgs)
    return received

def fill_ghost_cells(box, data, location):
    """Fills ghost cells in a box based on specific rules."""
    for cell in location:
        if is_domain_boundary(cell):
            continue
        if is_adjacent_box_cell(cell):
            value = get_value_from_adjacent_box(cell)
        else:
            parent_cell = get_parent_cell(cell)
            value = get_value(parent_cell)
        set_value(cell, value)
        mark_as_ghost(cell, 'boundary_ghost')

def is_domain_boundary(cell):
    """Checks if cell coincides with domain boundary."""
    return cell.on_domain_edge()

def is_adjacent_box_cell(cell):
    """Checks if cell coincides with an adjacent box in the same level."""
    return cell.neighbor_exists_in_same_level()

def get_value_from_adjacent_box(cell):
    """Retrieves value from the adjacent box."""
    return cell.neighbor_value()

def get_parent_cell(cell):
    """Finds the parent level cell that refines this cell."""
    return cell.parent_refinement()

def get_value(parent_cell):
    """Retrieves value from parent cell."""
    return parent_cell.value

def set_value(cell, val):
    """Assigns value to cell."""
    cell.value = val

def mark_as_ghost(cell, type):
    """Sets ghost flag and type."""
    cell.ghost_flag = type

def process_visualization(grid, ghost_flags):
    """Runs visualization algorithms, ignoring ghost cells."""
    for cell in grid:
        if ghost_flags[cell] == 'non_ghost':
            compute(cell)
        # Ghost cells are processed identically but results are ignored

def cleanup(grid, ghost_flags):
    """Removes ghost cells after processing."""
    for cell in grid:
        if ghost_flags[cell] != 'non_ghost':
            remove_cell(cell)
```

### Parameters
-   **Ghost Cell Count**: A single layer of ghost cells around a box is always sufficient [S4].
-   **BoxAbutment**: Requires simulation-derived abutment information [S4].

### Edge Cases and Pitfalls
-   **Hanging Nodes**: Without ghost cells, hanging nodes at patch boundaries with different refinement levels cause incorrect interpolation and cracked isosurfaces in algorithms like Marching Cubes [S1, unofficial][S3, unofficial].
-   **Memory Footprint**: Removing ghost cells before applying visualization algorithms creates an unstructured grid with a memory footprint an order of magnitude larger [S1, unofficial][S3, unofficial].
-   **Domain Boundaries**: Ghost cells coinciding with the domain boundary do not require data exchange [S4].
-   **Parallel Communication**: The approach requires collective communication (e.g., MPI Alltoallv) and cannot work in an out-of-core setting [S4].

## Operating characteristics
-   **Time Complexity**: Not given in the sources. The ghost generation phase involves communication proportional to the surface area of the patches, and the visualization phase operates in linear time with respect to the number of cells, as most algorithms ignore ghost markings [S1, unofficial][S3, unofficial][S4].
-   **Memory Complexity**: Not given in the sources. The method maintains the native structured grid memory footprint and avoids the order-of-magnitude increase associated with unstructured grids [S1, unofficial][S3, unofficial].
-   **Strengths**: Preserves structured grid efficiency; enables correct trilinear interpolation at hanging nodes; avoids cracked isosurfaces; compatible with existing visualization modules that ignore ghost flags [S1, unofficial][S3, unofficial][S4].
-   **Limitations**: Requires collective communication (not suitable for out-of-core); depends on simulation code providing abutment information; only works for node-centered AMR where boundaries form structured grids [S2, unofficial][S4].
-   **When to Use**: Node-centered AMR data where crack-free isosurfaces or correct interpolation at patch boundaries is required, and simulation data includes abutment information [S1, unofficial][S4].
-   **When Not to Use**: Cell-centered AMR (requires unstructured mesh geometry for stitching) [S2, unofficial]; out-of-core processing [S4]; when abutment information is unavailable [S4].

## Background
Ghost Cell Stitching was developed as part of the VisIt visualization framework to handle AMR data efficiently [S1, unofficial][S3, unofficial]. It addresses the challenge of interpolating data at hanging nodes in AMR grids, which previously led to artifacts like cracked isosurfaces in Marching Cubes implementations [S1, unofficial][S3, unofficial]. The method leverages the fact that for node-centered AMR, both sides of a level boundary form structured node-centered grids, allowing trilinear interpolation to work correctly when ghost cells are introduced [S2, unofficial]. The parallel implementation, described in [S4], uses abutment information from simulation codes to re-create ghost data, incurring lower costs than redistributing the entire dataset [S4].

## Sources
[S1] Visualization Tools for Adaptive Mesh Refinement Data, https://digital.library.unt.edu/ark:/67531/metadc894061/, fetched 2026-10-26 (unofficial)
[S2] CPU volume rendering of adaptive mesh refinement data, https://www.researchgate.net/publication/321321949_CPU_volume_rendering_of_adaptive_mesh_refinement_data, fetched 2026-10-26 (unofficial)
[S3] Visualization of Scalar Adaptive Mesh Refinement Data, https://digital.library.unt.edu/ark:/67531/metadc901373/?q=adaptive mesh refinement visualization ray casting, fetched 2026-10-28 (unofficial)
[S4] Efficient parallel extraction of crack-free isosurfaces from adaptive mesh refinement (AMR) data, https://doi.org/10.1109/ldav.2012.6378973, fetched 2026-11-01
