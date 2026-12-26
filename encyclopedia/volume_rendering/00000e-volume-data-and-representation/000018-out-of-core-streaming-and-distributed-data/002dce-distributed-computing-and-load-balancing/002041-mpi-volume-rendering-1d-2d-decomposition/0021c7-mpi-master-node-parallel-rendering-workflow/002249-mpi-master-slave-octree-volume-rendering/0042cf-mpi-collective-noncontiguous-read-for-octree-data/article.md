# MPI Collective Noncontiguous Read for Octree Data
Also called: MPI-IO Collective Read for Octree Blocks, Single Collective and Noncontiguous Read (MPI-IO)

## Overview
This method is a parallel I/O strategy for reading large volume datasets stored as hexahedral cell data reconstructed from node data based on octree blocks [S1]. It uses MPI-IO collective operations to allow input processors to fetch roughly equal numbers of cells from disk simultaneously [S1]. It sets itself apart from independent reading strategies by relying on `MPI_FILE_READ_ALL` to handle the noncontiguous nature of octree block data, leaving each input processor with a subset of cell data to distribute to rendering processors [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A dataset consisting of node data and octree structure data represented as 1D arrays [S1]. The data is distributed across $m$ input processors [S1].
*   **Output:** Each input processor holds a subset of the current time step's cell data to be distributed among the rendering processors [S1].

**Data Structures:**
*   **Octree Data:** Represented as 1D arrays containing node information and structural hierarchy [S1].
*   **Cell Data:** Hexahedral cells reconstructed from the node data [S1].
*   **Derived Data Type:** An MPI datatype created to describe the noncontiguous memory layout of the specific octree block data to be read [S1].

**Steps:**
1.  **Grouping:** Group cell data according to the octree data structure and the load balancing strategy [S1].
2.  **Merging Octree Data:** Merge octree data for each rendering processor to avoid duplicating node data across input processors [S1].
3.  **Derive Data Type:** Each input processor uses `MPI_TYPE_CREATE_INDEXED_BLOCK` to derive a data type from the octree data [S1]. The derived data type describes one reading pattern [S1].
4.  **Set View:** Use `MPI_FILE_SET_VIEW` to set the derived data type as the reading pattern for the current input processor [S1].
5.  **Collective Read:** Use `MPI_FILE_READ_ALL` to collectively read the data along with the other input processors [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def collective_noncontiguous_read(file_path, octree_blocks, processor_file_offset):
    # Step 1 & 2: Grouping and merging octree data per rendering processor are handled by application logic [S1].

    # Step 3: Derive data type describing the noncontiguous reading pattern
    block_lengths = [len(block.node_indices) for block in octree_blocks]
    block_offsets = [block.file_offset for block in octree_blocks]
    derived_type = {
        'block_lengths': block_lengths,
        'block_offsets': block_offsets,
        'basic_type': 'float'
    }

    # Step 4: Set view for collective I/O
    file_view = {
        'disp': processor_file_offset,
        'etype': 'float',
        'filetype': derived_type,
        'order': 'native'
    }

    # Step 5: Collective read across all input processors
    total_elements = sum(block_lengths)
    cell_data = [0.0] * total_elements
    # MPI_FILE_READ_ALL: Each input processor reads its assigned noncontiguous blocks
    # from the file according to file_view and writes to cell_data [S1].
    with open(file_path, 'rb') as f:
        for i, length in enumerate(block_lengths):
            start_pos = file_view['disp'] + file_view['filetype']['block_offsets'][i]
            f.seek(start_pos)
            cell_data[file_view['filetype']['block_offsets'][i]:file_view['filetype']['block_offsets'][i] + length] = \
                list(f.read(length))
    return cell_data
```

**Parameters and Edge Cases:**
*   **$m$ (Input Processors):** The number of processors performing the I/O [S1].
*   **Precision:** Not given in the sources.
*   **Pitfalls:** Not given in the sources.

## Subtopics

### MPI Independent Contiguous Read
An alternative file reading strategy where each input processor independently reads a contiguous chunk ($m_1$) of node data, then scans octree data to create a mapping to local node data, forwarding both to rendering processors [S1]. Rendering processors merge incoming data [S1]. Steps: 1. Each input processor independently reads a contiguous chunk ($m_1$) of node data [S1]. 2. Each input processor scans octree data to create a mapping between local node data and octree blocks [S1]. 3. Each input processor forwards node data and the map to rendering processors according to load balancing [S1]. 4. Each rendering processor merges incoming data to form complete local octree blocks of data [S1]. No inter-processor communication is needed for merging [S1]. This strategy is superior if the overhead of collective I/O becomes too high [S1].

## Operating characteristics
*   **Memory Complexity:** Memory usage is proportional to the size of the cell data subset held by each input processor [S1].
*   **Measured Performance:** Tested on LeMieux, an HP/Compaq AlphaServer with 3,000 processors, visualizing 100 million hexahedral elements (400 MB per time step) [S1]. The method was evaluated with 64 rendering processors and a 512×512 image size [S1].
*   **Strengths:** Efficient for large datasets where collective I/O is supported and beneficial [S1].
*   **Limitations:** Relies on MPI-IO support [S1]. Performance degrades if the overhead of collective I/O becomes too high [S1].
*   **When to Use:** When the dataset is large and the file system supports efficient collective I/O [S1].
*   **When Not to Use:** When the overhead of collective I/O is too high, in which case the Independent Contiguous Read variant is preferred [S1].

## Background
Presented in the context of parallel I/O strategies for volume rendering of large time-varying volume data [S1]. Used for visualizing ground motion simulation data [S1]. Evaluated on the LeMieux system at the Pittsburgh Supercomputing System [S1].

## Sources
[S1] I/O Strategies for Parallel Rendering of Large Time-Varying Volume Data, https://doi.org/10.2312/egpgv/egpgv04/031-040, fetched 2026-10-26
