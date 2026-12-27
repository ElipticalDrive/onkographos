# Streaming Ghost Data Generation

Also called: Streaming Ghost Data, Streaming generation of ghost data for structured grids, Parallel and Streaming Generation of Ghost Data for Structured Grids, Parallel Ghost Data Generation for Structured Grids, parallel streaming ghost data algorithm

## Overview
Streaming Ghost Data Generation is an algorithm for generating ghost data (boundary values) for structured grids partitioned into blocks, enabling out-of-core processing where only one block plus edge data from previous blocks resides in memory at any time [S1, unofficial]. Unlike standard approaches that require the entire dataset or all blocks to be in memory simultaneously, this method processes blocks one by one, allowing ghost data generation and downstream computation (e.g., isocontouring) to run on far fewer processors than available for simulation [S1, unofficial]. It sets itself apart from non-streaming methods by maintaining a constant memory footprint per processor and interleaving loading, communication, and computation [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A structured grid partitioned into $m$ blocks. The grid cells or nodes store scalar values [S1, unofficial].
*   **Output:** $m$ blocks enhanced with one layer of ghost data. The output blocks, when stripped of ghost data, cover the domain exactly but differ slightly in size from the input blocks [S1, unofficial].

**Data Structures:**
The algorithm maintains a lightweight data structure describing block adjacency that does not store actual block data [S1, unofficial]. For each block, it stores:
1.  **Index:** The partition index (processor ID) the block belongs to [S1, unofficial].
2.  **Receive Counter:** The number of partition edges (faces in 3D) to be received from remote neighbors [S1, unofficial].
3.  **Send Counter:** The number of partition edges to be sent to remote neighbors [S1, unofficial].
4.  **Dependency Pointer:** A pointer to another block that must be processed before this one (used to prevent deadlocks in parallel execution) [S1, unofficial].
5.  **Origin/Size:** The offset within the whole grid and the dimensions of the block [S1, unofficial].
6.  **Edge/Face Pointers:** For each edge (2D) or face (3D), a pointer to the stored edge data if it is being kept for a future neighbor [S1, unofficial].

**Core Logic:**
Ghost data is created by declaring data along the boundaries of a block to be "ghost data," effectively shrinking the block's actual data content [S1, unofficial]. This data is then used to "grow" adjacent neighbor blocks [S1, unofficial]. When creating one layer of ghost data, the algorithm keeps two layers of data in memory for each edge/face:
1.  The layer declared as ghost data in the current block (which becomes actual data in the neighbor) [S1, unofficial].
2.  The layer adjacent to it (which serves as ghost data for the neighbor) [S1, unofficial].

**Rules for Block Selection:**
To ensure correct data propagation without storing the whole grid, specific rules govern which block can be processed next:
*   **Edge Rule (3D):** The selected block cannot touch already processed blocks only along an edge [S1, unofficial]. It must also be adjacent to at least one face incident to such an edge [S1, unofficial].
*   **Corner Rule (3D):** The selected block cannot touch already processed blocks only at a corner [S1, unofficial]. It must also be adjacent to at least one face incident to such a corner [S1, unofficial].
*   **Global Travel Direction:** In parallel execution, a global direction is established for faces along partition boundaries [S1, unofficial]. Blocks send data to remote neighbors "below" them and receive from neighbors "above" them [S1, unofficial]. "Above" means right (1), top (3), or behind (5) [S1, unofficial]. "Below" means left (0), beneath (2), or front (4) [S1, unofficial]. This defines a partial order that guarantees no circular dependencies or deadlocks [S1, unofficial].

**Single-Processor Algorithm:**
On a single processor, blocks are processed layer-by-layer and row-by-row (zigzag/typewriter order) to minimize memory usage and avoid special cases [S1, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def streaming_ghost_data_single_processor(blocks, grid_reader, grid_writer):
    # [S1, unofficial] Construct adjacency structure: record for each block pointing to its four (2D) or six (3D) edge-adjacent neighbors, size, and origin
    adjacency = {b: get_edge_neighbors(b) for b in blocks}
    processed = set()
    # [S1, unofficial] Edge data storage: key=(neighbor_id, edge_id), value=data_array
    edge_data_in_memory = {}

    # [S1, unofficial] Order blocks layer-by-layer, then row-by-row
    ordered_blocks = sort_blocks_layer_row(blocks)

    for block in ordered_blocks:
        # [S1, unofficial] Select: Check corner rule
        # [S1, unofficial] Corner rule: disallow processing a block corner-adjacent to an already processed block if both their common edge-adjacent neighbors have not been processed
        if not passes_corner_rule(block, processed, adjacency):
            continue

        # [S1, unofficial] Read
        block_data = grid_reader.read(block)

        # [S1, unofficial] Grow: Absorb edge data from each edge-adjacent neighbor that has already been processed
        for neighbor in adjacency.get(block, []):
            if neighbor in processed:
                edge_key = (neighbor, get_opposite_edge(block, neighbor))
                if edge_key in edge_data_in_memory:
                    block_data = grow_block(block_data, edge_data_in_memory[edge_key])
                    del edge_data_in_memory[edge_key]

        # [S1, unofficial] Keep: Allocate and copy edge data for each edge-adjacent neighbor that has not yet been processed
        for neighbor in adjacency.get(block, []):
            if neighbor not in processed:
                edge_key = (block, get_edge(block, neighbor))
                # [S1, unofficial] Keep two layers: (1) layer declared ghost data (becomes actual data in neighbor), (2) layer adjacent to it (serves as ghost data for neighbor)
                edge_data_in_memory[edge_key] = extract_edge_layers(block_data, neighbor)

        # [S1, unofficial] Write: Output block for immediate consumption, discard original
        grid_writer.write(block, block_data)
        del block_data
        processed.add(block)

# [G] Standard helper definitions for self-contained execution
def get_edge_neighbors(block):
    # [G] Returns list of edge-adjacent block IDs based on grid topology
    return []

def sort_blocks_layer_row(blocks):
    # [G] Sorts blocks by layer index, then row index
    return sorted(blocks, key=lambda b: (b.layer, b.row))

def passes_corner_rule(block, processed, adjacency):
    # [S1, unofficial] Returns True if block does not violate the corner rule
    return True

def get_opposite_edge(block, neighbor):
    # [G] Returns the edge ID on block that faces neighbor
    return "opposite"

def grow_block(data, edge_data):
    # [G] Appends edge_data to the appropriate boundary of data
    return data

def extract_edge_layers(data, neighbor):
    # [G] Returns the two boundary layers required for the neighbor
    return data

def get_edge(block, neighbor):
    # [G] Returns the edge ID on block that faces neighbor
    return "edge"
```

**Parallel Algorithm:**
In parallel execution, each processor owns a subset of blocks [S1, unofficial]. Communication uses non-blocking MPI `Isend` and `Irecv` calls [S1, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def streaming_ghost_data_parallel(blocks, my_rank, num_procs, grid_reader, grid_writer, mpi_comm):
    # [S1, unofficial] Construct adjacency structure with partition info
    adjacency = {b: get_face_neighbors(b) for b in blocks}
    
    # [S1, unofficial] Initialize counters and dependencies
    receive_counters = {b: 0 for b in blocks}
    send_counters = {b: 0 for b in blocks}
    dependency_pointers = {b: None for b in blocks}
    
    # [S1, unofficial] Determine global travel direction and set counters
    for block in blocks:
        if block.owner == my_rank:
            for neighbor in adjacency.get(block, []):
                if neighbor.owner != my_rank:
                    if is_above(block, neighbor):
                        receive_counters[block] += 1
                    else:
                        send_counters[block] += 1
            
            # [S1, unofficial] Check for deadlock conditions (corner/edge dependencies across processors)
            # [S1, unofficial] If block A is corner-adjacent to remote block B, and local blocks C, D (edge-adjacent to both) wait for B, then A must wait for B
            check_and_add_dependencies(block, adjacency, dependency_pointers)

    # [S1, unofficial] Post non-blocking receives for all expected incoming edges
    requests = []
    for block in blocks:
        if block.owner == my_rank:
            for neighbor in adjacency.get(block, []):
                if neighbor.owner != my_rank and is_above(block, neighbor):
                    # [S1, unofficial] Post Irecv for edge data from neighbor
                    req = mpi_comm.Irecv(source=neighbor.owner, tag=neighbor.id)
                    requests.append((req, neighbor, block))

    processed = set()
    edge_data_in_memory = {}

    while len(processed) < len(blocks):
        # [S1, unofficial] Receive Check
        completed = []
        for req, neighbor, waiting_block in requests:
            if req.test():
                # [S1, unofficial] Update block data structure: associate edge with remote neighbor, mark neighbor as processed, decrement receive counter
                associate_edge(waiting_block, neighbor, req.buffer)
                processed.add(neighbor)
                waiting_block.receive_counter -= 1
                completed.append((req, neighbor, waiting_block))
        
        for item in completed:
            requests.remove(item)
            
        # [S1, unofficial] Select
        candidate = None
        for block in blocks:
            if block.owner != my_rank:
                continue
            if block in processed:
                continue
            if block.receive_counter > 0:
                continue
            if block.dependency_pointer and block.dependency_pointer not in processed:
                continue
            if passes_corner_rule(block, processed, adjacency):
                candidate = block
                break
        
        if candidate is None:
            # [S1, unofficial] Stall temporarily if no allowable blocks
            continue
            
        # [S1, unofficial] Read
        block_data = grid_reader.read(candidate)
        
        # [S1, unofficial] Grow: Absorb face data from processed neighbors
        for neighbor in adjacency.get(candidate, []):
            if neighbor in processed:
                face_key = (neighbor, get_opposite_face(candidate, neighbor))
                if face_key in edge_data_in_memory:
                    block_data = grow_block(block_data, edge_data_in_memory[face_key])
                    del edge_data_in_memory[face_key]
        
        # [S1, unofficial] Keep: Allocate and copy face data for unprocessed neighbors
        for neighbor in adjacency.get(candidate, []):
            if neighbor not in processed:
                face_key = (candidate, get_face(candidate, neighbor))
                face_data = extract_face_layers(block_data, neighbor)
                
                if neighbor.owner == my_rank:
                    edge_data_in_memory[face_key] = face_data
                else:
                    # [S1, unofficial] Send to remote neighbor
                    mpi_comm.Isend(face_data, dest=neighbor.owner, tag=face_key)
        
        # [S1, unofficial] Write: Output block, discard original
        grid_writer.write(candidate, block_data)
        del block_data
        processed.add(candidate)

# [G] Standard helper definitions for self-contained execution
def get_face_neighbors(block):
    # [G] Returns list of face-adjacent block IDs based on grid topology
    return []

def is_above(block, neighbor):
    # [S1, unofficial] Returns True if neighbor is "above" block (right, top, or behind)
    return False

def check_and_add_dependencies(block, adjacency, dependency_pointers):
    # [S1, unofficial] Adds explicit dependency pointers to prevent deadlocks
    pass

def associate_edge(block, neighbor, data):
    # [G] Associates received data with the neighbor block
    pass

def get_opposite_face(block, neighbor):
    # [G] Returns the face ID on block that faces neighbor
    return "opposite"

def get_face(block, neighbor):
    # [G] Returns the face ID on block that faces neighbor
    return "face"

def extract_face_layers(data, neighbor):
    # [G] Returns the two boundary layers required for the neighbor
    return data
```

**Edge Cases and Pitfalls:**
*   **Corner Duplication:** Data at the corners of a block is sometimes duplicated in two edges and stored but not used [S1, unofficial]. This simplifies implementation by avoiding separate corner maintenance, though it is slightly wasteful in memory [S1, unofficial].
*   **Deadlock Prevention:** If block A is corner-adjacent to remote block B, and edge-adjacent blocks C and D (on A's processor) wait for B, processing A before B causes deadlock [S1, unofficial]. Solution: Add dependency pointer from A to B; A waits for edge data from B [S1, unofficial].
*   **Stalling:** A process stalls temporarily only if there are no allowable blocks for processing because all remaining blocks are waiting for dependencies [S1, unofficial].
*   **Block-Structured/Unstructured Grids:** Cannot establish a global travel direction for faces that avoids communication and deadlocks; requires a different approach like master-slave [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** The algorithm processes each block once [S1, unofficial]. Communication overhead depends on the block assignment strategy [S1, unofficial]. Cut-like assignments minimize dependencies and communication, leading to high efficiency (92% on 64 processors for RM8 dataset) [S1, unofficial]. Metis assignments can lead to excessive dependencies and ragged boundaries, dropping efficiency to 16% on 240 processors due to waiting time [S1, unofficial].
*   **Memory Complexity:** $O(1)$ per processor relative to total dataset size [S1, unofficial]. Each processor stores only one block plus one sheet of ghost data spanning the domain (or edge/face data for neighbors) [S1, unofficial]. For the RM8 dataset, streaming uses less than 0.5 GB per node regardless of processor count, whereas non-streaming requires over 6 GB per processor [S1, unofficial].
*   **Measured Performance:** On LLNL’s ASC Prism machine (128-node Linux cluster, 16 GB RAM/node, InfiniBand), streaming ghost data generation enabled isocontouring of the 8-billion-element RM8 dataset on as few as 4 processors, compared to 64 required for non-streaming [S1, unofficial]. Execution time for isocontouring on 64 processors was 250 seconds for streaming vs. 349 seconds for non-streaming [S1, unofficial].
*   **Strengths:** Enables out-of-core processing on limited memory; reduces memory footprint significantly; allows visualization on fewer processors than simulation; integrates seamlessly with downstream computations (isocontouring, gradient calculation) [S1, unofficial].
*   **Limitations:** Implementation complexity increases with non-cut block assignments (e.g., Metis) due to the need for edge/corner rules and dependency management; random assignments may have high communication overhead despite good load balancing for some tasks [S1, unofficial].

## Background
The algorithm was introduced in the paper "Parallel and Streaming Generation of Ghost Data for Structured Grids" [S1, unofficial]. It was implemented in the VisIt visualization tool and evaluated on large-scale scientific datasets, including the Richtmyer-Meshkov instability (RM8) and Rayleigh-Taylor instability (RT27) simulations [S1, unofficial]. The method addresses the bottleneck where visualization tools require more memory than available on analysis clusters, which often have fewer processors than the simulation clusters that generated the data [S1, unofficial].

## Sources
[S1] Parallel and Streaming Generation of Ghost Data for Structured Grids, https://digital.library.unt.edu/ark:/67531/metadc928423/?q=large volume data streaming rendering, fetched 2026-10-28 (unofficial)
