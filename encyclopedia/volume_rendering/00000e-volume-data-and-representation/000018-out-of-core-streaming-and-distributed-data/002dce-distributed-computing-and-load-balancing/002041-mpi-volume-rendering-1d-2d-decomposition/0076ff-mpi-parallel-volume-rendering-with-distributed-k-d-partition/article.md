# MPI Parallel Volume Rendering with Distributed k-d Partitioning

Also called: HIAC Software Rendering Parallel Algorithm (SP2), MPI software rendering, distributed k-d partitioning

## Overview
This method is a parallel software rendering algorithm for high-accuracy volume rendering that performs exact analytic or numerical integration for each primary color per pixel, distributed across nodes via MPI [S1]. It distinguishes itself from sibling methods by distributing the entire dataset to all nodes and using a distributed k-d partitioning algorithm to create load-balanced partitions based on bounding box statistics, avoiding data movement during the balancing phase [S1]. Unlike hardware-accelerated approaches, this method is strictly software-based to handle high-accuracy integration [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D scalar dataset (e.g., tetrahedral or hexahedral mesh), a viewpoint, and output image dimensions (`image_width`, `image_height`) [S1].
*   **Output:** A final RGB image written to disk [S1].

**Data Structures:**
*   **Dataset:** Distributed in its entirety to all MPI nodes [S1].
*   **Frame Buffers:** Each node maintains three separate frame buffers (Red, Green, Blue) for its assigned image tiles [S1].
*   **Bounding Boxes:** Used for load balancing statistics exchange [S1].

**Numbered Steps:**
1.  **Distribution:** The entire dataset is distributed to all nodes of the MPI cluster [S1].
2.  **Load Balancing:** For each viewpoint, nodes run a distributed k-d partitioning algorithm [S1]. Only bounding box statistics are exchanged between nodes until a satisfactory balance is achieved [S1]. No actual volume data moves during this phase [S1].
3.  **Visibility Ordering:** Each node calculates a visibility ordering for its local partition of the data [S1].
4.  **Integration:** Each node performs volume rendering integrations on its partition [S1]. For $n$ cells, if cell $i$ projects onto $p_i$ pixels, the total number of integrations required is:
    $$ \sum_{i=1}^n (3p_i) $$
    where the factor of 3 accounts for the three primary colors (R, G, B) [S1].
5.  **Tile Generation:** The integration results are stored in three separate frame buffers (R, G, B) on each node, resulting in a tile of the final image per node [S1].
6.  **Color Master Assembly:** Green frame buffer tiles are sent to a "green master" node, red tiles to a "red master" node, and blue tiles to the "blue master" node via the interconnect switch [S1]. Each master node assembles its final monochromatic image [S1].
7.  **Final Composition:** The green, red, and blue master nodes send their assembled images to an overall master node [S1]. The overall master accumulates the three frame buffers into the final RGB image and writes it to disk [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def main(image_width, image_height):
    rank = 0  # MPI_COMM_WORLD.Get_rank()
    size = 1  # MPI_COMM_WORLD.Get_size()

    # Step 1: Distribution
    dataset = None  # MPI_Bcast(root=0)

    # Step 2: Load Balancing
    # Distributed k-d partitioning runs here; nodes exchange bounding box statistics until balance is achieved [S1].
    partitions = [None] * size

    # Step 3 & 4: Visibility Ordering and Integration
    # Each node processes its partition. Threading is not used [S1].
    local_r = [[0.0] * image_width for _ in range(image_height)]
    local_g = [[0.0] * image_width for _ in range(image_height)]
    local_b = [[0.0] * image_width for _ in range(image_height)]

    for cell in partitions[rank]:
        # Project cell to pixel coordinates. Not given in the sources [S1].
        visible_pixels = []
        for pixel in visible_pixels:
            # Exact analytic or numerical integration per channel. Not given in the sources [S1].
            local_r[pixel[1]][pixel[0]] = 0.0
            local_g[pixel[1]][pixel[0]] = 0.0
            local_b[pixel[1]][pixel[0]] = 0.0

    # Step 6: Color Master Assembly
    green_master, red_master, blue_master = 0, 1, 2

    if rank == green_master:
        green_image = local_g[:]
        for r in range(size):
            if r != green_master:
                # Receive tile from rank r. Not given in the sources [S1].
                pass
        # Send assembled green image to overall master. Not given in the sources [S1].
    elif rank == red_master:
        red_image = local_r[:]
        for r in range(size):
            if r != red_master:
                pass
    elif rank == blue_master:
        blue_image = local_b[:]
        for r in range(size):
            if r != blue_master:
                pass

    # Step 7: Final Composition
    if rank == 0:
        # Receive assembled R, G, B images from masters. Not given in the sources [S1].
        final_rgb = []
        write_to_disk(final_rgb)

def write_to_disk(img):
    # Save final RGB image to storage. Not given in the sources [S1].
    pass
```

**Parameters:**
*   **Number of Nodes:** Tested on 4, 8, 16, 32, 64, and 128 nodes [S1].
*   **Dataset Size:** 600,000 tetrahedra (for timing benchmarks) [S1].

**Edge Cases and Pitfalls:**
*   **Gathering Bottleneck:** The gathering operation (Step 6/7) becomes a bottleneck at around 32 processors, causing the speed-up curve to flatten [S1].
*   **No Threading:** The algorithm does not use threading for rendering [S1].

## Operating characteristics
*   **Time Complexity:** The total number of integrations is $\sum_{i=1}^n (3p_i)$ [S1].
*   **Measured Performance (SP2, 600,000 tetrahedra):**
    *   4 nodes: 39.69s (Load balance: 0.09s, Sort/Render: 39.17s, Gather: 0.43s) [S1]
    *   8 nodes: 15.79s (Load balance: 0.09s, Sort/Render: 13.30s, Gather: 2.40s) [S1]
    *   16 nodes: 9.64s (Load balance: 0.08s, Sort/Render: 6.09s, Gather: 2.75s) [S1]
    *   32 nodes: 4.24s (Load balance: 0.08s, Sort/Render: 2.64s, Gather: 1.52s) [S1]
    *   64 nodes: 6.47s (Load balance: 0.08s, Sort/Render: 3.30s, Gather: 3.09s) [S1]
    *   128 nodes: 2.15s (Load balance: 0.08s, Sort/Render: 1.02s, Gather: 1.05s) [S1]
*   **Scaling:** Speed-up flattens around 32 processors due to the gathering bottleneck [S1].
*   **Strengths:** High accuracy via exact analytic/numerical integration; load balancing without data movement during partitioning [S1].
*   **Limitations:** Gathering operation bottleneck; no threading; software-only rendering [S1].

## Background
This method was developed for the HIAC (High Accuracy Hardware-Assisted) renderer, specifically adapted for the IBM SP2 supercomputer using MPI [S1]. It was designed to handle meshes with tetrahedral and hexahedral cells, requiring software-based rendering for high accuracy [S1].

## Sources
[S1] Parallelizing a High Accuracy Hardware-Assisted Volume Renderer for Meshes with Arbitrary Polyhedra, https://digital.library.unt.edu/ark:/67531/metadc1406332/?q=texture slicing volume rendering, fetched 2026-10-28
