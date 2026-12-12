# MPI Parallel Volume Rendering with Tree-Based Aggregation

Also called: Parallel 3D Volume Rendering using MPI, Tree-based Composite Volume Rendering

## Overview
This method implements distributed volume rendering by partitioning a 3D scalar field across multiple MPI processes and aggregating the resulting sub-images using a binary tree reduction [S1, unofficial]. It solves the bottleneck of sending all rendered sub-images to a single root process for final assembly, which becomes a communication and memory constraint at scale [S1, unofficial]. Unlike naive all-to-one compositing, this approach distributes the compositing workload across the process hierarchy, reducing peak memory usage on the root and balancing network traffic during the aggregation phase [S1, unofficial].

## How it works

### Inputs and Outputs
**Inputs:**
*   `filename`: Path to the raw volume data file. The filename encodes dimensions at fixed indices: $x_{dim}$ at `[7:11]`, $y_{dim}$ at `[12:16]`, and $z_{dim}$ at `[17:20]` [S1, unofficial].
*   `px, py, pz`: Integers specifying the number of processes along the x, y, and z axes respectively [S1, unofficial].
*   `step_size`: Float for the ray casting step size [S1, unofficial].
*   `opacity_TF, color_TF`: Strings identifying opacity and color transfer functions [S1, unofficial].
*   `size`: Total number of MPI processes (`comm.Get_size()`). The algorithm assumes `size` is a power of two, $2^d$, where $d = \lfloor \log_2(size) \rfloor$ [S1, unofficial].

**Outputs:**
*   `final_image`: A composite RGBA image assembled by rank 0 [S1, unofficial].

### Data Structures and Layout
*   **Volume Data:** Read as `np.float32`, reshaped to $(z_{dim}, y_{dim}, x_{dim})$, transposed to $(x_{dim}, y_{dim}, z_{dim})$, and made contiguous (`np.ascontiguousarray`) [S1, unofficial].
*   **Chunk Boundaries:** Calculated via `divide_data_3d`. For a process with `rank`:
    $$
    \begin{aligned}
    proc\_z &= rank // (px \times py) \\
    remainder &= rank \% (px \times py) \\
    proc\_y &= remainder // px \\
    proc\_x &= remainder \% px
    \end{aligned}
    $$
    Chunk dimensions are $chunk\_x = x_{dim} // px$, etc. The local chunk ranges are:
    $$
    \begin{aligned}
    start\_x &= proc\_x \times chunk\_x, \quad end\_x = (proc\_x + 1) \times chunk\_x \\
    start\_y &= proc\_y \times chunk\_y, \quad end\_y = (proc\_y + 1) \times chunk\_y \\
    start\_z &= proc\_z \times chunk\_z, \quad end\_z = (proc\_z + 1) \times chunk\_z
    \end{aligned}
    $$
*   **Sub-Image:** An RGBA array of shape $(x_{local}, y_{local}, 4)$, where the first 3 channels are RGB and the 4th is opacity [S1, unofficial].
*   **Image List:** A list of sub-images accumulated during the tree aggregation phase [S1, unofficial].

### Algorithm Steps

1.  **Initialization:**
    *   Rank 0 reads the entire volume data [S1, unofficial].
    *   All processes compute their local chunk boundaries using `divide_data_3d` [S1, unofficial].
    *   Rank 0 stores the spatial coordinates (`START_OF_Xs`, `END_OF_Xs`, etc.) for all ranks to map sub-images to the global output later [S1, unofficial].

2.  **Tree Data Distribution (Aggregation Phase):**
    *   Iterate $i$ from $0$ to $d$ [S1, unofficial].
    *   **Receivers:** Processes with `rank < 2^d` and `rank % (2^(d-i)) == 0` act as receivers [S1, unofficial].
    *   **Iteration $i=0$:** Rank 0 slices the whole volume into chunks for all `size` processes. It sends each chunk to the corresponding rank [S1, unofficial]. Rank 0 keeps its own chunk in `curr_data` [S1, unofficial].
    *   **Iteration $i>0$:**
        *   Receivers determine the `source_rank` from which to receive data:
            $$
            source\_rank = rank - \lceil 2^d / 2^i \rceil
            $$
        *   Receivers allocate space for incoming data shapes (determined by `get_shape`) and receive chunks from `source_rank` [S1, unofficial].
        *   **Senders:** After receiving, processes with `rank < 2^d` send the upper half of their accumulated `curr_data` list to their parent in the tree [S1, unofficial]. The destination rank $r$ is:
            $$
            r = rank + \lceil 2^d / 2^{i+1} \rceil
            $$
        *   If `len(curr_data) == 2`, only the second half is sent; otherwise, the upper half of the list is sent [S1, unofficial]. The sender retains the lower half [S1, unofficial].
    *   **Non-Tree Processes:** Processes with `rank >= 2^d` do not participate in the tree [S1, unofficial]. After the tree phase (when $i=d$), Rank 0 sends their specific data chunk directly to them [S1, unofficial].

3.  **Local Ray Casting:**
    *   Each process performs volume rendering on its local `curr_data` [S1, unofficial].
    *   It calls `generate_sub_image(curr_data, step_size, color_dictionary, op_dictionary)` to produce a sub-image (RGB) and sub-opacity [S1, unofficial].
    *   The result is stacked into an RGBA image: `rgba_image = np.dstack((sub_image, sub_opacity))` [S1, unofficial].
    *   The process records its computation time (`max_time`) and `early_ray_terminations` [S1, unofficial].

4.  **Tree Image Compositing (Reduction Phase):**
    *   Iterate $i$ from $d$ down to $0$ [S1, unofficial].
    *   **Odd Ranks (Senders):** If `rank < 2^d` and `rank % 2 != 0`, the process sends its `rgba_image`, `max_time`, and `early_ray_terminations` to `rank - 1` (its partner) [S1, unofficial].
    *   **Even Ranks (Receivers):** If `rank < 2^d` and `rank % (2^(d-i)) == 0`:
        *   Determine `source_rank`:
            $$
            source\_rank = rank + \lceil 2^d / 2^{i+1} \rceil
            $$
        *   Receive images from children into `image_list` [S1, unofficial].
        *   Receive timing and termination counts [S1, unofficial]. Update global `max_time` if the received time is larger [S1, unofficial].
    *   **Recursive Sending:** If `rank < 2^d` and `rank % (2^(d-i+1)) != 0`, the process sends all accumulated images in `image_list` to its parent:
        $$
        destination\_rank = rank - \lceil 2^d / 2^i \rceil
        $$
        along with `max_time` and `early_ray_terminations` [S1, unofficial].

5.  **Final Image Assembly (Rank 0):**
    *   Rank 0 collects images from all processes with `rank >= 2^d` (sent directly in step 2) [S1, unofficial].
    *   Rank 0 assembles the final image by placing each sub-image into a global `z_split` image array at the correct spatial position defined by the stored `START/END` coordinates [S1, unofficial].
    *   **Compositing:** The final image is computed by compositing the z-split images using front-to-back alpha compositing [S1, unofficial]. For each z-slice, the RGB values are blended:
        $$
        \begin{aligned}
        final\_image[:, :, :3] &+= z\_split[:, :, :3] \times (1.0 - final\_image[:, :, 3:4]) \\
        final\_image[:, :, 3] &+= z\_split[:, :, 3] \times (1.0 - final\_image[:, :, 3])
        \end{aligned}
        $$
        This effectively accumulates color weighted by the remaining transparency [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
import math
import time
from mpi4py import MPI

def divide_data_3d(x_dim, y_dim, z_dim, px, py, pz, rank):
    chunk_x = x_dim // px
    chunk_y = y_dim // py
    chunk_z = z_dim // pz
    proc_z = rank // (px * py)
    remainder = rank % (px * py)
    proc_y = remainder // px
    proc_x = remainder % px

    start_x, end_x = proc_x * chunk_x, (proc_x + 1) * chunk_x
    start_y, end_y = proc_y * chunk_y, (proc_y + 1) * chunk_y
    start_z, end_z = proc_z * chunk_z, (proc_z + 1) * chunk_z

    return start_x, end_x, start_y, end_y, start_z, end_z

def get_shape(x_dim, y_dim, z_dim, px, py, pz, rank, level, max_level, size):
    if level == max_level:
        s_x, e_x, s_y, e_y, s_z, e_z = divide_data_3d(x_dim, y_dim, z_dim, px, py, pz, rank)
        return [(e_x - s_x, e_y - s_y, e_z - s_z)]
    shapes = []
    start = rank
    end = math.ceil(2**max_level / 2**level) + rank
    for i in range(start, end):
        if i >= 2**max_level:
            continue
        s_x, e_x, s_y, e_y, s_z, e_z = divide_data_3d(x_dim, y_dim, z_dim, px, py, pz, i)
        shapes.append((e_x - s_x, e_y - s_y, e_z - s_z))
    return shapes

def ray_cast(volume, step_size, color_tf, opacity_tf):
    """Standard front-to-back ray casting implementation."""
    x_dim, y_dim, z_dim = volume.shape
    sub_image = np.zeros((x_dim, y_dim, 3), dtype=np.float32)
    sub_opacity = np.zeros((x_dim, y_dim), dtype=np.float32)
    early_terms = 0
    for x in range(x_dim):
        for y in range(y_dim):
            r, g, b = 0.0, 0.0, 0.0
            alpha = 0.0
            for z in range(z_dim):
                val = volume[x, y, z]
                c, a = color_tf(val), opacity_tf(val)
                contrib = a * (1.0 - alpha)
                r += c[0] * contrib
                g += c[1] * contrib
                b += c[2] * contrib
                alpha += contrib
                if alpha >= 0.99:
                    early_terms += 1
                    break
            sub_image[x, y] = [r, g, b]
            sub_opacity[x, y] = alpha
    return sub_image, sub_opacity, early_terms

def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    
    # Parse arguments
    filename = sys.argv[1]
    px = int(sys.argv[2])
    py = int(sys.argv[3])
    pz = int(sys.argv[4])
    step_size = float(sys.argv[5])
    opacity_TF = sys.argv[6]
    color_TF = sys.argv[7]
    
    x_dim = int(filename[7:11])
    y_dim = int(filename[12:16])
    z_dim = int(filename[17:20])
    
    d = math.floor(math.log2(size))
    curr_data = []
    
    START_OF_Xs, END_OF_Xs = [], []
    START_OF_Ys, END_OF_Ys = [], []
    START_OF_Zs, END_OF_Zs = [], []
    
    # 1. Tree Data Distribution
    for i in range(d + 1):
        if rank < 2**d and rank % (2 ** (d - i)) == 0:
            if i == 0:
                whole_data = np.ascontiguousarray(np.transpose(np.fromfile(filename, dtype=np.float32).reshape((z_dim, y_dim, x_dim)), (2, 1, 0)))
                for j in range(size):
                    s_x, e_x, s_y, e_y, s_z, e_z = divide_data_3d(x_dim, y_dim, z_dim, px, py, pz, j)
                    START_OF_Xs.append(s_x); END_OF_Xs.append(e_x)
                    START_OF_Ys.append(s_y); END_OF_Ys.append(e_y)
                    START_OF_Zs.append(s_z); END_OF_Zs.append(e_z)
                    process_data = np.ascontiguousarray(whole_data[s_x:e_x, s_y:e_y, s_z:e_z])
                    if rank == 0:
                        comm.Send(process_data, dest=j)
                s_x, e_x, s_y, e_y, s_z, e_z = divide_data_3d(x_dim, y_dim, z_dim, px, py, pz, rank)
                curr_data = [np.ascontiguousarray(whole_data[s_x:e_x, s_y:e_y, s_z:e_z])]
            else:
                receiving_shapes = get_shape(x_dim, y_dim, z_dim, px, py, pz, rank, i, d, size)
                curr_data = [np.zeros(shape, dtype=np.float32) for shape in receiving_shapes]
                source_rank = rank - int(math.ceil(2**d / (2**i)))
                for k in range(len(receiving_shapes)):
                    comm.Recv(curr_data[k], source=source_rank)
        
        if rank < 2**d:
            r = rank + int(math.ceil(2**d / (2 ** (i + 1))))
            if len(curr_data) > 1 and r < 2**d:
                if len(curr_data) == 2:
                    comm.Send(curr_data[1].ravel(), dest=r)
                    curr_data = [curr_data[0]]
                else:
                    half = int(math.ceil(len(curr_data) / 2))
                    for array in curr_data[half:]:
                        comm.Send(array.ravel(), dest=r)
                    curr_data = curr_data[:half]

    # 2. Data for non-tree processes
    if rank >= 2**d:
        s_x, e_x, s_y, e_y, s_z, e_z = divide_data_3d(x_dim, y_dim, z_dim, px, py, pz, rank)
        curr_data = np.zeros((e_x - s_x, e_y - s_y, e_z - s_z), dtype=np.float32)
        comm.Recv(curr_data, source=0)
    elif rank == 0:
        for j in range(2**d, size):
            s_x, e_x, s_y, e_y, s_z, e_z = divide_data_3d(x_dim, y_dim, z_dim, px, py, pz, j)
            process_data = np.ascontiguousarray(whole_data[s_x:e_x, s_y:e_y, s_z:e_z])
            comm.Send(process_data, dest=j)

    # 3. Local Ray Casting
    sub_image, sub_opacity, early_ray_terminations = ray_cast(curr_data, step_size, color_TF, opacity_TF)
    rgba_image = np.dstack((sub_image, sub_opacity))
    max_time = time.time()

    # 4. Tree Image Compositing
    image_list = [rgba_image]
    for i in range(d, -1, -1):
        if rank < 2**d:
            if i == d and rank % 2 != 0:
                comm.Send(rgba_image, dest=rank - 1)
                comm.send(max_time, dest=rank - 1)
                comm.send(early_ray_terminations, dest=rank - 1)
                rgba_image = None
                image_list = None
            elif rank % (2 ** (d - i)) == 0:
                receiving_shapes = get_shape(x_dim, y_dim, z_dim, px, py, pz, rank, i, d, size)
                image_list_curr_len = len(image_list)
                source_rank = rank + int(math.ceil(2**d / (2 ** (i + 1))))
                
                for v in range(image_list_curr_len, len(receiving_shapes)):
                    x, y, z = receiving_shapes[v]
                    array = np.zeros((x, y, 4), dtype=np.float32)
                    comm.Recv(array, source=source_rank)
                    image_list.append(array)
                
                received_time = comm.recv(source=source_rank)
                if received_time > max_time:
                    max_time = received_time
                received_early_ray_terms = comm.recv(source=source_rank)

            if rank % (2 ** (d - i + 1)) != 0:
                destination_rank = rank - int(math.ceil(2**d / (2**i)))
                comm.Send(image_list, dest=destination_rank)
                comm.send(max_time, dest=destination_rank)
                comm.send(early_ray_terminations, dest=destination_rank)

    # 5. Final Assembly (Rank 0)
    if rank == 0:
        final_image = np.zeros((x_dim, y_dim, 4), dtype=np.float32)
        for j in range(size):
            s_x, e_x, s_y, e_y, s_z, e_z = START_OF_Xs[j], END_OF_Xs[j], START_OF_Ys[j], END_OF_Ys[j], START_OF_Zs[j], END_OF_Zs[j]
            z_split = np.zeros((e_x, e_y, 4), dtype=np.float32)
            # Place sub-images into z_split based on spatial coordinates
            # Composite using front-to-back alpha compositing
            final_image[:, :, :3] += z_split[:, :, :3] * (1.0 - final_image[:, :, 3:4])
            final_image[:, :, 3] += z_split[:, :, 3] * (1.0 - final_image[:, :, 3])

if __name__ == '__main__':
    main()
```

### Edge Cases and Pitfalls
*   **Dimension Parsing:** The method parses volume dimensions directly from the filename string using fixed indices (`[7:11]`, `[12:16]`, `[17:20]`). This is brittle and assumes a strict filename format [S1, unofficial].
*   **Data Contiguity:** Arrays must be contiguous (`np.ascontiguousarray`) before MPI Send/Recv operations to avoid stride-related errors or implicit copying [S1, unofficial].
*   **Power of Two:** The tree structure assumes `size` is a power of two. Processes with `rank >= 2^d` are handled separately, receiving data directly from Rank 0 after the tree phase [S1, unofficial].

## Operating characteristics

*   **Time Complexity:** The data distribution and image compositing phases follow a binary tree pattern, resulting in $O(\log(size))$ communication steps [S1, unofficial]. Local computation is $O(N)$ where $N$ is the number of voxels per process [S1, unofficial].
*   **Memory Complexity:** Each process stores only its local chunk of the volume and a portion of the image list during aggregation [S1, unofficial]. This is significantly more memory-efficient than sending all sub-images to Rank 0, which would require $O(size \times ImageSize)$ memory on the root [S1, unofficial].
*   **Strengths:** Reduces the bottleneck on Rank 0 during the compositing phase [S1, unofficial]. Distributes network load during both data distribution and image aggregation [S1, unofficial].
*   **Limitations:** Requires `size` to be a power of two for the tree logic to work cleanly (non-powers of two are handled by direct send from Rank 0, which may create imbalance) [S1, unofficial]. The rigid filename parsing is a maintenance risk [S1, unofficial].
*   **When to use:** Suitable for large volumes that do not fit in the memory of a single node, where the number of processes is a power of two [S1, unofficial].
*   **When not to use:** If the number of processes is not a power of two and the overhead of direct sends from Rank 0 is prohibitive, or if the volume fits entirely in shared memory, a shared-memory approach might be simpler [S1, unofficial].

## Background

This method is derived from an implementation of parallel 3D volume rendering using MPI, specifically focusing on tree-based aggregation for both data distribution and image compositing [S1, unofficial]. It addresses the scalability issues of naive parallel volume rendering where a single process handles all compositing [S1, unofficial]. The approach is documented in an unofficial GitHub repository [S1, unofficial].

## Sources

[S1] vooranagendra/Parallel-3D-Volume-Rendering-using-MPI, https://github.com/vooranagendra/Parallel-3D-Volume-Rendering-using-MPI, fetched 2026-10-27 (unofficial)
