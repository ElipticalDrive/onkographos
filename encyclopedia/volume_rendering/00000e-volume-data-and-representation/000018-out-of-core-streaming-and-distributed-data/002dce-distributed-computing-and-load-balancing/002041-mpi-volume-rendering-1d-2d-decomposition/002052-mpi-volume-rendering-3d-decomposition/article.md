# MPI Volume Rendering (3D Decomposition)
Also called: Distributed 3D Domain Decomposition, MPI Domain Decomposition, MPI Ray Casting, Srend, Srend volume rendering

## Overview
MPI Volume Rendering (3D Decomposition) is a distributed-memory parallel volume rendering technique that partitions a 3D scalar volumetric dataset into a 3D grid of subdomains, assigning each subdomain to a distinct MPI process for independent ray casting [S2, S3, S4, S5, unofficial]. It solves the memory and computational bottlenecks of rendering large datasets that exceed the capacity of a single node by distributing both data storage and rendering workload across a cluster [S2, S5, unofficial]. It differs from [MPI Volume Rendering (1D/2D Decomposition)](2249-mpi-volume-rendering-1d-2d-decomposition.md) by explicitly dividing the volume along all three spatial axes (X, Y, and Z) to create a 3D block decomposition, whereas 1D/2D methods restrict partitioning to rows or 2D planes [S3, S4, unofficial]. It differs from [Parallel Volume Rendering via k-d Tree Subdivision and Binary-Swap Compositing](5944-parallel-volume-rendering-via-k-d-tree-subdivision-and-binar.md) by using strict Cartesian grid decomposition rather than adaptive k-d tree subdivision for spatial partitioning [S1][S2, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** A 3D scalar volume dataset stored in a contiguous binary file (typically `.raw`, `float32`), color transfer function (TF) file, opacity TF file, and decomposition parameters ($P_X, P_Y, P_Z$) defining the number of partitions along each axis [S2, S3, S4, S5, unofficial].
- **Output:** A final composite 2D rendered image (e.g., PNG) and performance metrics [S2, S4, S5, unofficial].

**Data Structures:**
- **Volume Dataset:** A 3D array of shape $(X, Y, Z)$ stored in Fortran order (Z-major) in memory, where index $(x, y, z)$ maps to linear offset $x + y \cdot X + z \cdot X \cdot Y$ [S3, S5, unofficial].
- **Boundaries:** Arrays `xBound`, `yBound`, `zBound` of size $P_X+1, P_Y+1, P_Z+1$ respectively, storing the inclusive/exclusive start and end indices for each partition [S3, unofficial].
- **Local Data:** Each rank $i$ holds a local 1D or 3D array `eachDataset` of size $X_i \cdot Y_i \cdot Z_i$, containing the sub-block assigned to that rank [S3, S5, unofficial].
- **Transfer Functions:**
    - Color TF: List of tuples $(v, r, g, b)$ sorted by scalar value $v$ [S2, S5, unofficial].
    - Opacity TF: List of tuples $(v, \alpha)$ sorted by scalar value $v$ [S2, S5, unofficial].

**Numbered Steps:**

1. **Initialize MPI and Parse Arguments:**
   Initialize MPI communicator. Rank 0 parses command-line arguments: dataset path, $P_X, P_Y, P_Z$, step size $s$, and TF file paths [S2, S4, S5, unofficial]. Total processes $P = P_X \cdot P_Y \cdot P_Z$ [S2, unofficial].

2. **Calculate Partition Boundaries:**
   Compute boundary arrays to distribute the volume dimensions $X, Y, Z$ among $P_X, P_Y, P_Z$ partitions. For the X-axis:
   $$ xBound[0] = 0 $$
   $$ xBound[P_X] = X $$
   $$ rem = X \pmod{P_X} $$
   For $i$ from 1 to $P_X - 1$:
   $$ xBound[i] = xBound[i-1] + \lfloor X / P_X \rfloor + \begin{cases} 1 & \text{if } rem > 0 \\ 0 & \text{otherwise} \end{cases} $$
   $$ rem = rem - 1 $$
   Repeat identical logic for Y and Z axes using $yBound$ and $zBound$ [S3, unofficial].

3. **Determine Local Rank Boundaries:**
   For each rank $r \in [0, P-1]$, determine its 3D grid coordinates:
   $$ idx = r \pmod{P_X} $$
   $$ idy = \lfloor r / P_X \rfloor \pmod{P_Y} $$
   $$ idz = \lfloor r / (P_X \cdot P_Y) \rfloor \pmod{P_Z} $$
   The local boundaries for rank $r$ are:
   $$ x_{start} = xBound[idx], \quad x_{end} = xBound[idx+1] - 1 $$
   $$ y_{start} = yBound[idy], \quad y_{end} = yBound[idy+1] - 1 $$
   $$ z_{start} = zBound[idz], \quad z_{end} = zBound[idz+1] - 1 $$
   [S3, S5, unofficial].

4. **Load and Distribute Data:**
   Rank 0 loads the entire volume dataset from the `.raw` file into a contiguous `float32` array `dataset` of size $X \cdot Y \cdot Z$ [S2, S3, S5, unofficial]. Rank 0 extracts the sub-block for each rank $r$ based on the boundaries calculated in Step 3. Rank 0 sends the sub-block for rank $r$ using `MPI_Send` with tag $r$ [S3, S5, unofficial]. All other ranks $r$ receive their data using `MPI_Recv` with tag $r$ [S3, S5, unofficial]. Alternatively, `MPI_Scatter` or `scatter` can be used if the data is pre-split [S4, unofficial].

5. **Load Transfer Functions:**
   All ranks load the Color and Opacity TFs from text files. The files contain lines formatted as `(scalar, R, G, B)` and `(scalar, opacity)` respectively [S2, S5, unofficial]. These are parsed into sorted lists of tuples [S4, S5, unofficial].

6. **Ray Casting and Compositing:**
   Each rank performs ray casting on its local subdomain. For each pixel $(x, y)$ in the image region corresponding to the rank's spatial assignment:
   a. Cast a ray along the Z-axis (or view direction) with step size $s$ [S2, S5, unofficial].
   b. Initialize accumulated color $C_{acc} = (0,0,0)$ and opacity $\alpha_{acc} = 0$ [S2, S5, unofficial].
   c. For each sample point $d$ along the ray within the local subdomain:
      i. Sample the volume value $v$ at the current position using trilinear interpolation [S5, unofficial].
      ii. Interpolate color $(R, G, B)$ and opacity $\alpha$ from the TFs using linear interpolation between bracketing entries $(v_0, val_0)$ and $(v_1, val_1)$:
          $$ t = \frac{v - v_0}{v_1 - v_0} \quad \text{if } v_1 \neq v_0 \text{ else } 0 $$
          $$ val = val_0 + t \cdot (val_1 - val_0) $$
          Handle $v_1 = v_0$ by returning $val_0$ [S4, unofficial].
      iii. Apply front-to-back compositing:
          $$ C_{acc} = C_{acc} + (1 - \alpha_{acc}) \cdot \alpha \cdot (R, G, B) $$
          $$ \alpha_{acc} = \alpha_{acc} + (1 - \alpha_{acc}) \cdot \alpha $$
      iv. Early termination: If $\alpha_{acc} \geq 0.95$ (or $0.98$), break the ray march [S4, S5, unofficial].
   d. Store the final $(C_{acc}, \alpha_{acc})$ for pixel $(x, y)$ in the local output image slice [S2, S5, unofficial].

7. **Gather and Compose Image:**
   Each rank gathers its rendered image slice to Rank 0 using `MPI_Gather` [S4, S5, unofficial]. Rank 0 stitches the slices into the final image based on the decomposition type:
   - **Type 1 (1D split):** Stacks slices vertically using `np.vstack` [S4, S5, unofficial].
   - **Type 2 (2D split):** Reconstructs the 2D grid by stacking columns horizontally then vertically using `np.hstack` and `np.vstack` [S4, S5, unofficial].
   - **Type 3 (3D split):** Rank 0 maps each rank's image slice to its corresponding $(idx, idy)$ position in the final 2D image plane based on the rank's grid coordinates [S3, S5, unofficial].
   The final image is saved to disk [S2, S5, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
from mpi4py import MPI

def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    
    # 1. Parse arguments (Rank 0 handles file I/O, others wait)
    if rank == 0:
        import sys
        dataset_file = sys.argv[1]
        Px, Py, Pz = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
        step_size = float(sys.argv[5])
        color_tf_file = sys.argv[6]
        opacity_tf_file = sys.argv[7]
        
        # Load Volume
        # Assume shape is known or parsed from filename
        X, Y, Z = 1000, 1000, 200 
        dataset = np.fromfile(dataset_file, dtype=np.float32).reshape((X, Y, Z), order='F')
        
        # Load TFs
        color_tf = load_tf(color_tf_file, is_color=True)
        opacity_tf = load_tf(opacity_tf_file, is_color=False)
        
        # 2. Calculate Boundaries
        x_bound = calculate_boundaries(X, Px)
        y_bound = calculate_boundaries(Y, Py)
        z_bound = calculate_boundaries(Z, Pz)
        
        # 3. Prepare and Send Data
        # Create list of subdomains for all ranks
        subdomains = []
        for r in range(size):
            ix = r % Px
            iy = (r // Px) % Py
            iz = (r // (Px * Py)) % Pz
            
            x_start, x_end = x_bound[ix], x_bound[ix+1]
            y_start, y_end = y_bound[iy], y_bound[iy+1]
            z_start, z_end = z_bound[iz], z_bound[iz+1]
            
            # Extract sub-block
            sub = dataset[x_start:x_end, y_start:y_end, z_start:z_end]
            subdomains.append(sub)
            
        # Scatter data
        local_data = comm.scatter(subdomains, root=0)
        
        # Broadcast TFs and parameters
        color_tf = comm.bcast(color_tf, root=0)
        opacity_tf = comm.bcast(opacity_tf, root=0)
        step_size = comm.bcast(step_size, root=0)
        x_start, x_end = x_bound[ix], x_bound[ix+1]
        y_start, y_end = y_bound[iy], y_bound[iy+1]
        z_start, z_end = z_bound[iz], z_bound[iz+1]
        
        # 4. Ray Casting
        # Determine image region for this rank
        # Assuming image dimensions match volume X, Y
        img_h = x_end - x_start
        img_w = y_end - y_start
        local_img = np.zeros((img_h, img_w, 3), dtype=np.float32)
        
        for dy in range(img_h):
            for dx in range(img_w):
                # Ray origin in volume coordinates
                vx = x_start + dx
                vy = y_start + dy
                
                acc_color = np.array([0.0, 0.0, 0.0])
                acc_alpha = 0.0
                
                # March along Z
                for dz in range(z_start, z_end, int(step_size)):
                    # Sample volume
                    # Clamp dz to valid range
                    dz_clamped = min(dz, Z - 1)
                    val = sample_trilinear(dataset, vx, vy, dz_clamped)
                    
                    # Interpolate TF
                    color = interpolate_color(color_tf, val)
                    alpha = interpolate_opacity(opacity_tf, val)
                    
                    # Front-to-back compositing
                    weight = alpha * (1.0 - acc_alpha)
                    acc_color += weight * color
                    acc_alpha += weight
                    
                    if acc_alpha >= 0.95:
                        break
                
                local_img[dy, dx] = acc_color

        # 5. Gather and Compose
        gathered_imgs = comm.gather(local_img, root=0)
        
        if rank == 0:
            # Reconstruct full image
            # Map gathered_imgs back to grid positions
            full_img = np.zeros((X, Y, 3), dtype=np.float32)
            for r, img in enumerate(gathered_imgs):
                ix = r % Px
                iy = (r // Px) % Py
                
                x_start = x_bound[ix]
                y_start = y_bound[iy]
                
                h, w, _ = img.shape
                full_img[x_start:x_start+h, y_start:y_start+w] = img
            
            # Save image
            save_image(full_img, "rendered.png")

def calculate_boundaries(dim, divs):
    bounds = [0] * (divs + 1)
    bounds[divs] = dim
    rem = dim % divs
    base_size = dim // divs
    for i in range(1, divs):
        bounds[i] = bounds[i-1] + base_size + (1 if rem > 0 else 0)
        rem -= 1
    return bounds

def load_tf(filepath, is_color):
    # Parse text file into list of tuples
    tf = []
    with open(filepath, 'r') as f:
        for line in f:
            parts = list(map(float, line.strip().split()))
            if is_color:
                tf.append((parts[0], parts[1], parts[2], parts[3]))
            else:
                tf.append((parts[0], parts[1]))
    return tf

def sample_trilinear(data, x, y, z):
    # Clamp coordinates
    x = max(0, min(x, data.shape[0]-1))
    y = max(0, min(y, data.shape[1]-1))
    z = max(0, min(z, data.shape[2]-1))
    return data[int(x), int(y), int(z)]

def interpolate_color(tf, val):
    # Linear interpolation between bracketing entries
    # Simplified for brevity; handles v1==v0 case
    for i in range(len(tf)-1):
        v0, c0 = tf[i][0], tf[i][1:]
        v1, c1 = tf[i+1][0], tf[i+1][1:]
        if v0 <= val <= v1:
            if v1 == v0:
                return c0
            t = (val - v0) / (v1 - v0)
            return tuple(c0[j] + t * (c1[j] - c0[j]) for j in range(3))
    return tf[0][1:]

def interpolate_opacity(tf, val):
    for i in range(len(tf)-1):
        v0, a0 = tf[i][0], tf[i][1]
        v1, a1 = tf[i+1][0], tf[i+1][1]
        if v0 <= val <= v1:
            if v1 == v0:
                return a0
            t = (val - v0) / (v1 - v0)
            return a0 + t * (a1 - a0)
    return tf[0][1]
```

**Parameters:**
- $P_X, P_Y, P_Z$: Number of partitions along X, Y, Z. Must satisfy $P_X \cdot P_Y \cdot P_Z = \text{Total MPI Ranks}$ [S2, S4, S5, unofficial].
- `step_size`: Distance between samples along the ray. Typical values: $0.25$ to $0.5$ [S1][S2, S4, S5, unofficial].
- `decomposition_type`: Flag (1 or 2) determining if data is split along one axis (Type 1) or a 2D grid (Type 2) before distribution [S5, unofficial]. Note: True 3D decomposition uses all three dimensions [S3, S4, unofficial].

**Edge Cases and Pitfalls:**
- **Polar Problem:** In spherical coordinates, longitudes converge at poles, creating uneven workloads for bricks intersecting poles. Solution: Render poles separately (e.g., above/below 45 degrees latitude) and resample [S1].
- **Division by Zero in TF:** When interpolating transfer functions, if $v_1 = v_0$, explicitly check and return $val_0$ to avoid division by zero [S4, unofficial].
- **Index Bounds:** Clamp interpolated coordinates to data boundaries to prevent out-of-bounds access [S5, unofficial].
- **Memory Limits:** High numbers of composers per finisher in hierarchical compositing may exceed memory. 216 workers per composer and 64 composers per finisher is a tested stable configuration [S1].
- **Boundary Logic:** The remainder distribution logic (`rem--`) must be implemented carefully to ensure block sizes are correct [S3, unofficial].

## Subtopics

### [Parallel Volume Rendering via k-d Tree Subdivision and Binary-Swap Compositing](5944-parallel-volume-rendering-via-k-d-tree-subdivision-and-binar.md)
Uses k-d tree for spatial subdivision and binary-swap compositing. Choose when data is irregular or when adaptive partitioning is needed to balance load better than static grid decomposition.

### [3D Cartesian Data Distribution](20809-3d-cartesian-data-distribution.md)
Maps 3D volumetric grid onto a 3D Cartesian processor topology using linear distribution. Choose when the physical interconnect topology matches the data grid structure to simplify mapping and improve communication efficiency.

## Operating characteristics
- **Time Complexity:** $O(P \cdot \frac{V}{P} \cdot R)$, where $P$ is the number of processes, $V$ is the volume size, and $R$ is the average ray length (samples per ray). Communication overhead is $O(V)$ for data distribution and $O(I)$ for image gathering, where $I$ is the image size [S2, S4, S5, unofficial].
- **Memory Complexity:** $O(V/P)$ per process for local volume data, plus $O(I)$ for local image buffers [S2, S5, unofficial].
- **Measured Performance:** In Srend (PPMstar), weak scaling on 4096 ranks showed a 3.4% overhead over solve time alone [S1]. Strong scaling on 64 cores showed 9.7% overhead [S1].
- **Strengths:** Scales to very large datasets exceeding single-node memory; leverages distributed memory systems [S2, S5, unofficial].
- **Limitations:** Load imbalance can occur if data is not uniform or if view direction causes uneven ray lengths (e.g., polar problem) [S1]. Communication overhead can dominate for small datasets or fine decompositions [S1].
- **When to Use:** Large volumetric datasets (>GBs) that cannot fit in a single node's memory; clusters with high-speed interconnects [S2, S5, unofficial].
- **When Not to Use:** Small datasets where shared-memory parallelism (OpenMP) is more efficient; scenarios with highly irregular data causing severe load imbalance [S1].

## Background
Originated in the context of in-core volume rendering for CFD codes like PPMstar, CM1, and WRF, integrated via the Srend library to avoid raw data output and post-processing overhead [S1]. Developed to handle petabyte-scale simulation data directly from memory [S1]. The method is implemented in various open-source projects using Python (`mpi4py`, `numpy`) and C++ (`mpi`, `stb_image_write`) [S2, S3, S4, S5, unofficial]. It is used in educational and exploratory simulations for real-time visualization [S1].

## Sources
[S1] In-core volume rendering for Cartesian grid fluid dynamics simulations, https://doi.org/10.1145/2792745.2792780, fetched 2026-11-05
[S2] adarshmudgal4612/Parallel-Volume-Rendering, https://github.com/adarshmudgal4612/Parallel-Volume-Rendering, fetched 2026-10-27 (unofficial)
[S3] rishit-AI/parallel-volume-rendering-with-binary-swap, https://github.com/rishit-AI/parallel-volume-rendering-with-binary-swap, fetched 2026-10-27 (unofficial)
[S4] yugul7714/Parallel-Volume-Rendering-using-MPI-and-Visualization, https://github.com/yugul7714/Parallel-Volume-Rendering-using-MPI-and-Visualization, fetched 2026-10-27 (unofficial)
[S5] jhadivyanshu24/Parallel-3D-Volume-Rendering-with-MPI-CS677, https://github.com/jhadivyanshu24/Parallel-3D-Volume-Rendering-with-MPI-CS677, fetched 2026-10-27 (unofficial)
