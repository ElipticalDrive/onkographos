# Out-of-Core Sampling


## Overview
Out-of-core sampling is a technique for training neural volume representations on datasets that exceed available system memory by maintaining a buffer of randomly selected 3D blocks in RAM, asynchronously streaming data to support random access without page swapping [S1]. It differs from virtual memory-based approaches (like `CreateFileMapping`) by avoiding the massive page fault overhead caused by uniformly random coordinate access, and from structured streaming methods by decoupling spatial locality from sampling order to maximize I/O bandwidth utilization on random-access storage [S1].

## How it works
**Inputs:**
*   A large volume dataset stored on disk (e.g., NVMe SSD) [S1].
*   Buffer size parameters: $R$ (total blocks in buffer) and $S$ (blocks to refresh per step) [S1].

**Outputs:**
*   Interpolated sample values $(x, y, z, \text{value})$ for neural network training [S1].

**Data Structures:**
*   **Random Buffer:** A collection of $R$ 3D blocks held in system memory [S1].
*   **Block Layout:** Each block is approximately 64KB in size [S1]. The actual shape of a 3D block does not significantly impact training performance or quality, but the size is chosen to balance streaming performance and data scalability [S1].
*   **Ghost Voxels:** If trilinear interpolation is enabled, each block includes a layer of additional "ghost" voxels surrounding the core data to support neighbor access [S1].

**Parameters:**
*   $R = 65536$: Default total number of blocks in the random buffer [S1].
*   $S = 1024$: Default number of blocks to refresh in each subsequent sampling step [S1].
*   Storage: NVMe SSD is recommended for superior random read bandwidth [S1].

**Algorithm:**

1.  **Initialization (Warm-up):**
    *   For the first sampling step, initialize all $R$ blocks in the buffer by streaming them from disk. This "warms up" the random buffer [S1].

2.  **Sampling Loop (for each training step):**
    *   **Refresh:** Select $S$ blocks from the buffer (where $S \le R$) and asynchronously stream fresh data from the disk to replace their contents [S1].
    *   **Synchronization:** Perform a synchronization step to ensure the asynchronous I/O operations for the $S$ blocks are complete before sampling begins. This simplifies implementation at the cost of lower effective I/O bandwidth compared to a fully asynchronous design [S1].
    *   **Block Selection:** Randomly select one block index $b$ from the $R$ available blocks in the buffer [S1].
    *   **Voxel Selection:** Randomly select a voxel index $(i, j, k)$ within the selected block $b$ [S1].
    *   **Coordinate Calculation:** Calculate the global voxel coordinates $(x_c, y_c, z_c)$ corresponding to $(i, j, k)$ in the original volume domain [S1].
    *   **Jittering:** Generate jitter offsets $X, Y, Z$ from a uniform distribution $U[-0.5, 0.5]$ [S1].
    *   **Sample Point:** Compute the final sample coordinates:
        $$ x = x_c + X $$
        $$ y = y_c + Y $$
        $$ z = z_c + Z $$
    *   **Interpolation:** Retrieve the sample value by interpolating the voxel at $(x_c, y_c, z_c)$ and its neighbors using the data currently in the buffer block $b$ [S1]. If trilinear interpolation is used, the ghost voxels provide the necessary neighbor values [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import random

class OutOfCoreSampler:
    def __init__(self, dataset, R=65536, S=1024, use_trilinear=True):
        self.R = R
        self.S = S
        self.use_trilinear = use_trilinear
        self.dataset = dataset
        self.buffer = [None] * R
        # Map buffer index to disk location (offset/size)
        # The source does not specify the exact mapping algorithm for random 3D regions to disk offsets [S1].
        self.block_locations = [self._map_random_3d_to_disk(i) for i in range(self.R)]

    def _map_random_3d_to_disk(self, index):
        # Placeholder for dataset-specific logic to map a random 3D coordinate to a disk offset.
        # The source states blocks are randomly mapped to 3D regions [S1].
        return {"offset": index * 64 * 1024, "size": 64 * 1024}

    def warm_up(self):
        """Initialize all blocks in the buffer."""
        for i in range(self.R):
            self.buffer[i] = self.dataset.read_block(self.block_locations[i])
            if self.use_trilinear:
                self.buffer[i] = self._add_ghost_voxels(self.buffer[i])

    def sample(self):
        """Perform one sampling step."""
        # 1. Refresh S blocks asynchronously
        refresh_indices = random.sample(range(self.R), self.S)
        async_handles = []
        for idx in refresh_indices:
            async_handles.append(self._async_read_block(idx, self.block_locations[idx]))

        # 2. Synchronize to ensure data is ready
        for handle in async_handles:
            self._wait_for_io_completion(handle)

        # 3. Randomly select a block
        block_idx = random.randint(0, self.R - 1)
        block_data = self.buffer[block_idx]

        # 4. Randomly select a voxel within the block
        shape = block_data.shape
        local_i = random.randint(0, shape[0] - 1)
        local_j = random.randint(0, shape[1] - 1)
        local_k = random.randint(0, shape[2] - 1)

        # 5. Calculate global voxel center coordinates
        global_x, global_y, global_z = self._local_to_global(local_i, local_j, local_k, block_idx)

        # 6. Jitter the voxel center
        X = random.uniform(-0.5, 0.5)
        Y = random.uniform(-0.5, 0.5)
        Z = random.uniform(-0.5, 0.5)

        sample_x = global_x + X
        sample_y = global_y + Y
        sample_z = global_z + Z

        # 7. Interpolate
        if self.use_trilinear:
            value = self._trilinear_interpolate(block_data, local_i, local_j, local_k, X, Y, Z)
        else:
            value = block_data[local_i][local_j][local_k]

        return (sample_x, sample_y, sample_z, value)

    def _add_ghost_voxels(self, block_data):
        # Add a layer of voxels around the block for neighbor access
        # Implementation detail: pad with edge values to support boundary interpolation
        h, w, d = len(block_data), len(block_data[0]), len(block_data[0][0])
        padded = [[[0] * (d + 2) for _ in range(w + 2)] for _ in range(h + 2)]
        for i in range(h):
            for j in range(w):
                for k in range(d):
                    padded[i+1][j+1][k+1] = block_data[i][j][k]
        # Fill ghost layer with edge values
        for i in range(h + 2):
            for j in range(w + 2):
                for k in range(d + 2):
                    if padded[i][j][k] == 0:
                        padded[i][j][k] = block_data[0][0][0]
        return padded

    def _async_read_block(self, buffer_idx, location):
        # Initiate non-blocking I/O
        return {"buffer_idx": buffer_idx, "location": location}

    def _wait_for_io_completion(self, handle):
        # Block until the specific async read is done
        pass

    def _local_to_global(self, i, j, k, block_idx):
        # Convert local block coordinates to global volume coordinates
        # Requires mapping block_idx to its spatial position in the volume
        # The source does not specify the exact coordinate mapping logic [S1].
        return (i, j, k)

    def _trilinear_interpolate(self, data, i, j, k, dx, dy, dz):
        # Standard trilinear interpolation using data[i,j,k] and neighbors
        # dx, dy, dz are the jitter values (X, Y, Z)
        v000 = data[i][j][k]
        v100 = data[i+1][j][k]
        v010 = data[i][j+1][k]
        v001 = data[i][j][k+1]
        v110 = data[i+1][j+1][k]
        v101 = data[i+1][j][k+1]
        v011 = data[i][j+1][k+1]
        v111 = data[i+1][j+1][k+1]

        x, y, z = dx, dy, dz
        c0 = v000 * (1-x) + v100 * x
        c1 = v010 * (1-x) + v110 * x
        c2 = v001 * (1-x) + v101 * x
        c3 = v011 * (1-x) + v111 * x
        d0 = c0 * (1-y) + c1 * y
        d1 = c2 * (1-y) + c3 * y
        return d0 * (1-z) + d1 * z
```

## Operating characteristics
*   **Time Complexity:** The sampling time per step is dominated by the I/O latency of refreshing $S$ blocks and the synchronization overhead [S1]. Training time is significantly faster than virtual memory approaches; for example, training the Instability dataset took 83.2 seconds, the DNS dataset took 5940 seconds, and the PigHeart dataset took 84.0 seconds [S1]. Training the same model for 10k steps took 12.7 hours with virtual memory, while the out-of-core method completed in approximately 54.5 minutes, yielding a speedup of roughly 14× [S1].
*   **Memory Complexity:** Requires $R \times \text{Block Size}$ of RAM. With $R=65536$ and 64KB blocks, this requires approximately 4GB of RAM [S1].
*   **Performance:** Performance is bounded by disk I/O latency and bandwidth [S1]. Using an NVMe SSD is critical for performance [S1].
*   **Strengths:** Avoids page faults associated with random access via virtual memory [S1]; allows training on datasets larger than RAM [S1]; enables interactive visualization when integrated with online training loops [S1].
*   **Limitations:** The synchronization step reduces effective I/O bandwidth compared to a fully asynchronous implementation; performance is sensitive to disk speed [S1].
*   **When to use:** When the volume dataset exceeds system memory and random access sampling is required for neural network training [S1].
*   **When not to use:** When sufficient RAM is available to hold the entire dataset, or when the storage device has poor random read performance [S1].

## Background
The method was introduced in the context of interactive volume visualization using multi-resolution hash encoding and neural representations [S1]. It addresses the bottleneck of CPU-based sampling and the inefficiency of virtual memory mapping for random access patterns in large-scale volume data [S1]. The approach was evaluated on datasets such as Instability, PigHeart, and DNS, demonstrating significant training speedups over previous out-of-core techniques [S1].

## Sources
[S1] Interactive Volume Visualization via Multi-Resolution Hash Encoding ..., https://arxiv.org/abs/2207.11620, fetched 2026-10-26
