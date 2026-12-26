# Sharded Gradient Computation
## Overview
Sharded Gradient Computation computes the spatial gradients ($g_x, g_y, g_z$) of a scalar volume partitioned into shards across multiple devices (GPUs or CPUs) [S1, unofficial]. It addresses the problem of computing finite difference gradients on distributed memory systems where a single shard does not contain the full volume, requiring explicit handling of boundary conditions between adjacent shards in the z-dimension [S1, unofficial]. It is distinguished from local gradient methods by its explicit inter-shard communication and device context switching for boundary voxels [S1, unofficial].

## How it works
**Inputs and Outputs**
- Input: A volume partitioned into $N$ shards along the first dimension (z-axis) [S1, unofficial]. Each shard is a 3D array stored on a specific device [G]. The shards are contiguous in the z-dimension [S1, unofficial].
- Output: Three gradient shards $G_x, G_y, G_z$, each matching the shape of the corresponding input shard [S1, unofficial].

**Data Structures**
- The volume is represented as a sequence of arrays indexed by shard number [G].
- Each array is stored on a specific device (GPU/CPU) [G].
- The output gradient arrays are initialized to zeros with the same shape as the input shards [S1, unofficial].

**Parameters**
- Voxel spacing $h$: Not explicitly defined in the source steps; the implementation uses simple forward differences without division by $h$, effectively assuming $h=1$ or returning unnormalized differences [S1, unofficial].
- Shard count $N$: Determined by the number of shards in the input sequence [G].

**Steps**
1. Initialize output gradient shards $G_x, G_y, G_z$ with zeros matching the shape of each input shard [S1, unofficial].
2. Iterate over each shard index $i$ from $0$ to $N-1$:
   a. Let $A$ be the array for shard $i$.
   b. Compute $G_x$ for shard $i$ using forward differences along the last dimension (x-axis): $G_{x,i}[:, :, :-1] = A[:, :, 1:] - A[:, :, :-1]$ [S1, unofficial].
   c. Compute $G_y$ for shard $i$ using forward differences along the middle dimension (y-axis): $G_{y,i}[:, :-1, :] = A[:, 1:, :] - A[:, :-1, :]$ [S1, unofficial].
   d. Compute $G_z$ for internal rows of shard $i$ using forward differences along the first dimension (z-axis): If $A.shape[0] > 1$, $G_{z,i}[:-1, :, :] = A[1:, :, :] - A[:-1, :, :]$ [S1, unofficial].
   e. Handle the boundary between shard $i$ and shard $i+1$ for $G_z$: If $i + 1 < N$, switch device context to the device holding shard $i+1$, extract the first row of shard $i+1$ ($A_{next\_first} = \text{shards}[i+1][0, :, :]$), switch device context back to the device holding shard $i$, and compute the last row of $G_{z,i}$ as $G_{z,i}[-1, :, :] = A_{next\_first} - A[-1, :, :]$ [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_sharded_gradients(shards: list) -> tuple:
    """
    Computes gradients for a volume sharded across multiple devices.
    Uses forward differences. Assumes contiguous shards in the first dimension.
    """
    def zeros_3d(shape):
        """Returns a 3D array of zeros with the given shape."""
        return [[[0.0 for _ in range(shape[2])] for _ in range(shape[1])] for _ in range(shape[0])]

    n_shards = len(shards)
    gx_shards = []
    gy_shards = []
    gz_shards = []

    for i in range(n_shards):
        A = shards[i]
        gx = zeros_3d(A.shape)
        gy = zeros_3d(A.shape)
        gz = zeros_3d(A.shape)

        # Compute gx: forward difference along last dimension (x)
        gx[..., :-1] = A[..., 1:] - A[..., :-1]

        # Compute gy: forward difference along middle dimension (y)
        gy[:, :-1, :] = A[:, 1:, :] - A[:, :-1, :]

        # Compute gz: forward difference along first dimension (z)
        if A.shape[0] > 1:
            gz[:-1, :, :] = A[1:, :, :] - A[:-1, :, :]

        # Handle boundary with next shard for gz
        if i + 1 < n_shards:
            # Switch device context to next shard's device to access its data [G]
            next_shard = shards[i + 1]
            next_first_row = next_shard[0, :, :]
            # Switch device context back to current shard's device [G]
            gz[-1, :, :] = next_first_row - A[-1, :, :]

        gx_shards.append(gx)
        gy_shards.append(gy)
        gz_shards.append(gz)

    return (gx_shards, gy_shards, gz_shards)
```

**Edge Cases and Pitfalls**
- **Single-row shards**: If a shard has only one row in the z-dimension ($A.shape[0] == 1$), the internal $G_z$ computation is skipped, but the boundary computation with the next shard still occurs [S1, unofficial].
- **Device Context Switching**: The method requires explicit device context switching to access data from adjacent shards, which is a runtime requirement for distributed memory systems [S1, unofficial].
- **Boundary Conditions**: The method uses forward differences, meaning the gradient at the last voxel of a shard depends on the first voxel of the next shard, requiring careful synchronization if shards are processed in parallel [S1, unofficial].

## Operating characteristics
**Time and Memory Complexity**
- Time: Not given in the sources.
- Memory: Not given in the sources.

**Measured Performance**
- Not given in the sources.

**Scaling**
- Scaling: Not given in the sources.

**Strengths and Limitations**
- Strengths: Enables gradient computation on volumes partitioned across multiple devices [S1, unofficial].
- Limitations: Requires explicit handling of inter-shard boundaries and device context switching [S1, unofficial].

**When to Use**
- When to Use: Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] alidarbandi/TomoAnchor-V3, https://github.com/alidarbandi/TomoAnchor-V3, fetched 2026-10-27 (unofficial)
