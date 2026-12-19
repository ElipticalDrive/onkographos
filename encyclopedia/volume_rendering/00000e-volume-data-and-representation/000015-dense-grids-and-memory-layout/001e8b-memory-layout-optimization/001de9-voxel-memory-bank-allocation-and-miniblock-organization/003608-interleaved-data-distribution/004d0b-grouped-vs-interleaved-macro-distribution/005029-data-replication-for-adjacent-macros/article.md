# Data Replication for Adjacent Macros

Also called: Boundary Voxel Replication, Ghost Zone Replication in Distributed Macros

## Overview
Data Replication for Adjacent Macros is a distributed memory optimization strategy that eliminates inter-node communication during the raycasting phase by replicating boundary voxels from neighboring nodes into local memory [S1, unofficial]. It solves the problem of accessing neighboring samples required for local resampling without incurring frequent fetches at data boundaries [S1, unofficial]. It is chosen when the rendering algorithm requires spatial derivatives or multi-voxel sampling that extends beyond the local node's data partition [G]. Unlike non-adjacent macro distributions, which require replication for every individual macro and incur much higher costs, this method leverages the spatial locality of adjacent macro groups to minimize overhead [S1, unofficial].

## How it works
**Inputs:**
- $V$: Total number of samples in the volume dataset [S1, unofficial].
- $N$: Number of processing nodes [S1, unofficial].
- Assumption: Macros at each node form a cubic sub-volume [S1, unofficial].

**Outputs:**
- Local voxel storage at each node, containing unique data and replicated boundary data [S1, unofficial].

**Data Structures:**
- Each node stores a local dataset of size $D_{node}$ voxels [S1, unofficial].
- The storage consists of unique voxels assigned to the node and replicated boundary voxels from adjacent neighbors [S1, unofficial].

**Numbered Steps:**
1. **Partitioning**: Divide the total volume $V$ into $N$ equal parts. Each node is assigned $V/N$ unique samples [S1, unofficial].
2. **Geometry Calculation**: Determine the linear dimension of the unique data cube at each node: $L = (V/N)^{1/3}$. Each face of the local data cube contains $L^2 = (V/N)^{2/3}$ samples [S1, unofficial].
3. **Replication Strategy**: To ensure that any arbitrary point in the global volume can be resampled locally (requiring access to the 8 nearest neighbors), each node replicates the boundary voxels of its neighbors. Specifically, for a 3D cubic partition, each node replicates 3 faces of neighbor voxels, 3 edges of neighbor voxels, and 1 corner of neighbor voxels [S1, unofficial].
4. **Storage Calculation**: The total number of voxels stored at each node, $D_{node}$, is calculated using the formula:
   $$ D_{node} = \frac{V}{N} + 3\left(\frac{V}{N}\right)^{2/3} + 3\left(\frac{V}{N}\right)^{1/3} + 1 $$
   This accounts for the unique voxels ($V/N$), the replicated faces ($3(V/N)^{2/3}$), the replicated edges ($3(V/N)^{1/3}$), and the replicated corner ($1$) [S1, unofficial].
5. **Boundary Exception**: At the three outer faces of the entire global dataset, no replication is needed because there are no external neighbors [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def calculate_replication_overhead(V, N):
    """
    Calculate the memory layout for Data Replication for Adjacent Macros.
    
    Args:
        V (int): Total number of samples in the volume.
        N (int): Number of processing nodes.
        
    Returns:
        dict: Statistics about unique and replicated voxels per node.
    """
    unique_voxels = V / N
    linear_dim = unique_voxels ** (1/3)
    
    replicated_faces = 3 * (linear_dim ** 2)
    replicated_edges = 3 * linear_dim
    replicated_corner = 1
    
    total_voxels_per_node = unique_voxels + replicated_faces + replicated_edges + replicated_corner
    replication_percentage = (replicated_faces + replicated_edges + replicated_corner) / total_voxels_per_node * 100
    
    return {
        "unique_voxels": unique_voxels,
        "replicated_voxels": replicated_faces + replicated_edges + replicated_corner,
        "total_voxels": total_voxels_per_node,
        "replication_pct": replication_percentage
    }
```

**Parameters and Typical Values:**
- The method assumes a cubic distribution of macros per node [S1, unofficial].
- Typical dataset sizes analyzed in sources: $128^3$ voxels [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Precision**: The formula assumes $V/N$ is a perfect cube for exact geometric alignment; non-cubic partitions require approximation [G].
- **Non-Adjacent Distribution**: If macros are not adjacent (interleaved), this replication strategy fails to eliminate fetches efficiently, as replication must be done for each macro, resulting in much higher total cost [S1, unofficial].
- **Memory Efficiency**: Efficiency decreases as $N$ increases due to higher replication overhead [S1, unofficial].

## Subtopics

### [Ghost Data Exchange for Interpolation and Gradients](16589-ghost-data-exchange-for-interpolation-and-gradients.md)
Ghost Data Exchange maintains data consistency across node boundaries in distributed-memory volume rendering [G]. It solves the problem of accessing neighboring voxels required for local resampling (trilinear interpolation) and gradient estimation (central differences) without incurring frequent inter-node fetches during the raycasting phase. It is chosen when the rendering algorithm requires spatial derivatives or multi-voxel sampling that extends beyond the local node's data partition [G].

## Operating characteristics
**Time and Memory Complexity:**
- **Memory**: The memory usage per node is $O(V/N + (V/N)^{2/3})$. The replication overhead grows relative to the unique data as $N$ increases [S1, unofficial].
- **Time**: Eliminates inter-node communication during the raycasting phase for resampling operations, reducing latency to local memory access times [S1, unofficial].

**Measured Performance:**
For a $128^3$ dataset, the replication overhead varies significantly with the number of nodes [S1, unofficial]:

| Nodes ($N$) | Unique Voxels/Node | Replicated Voxels/Node | % Replication |
| :--- | :--- | :--- | :--- |
| 8 | 262,144 | 12,481 | 4.76% |
| 64 | 32,768 | 3,169 | 9.67% |
| 512 | 4,096 | 817 | 19.9% |
| 4,096 | 512 | 217 | 42.4% |
| 32,768 | 64 | 61 | 95.3% |

**Scaling:**
- The method scales well for small to moderate numbers of nodes where the replication overhead is low [S1, unofficial].
- It does not scale well for very large node counts, where memory usage is dominated by replicated data [S1, unofficial].

**Strengths and Limitations:**
- **Strengths**: Removes communication bottleneck for interpolation; simple implementation for adjacent distributions [S1, unofficial].
- **Limitations**: High memory overhead for large $N$; ineffective for non-adjacent (interleaved) macro distributions [S1, unofficial].

**When to Use:**
- Use when the macro distribution is spatially adjacent and the number of nodes is small enough that replication overhead is acceptable [S1, unofficial].
- Use when the rendering algorithm requires frequent access to neighboring voxels (e.g., trilinear interpolation, gradient calculation) [G].

**When Not to Use:**
- Do not use for non-adjacent (interleaved) macro distributions, as the cost is much higher [S1, unofficial].
- Do not use when the number of nodes is very large relative to the dataset size, leading to prohibitive memory overhead [S1, unofficial].

## Background
This method originates from early work on volume rendering on multicomputers, specifically addressing the redistribution problem at node data boundaries [S1, unofficial]. It was developed to optimize the "Shade -> Resample -> Composite -> Redistribute" pipeline by avoiding fetches at data boundaries through replication [S1, unofficial]. The approach is discussed in the context of algorithms for volume rendering on multicomputers, referencing earlier work by Levoy [S1, unofficial].

## Sources
[S1] DTIC ADA236632: Taxonomy and Algorithms for Volume Rendering on Multicomputers, https://archive.org/details/DTIC_ADA236632, fetched 2026-10-26 (unofficial)
