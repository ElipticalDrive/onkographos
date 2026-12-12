# Mesh Winding Number Voxelization
Also called: Hierarchical Mesh Winding Number Voxelization

## Overview
Mesh Winding Number Voxelization determines the interior of a triangular mesh by evaluating the Mesh Winding Number (MWN) at sample points within a voxel grid [S1, unofficial]. It solves the problem of robustly voxelizing meshes with holes, non-manifold geometry, or self-intersections, where traditional ray-casting or signed distance field methods fail by incorrectly classifying regions near open boundaries [S1, unofficial]. It differs from [Stochastic Ray-Casting Voxelization](1067-stochastic-ray-casting-voxelization.md) and [Ray-Cast Style Voxel Filling](1502-ray-cast-style-voxel-filling.md) by not relying on ray-mesh intersection counts, and from [Front/Back Face Flagging](1506-front-back-face-flagging.md) by providing a continuous scalar field that smoothly diffuses across mesh boundaries rather than producing sharp, potentially erroneous edges [S1, unofficial].

## How it works
**Inputs and Outputs**
- Input: A triangular mesh, a bounding box defining the voxelization volume, and grid resolution `numcells` [S1, unofficial].
- Output: A 3D boolean bitmap where `true` indicates the voxel center is inside the mesh [S1, unofficial].

**Data Structures**
- `Bitmap3`: A 3D array of bits. Internally, bits are packed into 32-bit integers, preventing atomic read-and-flip operations and requiring synchronization for parallel writes [S1, unofficial].
- `ShiftGridIndexer3`: Maps grid indices $(i, j, k)$ to world coordinates $(x, y, z)$ based on a minimum corner and cell size [S1, unofficial].
- `DMeshAABBTree3`: A bounding volume hierarchy used to accelerate the hierarchical evaluation of the winding number [S1, unofficial].

**Parameters**
- `numcells`: The resolution along one axis. The output bitmap dimensions are `numcells + 2` in each axis [S1, unofficial].
- `Threshold`: The scalar value used to classify a voxel as inside. Typical value: $0.5$. Values like $0.8$ may result in missing chunks for meshes with holes [S1, unofficial].
- `cellsize`: Derived from the bounding box maximum dimension divided by `numcells` [S1, unofficial].

**Algorithm Steps**
1. **Initialize Grid**: Create a `Bitmap3` with dimensions `(numcells+2, numcells+2, numcells+2)` [S1, unofficial].
2. **Setup Indexer**: Create a `ShiftGridIndexer3` using the mesh's bounding box minimum and the calculated `cellsize` [S1, unofficial].
3. **Seed Cache**: Call `WindingNumber` on a point known to be outside the mesh (e.g., the origin) to initialize the hierarchical cache [S1, unofficial].
4. **Parallel Evaluation**: Iterate over all grid indices in parallel [S1, unofficial]. For each index:
   a. Map the grid index to a 3D world coordinate using `indexer.FromGrid(idx)` [S1, unofficial].
   b. Compute the Mesh Winding Number at this coordinate using the hierarchical evaluator [S1, unofficial].
   c. If the result is greater than the threshold (e.g., $> 0.5$), set the voxel to `true` [S1, unofficial].
5. **Thread Safety**: Use `SafeSet` instead of `Set` when writing to the `Bitmap3` to prevent race conditions caused by non-atomic bit manipulation in the underlying `BitArray` [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class GridIndexer:
    def __init__(self, min_corner, cell_size):
        self.min_corner = min_corner
        self.cell_size = cell_size
    def from_grid(self, idx):
        return (
            self.min_corner[0] + idx[0] * self.cell_size,
            self.min_corner[1] + idx[1] * self.cell_size,
            self.min_corner[2] + idx[2] * self.cell_size
        )

class Bitmap:
    def __init__(self, dims):
        self.dims = dims
        self.data = [False] * (dims[0] * dims[1] * dims[2])
    def safe_set(self, idx, value):
        # Uses a spinlock internally to prevent race conditions on packed bits
        self.data[idx[0] * self.dims[1] * self.dims[2] + idx[1] * self.dims[2] + idx[2]] = value

def mesh_winding_number_voxelization(mesh, numcells):
    bounds_min = mesh.get_bounding_box_min()
    bounds_max_dim = mesh.get_bounding_box_max_dimension()
    cellsize = bounds_max_dim / numcells
    indexer = GridIndexer(bounds_min, cellsize)

    dims = (numcells + 2, numcells + 2, numcells + 2)
    bmp = Bitmap(dims)

    outside_point = (0.0, 0.0, 0.0)
    mesh.aabb_tree.compute_winding_number(outside_point)

    def process_voxel(idx):
        v = indexer.from_grid(idx)
        wn = mesh.aabb_tree.compute_winding_number(v)
        if wn > 0.5:
            bmp.safe_set(idx, True)

    # Parallelized in practice via gParallel.ForEach [S1, unofficial]
    for i in range(dims[0]):
        for j in range(dims[1]):
            for k in range(dims[2]):
                process_voxel((i, j, k))
    return bmp
```

**Edge Cases and Pitfalls**
- **Race Conditions**: Writing to `Bitmap3` from multiple threads without `SafeSet` causes data corruption because bits are packed into 32-bit integers, preventing atomic read-and-flip operations [S1, unofficial].
- **Threshold Selection**: Using a high threshold (e.g., $0.8$) for meshes with holes can lead to incomplete voxelization ("missing chunks") because the winding number diffuses smoothly near boundaries [S1, unofficial].
- **Outside Point Selection**: The seed point for the cache must be strictly outside the mesh to ensure correct hierarchical caching behavior [S1, unofficial].

## Subtopics

### [Generalized Winding Number Voxelization](7623-generalized-winding-number-voxelization.md)
Generalized Winding Number Voxelization constructs a binary volume from an oriented point cloud by evaluating a scalar implicit field derived from the discretized double layer potential. It defines an interior/exterior boundary for sparse or non-watertight point data where traditional mesh-based winding numbers fail. It differs from [Mesh Winding Number Voxelization](2328-mesh-winding-number-voxelization.md) by operating directly on point samples rather than triangular meshes, and from [Regularized Winding Number](23357-regularized-winding-number.md) by using the specific double-layer potential formulation without additional kernel regularization parameters.

### [Regularized Winding Number](23357-regularized-winding-number.md)
The Regularized Winding Number is a scalar field representation for oriented point clouds that replaces the singular Poisson kernel of the standard Winding Number with a Gaussian-regularized variant. It solves the problem of numerical instability and exact interpolation inherent in the unregularized method, making it robust for noisy point clouds (e.g., from structure-from-motion) and efficient for inverse rendering. Unlike Poisson Surface Reconstruction (PSR), which requires a global grid solve, the Regularized Winding Number is computed as a direct sum, offering equivalent regularity properties with significantly lower computational cost for rendering and differentiation.

## Operating characteristics
- **Time Complexity**: The hierarchical evaluation significantly reduces computation time compared to brute-force triangle iteration. On a 6-core/12-thread machine, a $64^3$ voxelization takes 1–2 seconds in Release build using the hierarchical version, whereas the non-hierarchical version takes well over a minute [S1, unofficial].
- **Memory Complexity**: Requires storage for the `Bitmap3` (1 bit per voxel) and the `DMeshAABBTree3` structure [S1, unofficial].
- **Strengths**: Robust to holes, non-manifold geometry, and self-intersections. Provides smooth transitions near boundaries [S1, unofficial].
- **Limitations**: Computationally more expensive than simple ray-casting for closed, manifold meshes. Requires a BVH structure for efficient hierarchical evaluation [S1, unofficial].
- **When to Use**: Ideal for voxelizing complex meshes with holes or non-watertight geometry where topological correctness is critical [S1, unofficial].

## Background
The Mesh Winding Number was introduced by Alec Jacobson, Ladislav Kavan, and Olga Sorkine-Hornung in a SIGGRAPH paper in 2013 [S1, unofficial]. It extends the concept of the 2D polygon winding number to 3D triangular meshes, providing a robust method for point-in-mesh testing that handles open boundaries gracefully [S1, unofficial]. The hierarchical evaluation technique, implemented in `DMeshAABBTree3`, was developed to make the computation feasible for large voxel grids [S1, unofficial].

## Sources
[S1] 3D Bitmaps, Minecraft Cubes, and Mesh Winding Numbers — gradientspace, https://www.gradientspace.com/tutorials/2017/12/14/3d-bitmaps-and-minecraft-meshes, fetched 2026-10-29 (unofficial)
