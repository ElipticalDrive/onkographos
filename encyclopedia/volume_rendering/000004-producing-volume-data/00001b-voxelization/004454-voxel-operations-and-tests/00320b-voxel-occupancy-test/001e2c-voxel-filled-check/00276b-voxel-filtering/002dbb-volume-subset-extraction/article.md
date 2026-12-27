# Volume Subset Extraction
## Overview
Volume Subset Extraction reduces a dense 3D voxel volume to a sparse set of voxels that satisfy a user-defined transfer function threshold [S1, unofficial]. It solves the problem of rendering or processing large volumes by discarding voxels that do not exceed the threshold, storing the result as a 2D array of splat rows to enable efficient front-to-back or back-to-front traversal [S1, unofficial]. It differs from [Voxel Filtering](4035-voxel-filtering.md) by structuring the output for splat-based rendering pipelines rather than returning a flat list of linear indices, and from [Sample Uniform and Occupied Cells](4651-sample-uniform-and-occupied-cells.md) by using a continuous transfer function threshold rather than simple occupancy checks [S1, unofficial].
## How it works
**Inputs:**
* A 3D volume dataset [S1, unofficial].
* A transfer function $t = F(V, p)$, where $V$ is the gradient vector and $p$ is the scalar density of a voxel [S1, unofficial].
* A user-defined threshold $\tau$ [S1, unofficial].

**Outputs:**
* A 2D array of splat rows [S1, unofficial].
* Each row contains extracted voxels [S1, unofficial].
* Each voxel stores its 3D location and normal vector [S1, unofficial].
* Rows may contain different numbers of voxels; voxels within a row are not necessarily contiguous [S1, unofficial].

**Data Structure Layout:**
The subset is stored as a list of rows. Each row is a list of voxel records.
* `Row`: List of `Voxel` objects.
* `Voxel`: Struct containing:
    * `location`: 3D coordinates $(x, y, z)$ [S1, unofficial].
    * `normal`: 3D normal vector $(n_x, n_y, n_z)$ [S1, unofficial].

**Algorithm Steps:**
1. Initialize an empty list of rows `Rows` [S1, unofficial].
2. Iterate through the voxels in the volume dataset [S1, unofficial].
3. For each voxel, evaluate the transfer function $t = F(V, p)$ using its gradient $V$ and density $p$ [S1, unofficial].
4. If $t > \tau$, create a `Voxel` record with `location` and `normal`, and append it to the appropriate splat row in `Rows` [S1, unofficial].
5. Return `Rows` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def extract_volume_subset(volume, transfer_function, threshold):
    """
    Extracts a subset of voxels from a 3D volume based on a transfer function threshold.
    
    Args:
        volume: 3D array of density values.
        transfer_function: Function F(V, p) returning a scalar t.
        threshold: Scalar threshold tau.
        
    Returns:
        rows: List of lists of Voxel dicts.
    """
    nx, ny, nz = volume.shape
    rows = [[] for _ in range(nz)]  # One row per z-slice for splatting [G]
    
    # Gradient computation method not specified in sources [G]
    def compute_gradient(vol, x, y, z):
        gx = (vol[min(x+1, nx-1), y, z] - vol[max(x-1, 0), y, z]) / 2.0
        gy = (vol[x, min(y+1, ny-1), z] - vol[x, max(y-1, 0), z]) / 2.0
        gz = (vol[x, y, min(z+1, nz-1)] - vol[x, y, max(z-1, 0)]) / 2.0
        return (gx, gy, gz)
        
    def normalize(v):
        mag = (v[0]**2 + v[1]**2 + v[2]**2)**0.5
        return (v[0]/mag, v[1]/mag, v[2]/mag) if mag > 0 else (0.0, 0.0, 0.0)

    for z in range(nz):
        for y in range(ny):
            for x in range(nx):
                p = volume[x, y, z]
                V = compute_gradient(volume, x, y, z)
                t = transfer_function(V, p)
                if t > threshold:
                    normal = normalize(V)
                    voxel = {
                        'location': (x, y, z),
                        'normal': normal
                    }
                    rows[z].append(voxel)
                    
    return rows
```

**Parameters:**
* Threshold $\tau$: User-defined value [S1, unofficial].
* Transfer Function $F$: User-defined [S1, unofficial].

**Edge Cases and Pitfalls:**
* **Precision:** Not given in the sources.
* **Boundaries:** Not given in the sources.
* **Degenerate Input:** If no voxels exceed the threshold, the result is an empty set of rows [S1, unofficial].
## Subtopics

### [Volume of Interest (VOI) Extraction with Sampling](12689-volume-of-interest-voi-extraction-with-sampling.md)
Builds on [Volume Subset Extraction](5602-volume-subset-extraction.md), this technique extracts a rectangular sub-region from a 3D volume dataset and optionally downsamples it using integer sampling rates. Unlike continuous interpolation-based cropping, it uses integer strides for sampling, which is computationally simpler but limits resolution adjustments to integer factors.

### Data Subsetting for Plotting
A Python script that reduces large HPC simulation NetCDF files to laptop-sized subsets for plotting, cropping the z-dimension, selecting fields/records, and converting to float32 with zlib compression [S2, unofficial]. The script selects only requested fields and time records from the input file [S2, unofficial]. It crops the z-dimension to the active layer using a default `--zlim 5` parameter [S2, unofficial]. It converts data to float32 and applies zlib compression [S2, unofficial]. It copies NetCDF groups (specifically `underlying_grid_reconstruction_kwargs`) with z and size rewritten to cropped values to preserve grid reconstruction [S2, unofficial]. It includes time-independent grid spacing variables (e.g., `Delta_x_caa`) required by `load_dataset_and_grid` [S2, unofficial]. It drops `virtual_rank_files` metadata to avoid `check_rank_files` refusal when rank files are absent [S2, unofficial]. Cropping z to exactly the plotted range (4) causes centred differences to become one-sided on boundaries, shifting Q values from $\pm 0.0726$ to $\pm 0.0727$ [S2, unofficial]. Using `--zlim 5` preserves bit-identical results [S2, unofficial]. The compression ratio reaches 2.15 GiB to 0.006 GiB (336x) on an $N_z=128$ test run with three records of nine fields [S2, unofficial]. The subset reconstructs $L_z = 7.81, z = \pm 3.91$ against the full file's $L_z = 25.0, z = \pm 12.5$, with $L_x/L_y$ unchanged [S2, unofficial]. It is used to prepare data for X12 and X13 plotting scripts on laptop or CPU-only clusters [S2, unofficial].

## Operating characteristics
* **Time Complexity:** Not given in the sources.
* **Memory Complexity:** Proportional to the number of voxels exceeding the threshold [S1, unofficial].
* **Measured Performance:** Not given for the general method [S1, unofficial]. For the Data Subsetting variant, a 336x compression ratio was achieved on a specific HPC NetCDF file [S2, unofficial].
* **Strengths:** Reduces data size for rendering or processing; supports efficient traversal orders; flexible transfer function [S1, unofficial].
* **Limitations:** Not given in the sources.
* **When to use:** Not given in the sources.
* **When not to use:** Not given in the sources.
## Background
The method originates from work on splatting errors and antialiasing, specifically the "Splat Tenderer" approach [S1, unofficial]. It was used to render volumes such as a hollow tube checkerboard and terrain datasets, demonstrating antialiasing benefits through splatting [S1, unofficial]. The Data Subsetting variant was developed to reduce large HPC NetCDF files for plotting, and is used to prepare data for X12 and X13 plotting scripts on laptop or CPU-only clusters [S2, unofficial].
## Sources
[S1] DTIC ADA606764: Splatting Errors and Antialiasing, https://archive.org/details/DTIC_ADA606764, fetched 2026-10-26 (unofficial)
[S2] 3D isosurface figures: X13, a batch render job, and a subsetter, https://github.com/tomchor/CoarseGrainedKHAPE/pull/78, fetched 2026-10-28 (unofficial)
