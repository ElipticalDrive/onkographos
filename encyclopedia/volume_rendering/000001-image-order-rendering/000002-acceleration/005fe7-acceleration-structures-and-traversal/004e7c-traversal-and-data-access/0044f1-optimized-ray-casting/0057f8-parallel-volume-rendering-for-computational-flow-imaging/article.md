# Parallel Volume Rendering for Computational Flow Imaging

Also called: CFI Parallel Volume Rendering, Preprocessed Raytracing for CFI

## Overview
Parallel Volume Rendering for Computational Flow Imaging (CFI) is a method for visualizing refractive index or density fields from Computational Fluid Dynamics (CFD) simulations on distributed-memory supercomputers [S1, unofficial]. It solves the problem of integral errors caused by intersecting or overlapping curvilinear CFD grids by converting them into rectilinear multi-block voxel fields [S1, unofficial]. Unlike cell projection, which double-counts overlapping segments, or simple resampling, which creates unmanageably large regular grids, this method uses preprocessing to distribute voxels into balanced, regular regions for efficient parallel ray-casting [S1, unofficial].

## How it works
**Inputs:** Curvilinear, multi-zone, overlapping CFD grid data (e.g., hexahedral cells) representing flow fields (density, refractive index) [S1, unofficial].
**Outputs:** Rendered images (shadowgraph, schlieren, or interferometric) or field data [S1, unofficial].

**Data Structures:**
1. **Voxel Grid:** A set of voxels derived from the continuous CFD geometry [S1, unofficial]. Each voxel stores the physical property value (e.g., density $\rho$) and its position [G].
2. **Region Block:** A regular sub-region of the flow field, defined by equal divisions along the $x$ and $y$ coordinates [S1, unofficial]. Each block is assigned to a specific processor in the distributed system [S1, unofficial].

**Parameters:**
* **Integration Rule:** Trapezoidal rule [S1, unofficial].
* **Communication:** MPI (Message Passing Interface) [S1, unofficial].
* **Hardware:** Distributed-memory architecture (e.g., Beowulf cluster with switch-based interconnect) [S1, unofficial].
* **Language:** C++ [S1, unofficial].

**Steps:**
1. **Voxelization:** Convert the continuous geometric representation of the curvilinear CFD grids into a discrete set of voxels [S1, unofficial]. This step maps the irregular grid cells to a voxel representation, avoiding the need for high-rate resampling to a single regular grid [S1, unofficial].
2. **Region Division:** Divide the entire flow field into regular regions by equally partitioning the domain along the $x$ and $y$ coordinates [S1, unofficial].
3. **Load Balancing:** Distribute the voxels into these regions such that each region contains approximately the same number of voxels [S1, unofficial]. This mitigates load imbalances caused by the varying sizes and shapes of the original CFD cells, which can differ by several orders of magnitude due to adaptive mesh refinement [S1, unofficial].
4. **Distribution:** Assign each region (block of voxels) to a different processor in the parallel distributed-memory system using MPI [S1, unofficial].
5. **Rendering (Ray-Casting):** For each pixel, cast a ray through the volume [G]. The ray traversal is performed locally on the processor holding the relevant blocks [S1, unofficial]. Each line integral process searches through all voxels in its assigned block [S1, unofficial].

**Formulas:**
The optical intensity $I$ is calculated via line-of-sight integration [S1, unofficial]. The algorithm calculates the appropriate integrand values at specific points along the ray, then applies the trapezoidal rule for integration over $n$ segments [S1, unofficial].

For **Shadowgraph** systems, which respond to the second derivative of flow density $\rho$, the intensity is proportional to:
$$ I \propto \int \left( \frac{\partial^2 \rho}{\partial x^2} + \frac{\partial^2 \rho}{\partial y^2} \right) dz $$

For **Schlieren** systems, which respond to the first derivative, the intensity depends on the orientation of the knife-edge or color filter:
* Vertical knife-edge:
$$ I \propto \int \frac{\partial \rho}{\partial x} dz $$
* Horizontal knife-edge:
$$ I \propto \int \frac{\partial \rho}{\partial y} dz $$

For **Interferometric** systems (e.g., Mach-Zehnder), the light intensity is proportional to the fringe shift, which relates to the line integral of the refractive index (or density) [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def parallel_cfi_rendering(cfd_grids, image_width, image_height, num_processors):
    # Step 1: Voxelization
    # Convert continuous curvilinear CFD grids into a set of voxels.
    # Not given in the sources.
    voxels = voxelize(cfd_grids)
    
    # Step 2 & 3: Region Division & Load Balancing
    # Divide the flow field into regular regions along x and y.
    # Distribute voxels to regions such that each region has ~equal voxel count.
    regions = create_balanced_regions(voxels, num_processors)
    
    # Step 4: Distribution
    # Assign regions to processors.
    rank = get_rank()
    my_voxels = regions[rank % len(regions)]
    
    # Step 5: Rendering
    # Initialize output image
    image = [[0.0] * image_width for _ in range(image_height)]
    
    for y in range(image_height):
        for x in range(image_width):
            # Cast ray for this pixel (assuming z-axis integration for simplicity)
            ray_dir = (0.0, 0.0, 1.0)
            
            # Perform line-of-sight integration
            # The ray searches through all voxels in the assigned blocks
            intensity = integrate_ray(ray_dir, my_voxels)
            
            image[y][x] = intensity
            
    return image

def voxelize(cfd_grids):
    # Not given in the sources.
    return []

def create_balanced_regions(voxels, num_processors):
    if not voxels:
        return []
    
    # Determine bounds of the flow field
    min_x = min(v[0] for v in voxels)
    max_x = max(v[0] for v in voxels)
    min_y = min(v[1] for v in voxels)
    max_y = max(v[1] for v in voxels)
    
    # Equally divide the field along x and y coordinates
    div_x = int(num_processors ** 0.5)
    div_y = div_x
    if div_x * div_y < num_processors:
        div_y += 1
        
    regions = []
    for i in range(div_x):
        for j in range(div_y):
            regions.append({
                'x_start': min_x + i * (max_x - min_x) / div_x,
                'x_end': min_x + (i + 1) * (max_x - min_x) / div_x,
                'y_start': min_y + j * (max_y - min_y) / div_y,
                'y_end': min_y + (j + 1) * (max_y - min_y) / div_y,
                'voxels': []
            })
            
    # Distribute voxels into regions
    for v in voxels:
        for r in regions:
            if r['x_start'] <= v[0] < r['x_end'] and r['y_start'] <= v[1] < r['y_end']:
                r['voxels'].append(v)
                break
                
    # Re-balance to ensure equal voxel counts per region [G]
    all_v = [v for r in regions for v in r['voxels']]
    all_v.sort(key=lambda v: v[0] + v[1])
    count_per = len(all_v) // len(regions)
    for i, r in enumerate(regions):
        start = i * count_per
        end = start + count_per if i < len(regions) - 1 else len(all_v)
        r['voxels'] = all_v[start:end]
        
    return regions

def get_rank():
    # Mock for MPI_COMM_WORLD.Get_rank()
    return 0

def integrate_ray(ray_dir, voxels):
    # Sort voxels along the ray direction (z-axis)
    sorted_v = sorted(voxels, key=lambda v: v[2])
    
    # Trapezoidal rule integration
    integral = 0.0
    for i in range(len(sorted_v) - 1):
        v1 = sorted_v[i]
        v2 = sorted_v[i+1]
        
        # Calculate integrand value (e.g., density derivative for schlieren)
        val1 = get_integrand(v1)
        val2 = get_integrand(v2)
        
        # Distance between voxels along the ray
        dz = abs(v2[2] - v1[2])
        
        # Trapezoidal rule: (val1 + val2) / 2 * dz
        integral += (val1 + val2) / 2.0 * dz
        
    return integral

def get_integrand(v):
    # Not given in the sources.
    return v[3]
```

## Operating characteristics
* **Time Complexity:** The preprocessing (voxelization and distribution) incurs a cost, but the rendering speed is improved by having fewer voxels to search in each block [S1, unofficial]. The total searching speed increases as more blocks with fewer voxels are created, despite the distribution cost [S1, unofficial].
* **Memory Complexity:** Memory usage is proportional to the number of voxels [S1, unofficial]. This method avoids the excessive memory requirements of resampling to a high-resolution regular grid [S1, unofficial].
* **Performance:** Tested on a Beowulf cluster (9 nodes, 800 MHz Pentium III, 100 Mb/s Ethernet) with datasets of ~0.5 million hexahedral cells [S1, unofficial]. The method showed significant performance improvement over cell projection and simple resampling [S1, unofficial].
* **Strengths:** Eliminates integral errors from overlapping grids; balances load across processors; efficient for large-scale distributed systems [S1, unofficial].
* **Limitations:** Requires preprocessing overhead; load imbalances are unavoidable but reduced; performance depends on the efficiency of the voxelization and distribution steps [S1, unofficial].

## Background
Computational Flow Imaging (CFI) is a technique for flow visualization that simulates optical wave interaction with flow fields to generate digital images (shadowgraph, schlieren, interferometric) [S1, unofficial]. Traditional methods like cell projection suffer from integral errors when dealing with intersecting or overlapping curvilinear CFD grids [S1, unofficial]. Simple resampling to a regular grid is inefficient due to high storage and rendering costs [S1, unofficial]. This parallel volume rendering method was developed to address these issues on distributed-memory supercomputers, specifically implemented in C++ using MPI [S1, unofficial].

## Sources
[S1] DTIC ADA409188: Parallel Volume Rendering Algorithms for Computational Flow Imaging, https://archive.org/details/DTIC_ADA409188, fetched 2026-10-26 (unofficial)
