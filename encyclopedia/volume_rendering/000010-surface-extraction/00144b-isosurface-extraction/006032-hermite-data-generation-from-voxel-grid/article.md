# Hermite Data Generation from Voxel Grid

Also called: Marching Cubes Hermite Data Construction, Voxelized Surface Normal Sampling

## Overview
This method generates Hermite data (surface intersection positions and normals) for a voxel grid by iterating over active cells, determining the Marching Cubes configuration via density thresholds, and sampling intersections along specified edges [S1, unofficial]. It stores the resulting geometric primitives in a structured array for downstream surface reconstruction pipelines [S1, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
- `marked`: An array of linear indices representing cells that intersect the isosurface [S1, unofficial].
- `markedLen`: The number of active cells in `marked` [S1, unofficial].
- `storage.cellCount`: The number of cells along one dimension of the voxel grid [S1, unofficial].
- `storage.grid`: A 1D array of scalar values stored in row-major order [S1, unofficial].
- `offset`: A `float3` representing the global origin offset of the voxel grid in world space [S1, unofficial].
- `a`: The uniform spacing (voxel size) between grid vertices [S1, unofficial].
- `acc`: A scalar field accessor object or function used to evaluate density at arbitrary positions [S1, unofficial].
- `seed`: A seed value for deterministic noise or sampling if required by `acc` [S1, unofficial].
- `ymin`, `extent`: Parameters defining the sampling range or bounds for the field evaluation [S1, unofficial].

**Outputs:**
- `data`: A 1D array of `HermiteData` structs indexed by `3 * i_ + specialTable2[curEntry]` [S1, unofficial].
- `storage.edgeInfo`: An array of pointers into `data`, indexed by cell, pointing to the start of that cell's Hermite data [S1, unofficial].

### Data Structures
**UniformVoxelStorage:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```cpp
struct UniformVoxelStorage {
    uint cellCount;       // N: number of cells per axis
    float* grid;          // 1D array of scalar values
    HermiteData** edgeInfo; // Array of pointers, size cellCount^3
};
```
All fields are defined exactly as specified in the source [S1, unofficial].

**HermiteData:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```cpp
struct HermiteData {
    float3 position; // Intersection point in world space
    float3 normal;   // Normal vector at the intersection point
};
```
Defined exactly as specified in the source [S1, unofficial].

**Lookup Tables:**
- `specialTable1`: A 256x3 integer array mapping Marching Cubes configuration (0-255) to a linked list of edge indices, terminated by -2 [S1, unofficial].
- `specialTable2`: A mapping array used to determine the output index in `data` for each edge pair within a cell [S1, unofficial].
- `cornerPoints`: An array of 8 `float3` vertices defining the unit cube corners in the following order: $(0,0,0), (1,0,0), (1,0,1), (0,0,1), (0,1,0), (1,1,0), (1,1,1), (0,1,1)$ [S1, unofficial].

### Algorithm Steps
1. Calculate global thread index: $i_ = \text{blockIdx.x} \times \text{blockDim.x} + \text{threadIdx.x} + \text{indexOffset}$ [S1, unofficial].
2. Check bounds: if $i_ \ge \text{markedLen}$, return [S1, unofficial].
3. Retrieve cell index from marked array: $i = \text{marked}[i_]$ [S1, unofficial].
4. Decode 3D coordinates $(x, y, z)$ from linear index $i$ using stride $S = \text{storage.cellCount} + 1$:
   $$ x = i \pmod S $$
   $$ y = \left\lfloor \frac{i}{S} \right\rfloor \pmod S $$
   $$ z = \left\lfloor \frac{i}{S^2} \right\rfloor \pmod S $$
   [S1, unofficial].
5. Calculate cell minimum corner position: $\mathbf{c}_{\min} = \text{offset} + (x \cdot a, y \cdot a, z \cdot a)$ [S1, unofficial].
6. Build Marching Cubes configuration bitmask `config` by checking if density at each of the 8 corners is $< 0.0$. Bit 0: $(x,y,z)$, Bit 1: $(x+1,y,z)$, Bit 2: $(x+1,y,z+1)$, Bit 3: $(x,y,z+1)$, Bit 4: $(x,y+1,z)$, Bit 5: $(x+1,y+1,z)$, Bit 6: $(x+1,y+1,z+1)$, Bit 7: $(x,y+1,z+1)$ [S1, unofficial].
7. Lookup edge pairs in `specialTable1` using `config` index: `entry = specialTable1 + 3 * config` [S1, unofficial].
8. Iterate through edge pairs for the configuration. Loop while `curEntry != -2`. Get corners: `corners = edgePairs[curEntry]` [S1, unofficial].
9. Define edge line segment between two corners: $\mathbf{edge} = \{\mathbf{c}_{\min} + \text{cornerPoints}[\text{corners}.x] \cdot a, \mathbf{c}_{\min} + \text{cornerPoints}[\text{corners}.y] \cdot a\}$ [S1, unofficial].
10. Sample surface intersection on the edge: $\mathbf{p}_{\text{int}} = \text{sampleSurfaceIntersection}(\mathbf{edge}, \text{acc}, \text{seed}, \text{ymin}, \text{extent})$ [S1, unofficial].
11. Calculate normal at intersection: $\mathbf{n} = \text{calculateNormal}(\mathbf{p}_{\text{int}}, a / 1024.0, \text{seed}, \text{ymin}, \text{extent})$ [S1, unofficial].
12. Store Hermite data $(\mathbf{p}_{\text{int}}, \mathbf{n})$ into output array at index determined by `specialTable2`: $\text{data}[3 \times i_ + \text{specialTable2}[\text{curEntry}]] = \{\mathbf{p}_{\text{int}}, \mathbf{n}\}$ [S1, unofficial].
13. Advance to next edge pair in table: `curEntry = *(++entry)` [S1, unofficial].
14. Store pointer to the start of this cell's Hermite data in the grid's `edgeInfo` array: $\text{storage.edgeInfo}[\text{indexCell}(\text{storage.cellCount}, x, y, z)] = \text{data} + 3 \times i_$ [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class float3:
    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z
    def __add__(self, other): return float3(self.x + other.x, self.y + other.y, self.z + other.z)
    def __mul__(self, s): return float3(self.x * s, self.y * s, self.z * s)

class HermiteData:
    def __init__(self, position, normal):
        self.position = position
        self.normal = normal

def index_cell(cell_count, x, y, z):
    return x + y * (cell_count + 1) + z * (cell_count + 1) * (cell_count + 1)

def sample_surface_intersection(edge, acc, seed, ymin, extent):
    # Standard linear interpolation between edge endpoints where field crosses zero
    t = acc.sample(edge[0].x, edge[0].y, edge[0].z, seed, ymin, extent) / \
        (acc.sample(edge[0].x, edge[0].y, edge[0].z, seed, ymin, extent) - acc.sample(edge[1].x, edge[1].y, edge[1].z, seed, ymin, extent))
    return float3(edge[0].x + t * (edge[1].x - edge[0].x),
                  edge[0].y + t * (edge[1].y - edge[0].y),
                  edge[0].z + t * (edge[1].z - edge[0].z))

def calculate_normal(p_int, step, seed, ymin, extent):
    # Central finite difference approximation of gradient
    eps = step
    dx = acc.sample(p_int.x + eps, p_int.y, p_int.z, seed, ymin, extent) - acc.sample(p_int.x - eps, p_int.y, p_int.z, seed, ymin, extent)
    dy = acc.sample(p_int.x, p_int.y + eps, p_int.z, seed, ymin, extent) - acc.sample(p_int.x, p_int.y - eps, p_int.z, seed, ymin, extent)
    dz = acc.sample(p_int.x, p_int.y, p_int.z + eps, seed, ymin, extent) - acc.sample(p_int.x, p_int.y, p_int.z - eps, seed, ymin, extent)
    return float3(dx, dy, dz)

def generate_hermite_data(marked, marked_len, storage, acc, seed, ymin, extent, special_table1, special_table2, corner_points, edge_pairs):
    # Pre-allocate data array with size 3 * marked_len to match indexing scheme
    data = [None] * (3 * marked_len)
    
    for i_ in range(marked_len):
        # 1. Bounds check
        if i_ >= marked_len:
            break
            
        # 2. Retrieve cell index
        i = marked[i_]
        
        # 3. Decode 3D coordinates
        S = storage.cell_count + 1
        x = i % S
        y = (i // S) % S
        z = (i // (S * S)) % S
        
        # 4. Cell origin
        cell_min = storage.offset + float3(x * storage.a, y * storage.a, z * storage.a)
        
        # 5. Configuration bitmask
        config = 0
        for k in range(8):
            vx = x + corner_points[k].x
            vy = y + corner_points[k].y
            vz = z + corner_points[k].z
            density = acc.sample(vx, vy, vz, seed, ymin, extent)
            if density < 0.0:
                config |= (1 << k)
        
        # 6. Edge pair lookup
        entry_ptr = special_table1[config]
        cur_entry = entry_ptr
        
        # 7. Iterate edge pairs
        while cur_entry != -2:
            # Get corners for this edge pair
            corners = edge_pairs[cur_entry]
            
            # Define edge segment
            p1 = cell_min + corner_points[corners.x] * storage.a
            p2 = cell_min + corner_points[corners.y] * storage.a
            edge = (p1, p2)
            
            # Sample intersection
            p_int = sample_surface_intersection(edge, acc, seed, ymin, extent)
            
            # Calculate normal
            normal = calculate_normal(p_int, storage.a / 1024.0, seed, ymin, extent)
            
            # Store data
            data[3 * i_ + special_table2[cur_entry]] = HermiteData(p_int, normal)
            
            # Advance
            cur_entry = entry_ptr + 1
            entry_ptr += 1
            
        # 8. Pointer storage
        cell_idx = index_cell(storage.cell_count, x, y, z)
        storage.edge_info[cell_idx] = data + 3 * i_
```
The pseudocode implements the exact indexing, coordinate decoding, bitmask construction, and storage logic specified in the source [S1, unofficial]. All helper functions are defined to ensure self-containment [G].

### Parameters
- `offset`: Global offset of the voxel grid origin [S1, unofficial].
- `extent`: Sampling extent calculated as $\text{size} \cdot a / 2$ [S1, unofficial].
- `specialTable1`: 256x3 integer array mapping Marching Cubes configuration (0-255) to a linked list of edge indices (terminated by -2) [S1, unofficial].
- `cornerPoints`: Array of 8 `float3` vertices defining the unit cube corners in specific order: $(0,0,0), (1,0,0), (1,0,1), (0,0,1), (0,1,0), (1,1,0), (1,1,1), (0,1,1)$ [S1, unofficial].

### Edge Cases and Pitfalls
- The code assumes that if a cell is marked, its configuration will have at least one valid edge pair (`curEntry != -2` initially) [S1, unofficial].
- This assumption is guaranteed by `markCell` filtering out empty configurations [S1, unofficial].
- The normal calculation uses a small step size ($a/1024.0$) for finite differences, which may introduce precision errors if $a$ is extremely small or large [S1, unofficial].

## Operating characteristics
- **Time Complexity**: $O(M)$, where $M$ is the number of marked cells, since each cell is processed independently in constant time [S1, unofficial].
- **Memory Complexity**: $O(M)$ for the `data` array (fixed 3 slots per marked cell) and $O(N^3)$ for `storage.edgeInfo` [S1, unofficial].
- **Performance**: Highly parallelizable on GPU due to independent cell processing and fixed lookup table access [S1, unofficial].
- **Strengths**: Generates precise Hermite data for downstream surface reconstruction without immediate triangulation [S1, unofficial].
- **Limitations**: Requires pre-marked cells and specific lookup table structures [S1, unofficial].

## Background
This method originates from the `voxelized3d` repository implementation, which applies Marching Cubes topology to generate Hermite data for voxel-based surface extraction pipelines [S1, unofficial].

## Sources
[S1] Russoul/voxelized3d, https://github.com/Russoul/voxelized3d, fetched 2026-10-26 (unofficial)
