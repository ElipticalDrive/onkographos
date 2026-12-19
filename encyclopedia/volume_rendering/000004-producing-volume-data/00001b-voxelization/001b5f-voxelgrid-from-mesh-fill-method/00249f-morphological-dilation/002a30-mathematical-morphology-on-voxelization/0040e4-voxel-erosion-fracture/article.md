# Voxel Erosion / Fracture

Also called: GPU-accelerated Voxel Fracture, Iterative Voxel Erosion

## Overview
Voxel Erosion / Fracture is a GPU-accelerated iterative process that removes voxels from a voxelized model using configurable convolution masks, noise, and probability thresholds to simulate fracture or weathering [S1, unofficial]. It builds on [Mathematical Morphology on Voxelization](4702-mathematical-morphology-on-voxelization.md) by introducing stochasticity and boundary-aware removal, distinguishing it from deterministic morphological operations [S1, unofficial]. Unlike [Sparse Voxel Morphology (Dilate/Erode)](20127-sparse-voxel-morphology-dilate-erode.md), which typically operates on sparse data structures, this method is designed for dense voxel grids processed via OpenGL compute shaders, specifically targeting the generation of fragmented datasets for training machine learning models [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** A solid voxel grid, a convolution kernel size, a kernel shape enum, an erosion probability threshold, an erosion threshold, and a number of iterations [S1, unofficial].
- **Output:** A modified voxel grid with removed voxels simulating fracture or weathering [S1, unofficial].

**Data Structures:**
1. **Voxel Grid:** A 3D array or flattened buffer representing the solid volume [S1, unofficial].
2. **Erosion Mask:** A 1D float array of size $maskSize = convolutionSize^3$ [S1, unofficial]. It is indexed linearly as $x \cdot convolutionSize^2 + y \cdot convolutionSize + z$ [S1, unofficial]. The values are either 1.0 (active) or 0.0 (inactive) based on the `fractureParams` shape [S1, unofficial].
3. **Noise Buffer:** A 1D buffer of $10^6$ uniform random floats in the range $[0.0, 1.0]$, generated on the CPU [S1, unofficial].
4. **SSBOs (Shader Storage Buffer Objects):** Used to bind the grid, mask, and noise data to the GPU compute shader [S1, unofficial].

**Parameters:**
- `convolutionSize`: Integer size of the 3D erosion kernel [S1, unofficial]. Must be odd; if even, it is auto-incremented to the next odd integer [S1, unofficial].
- `numIterations`: Number of sequential erosion passes [S1, unofficial].
- `erosionProbability`: Float threshold controlling the likelihood of voxel removal per iteration [S1, unofficial].
- `erosionThreshold`: Float threshold used in the compute shader to decide voxel removal [S1, unofficial].
- `fractureParams`: Enum specifying the kernel shape [S1, unofficial]:
  - `SQUARE`: Fills all voxels in the mask with 1.0 [S1, unofficial].
  - `CROSS`: Sets the central row, column, and depth axis to 1.0 [S1, unofficial].
  - `ELLIPSE`: Sets voxels within a distance $< convolutionCenter + \epsilon$ to 1.0 [S1, unofficial].

**Algorithm Steps:**
1. **Kernel Preparation:**
   - Ensure `convolutionSize` is odd: if `convolutionSize % 2 == 0`, increment by 1 [S1, unofficial].
   - Compute `maskSize = convolutionSize^3` [S1, unofficial].
   - Compute `convolutionCenter = floor(convolutionSize / 2.0)` [S1, unofficial].
   - Populate `erosionMask` based on `fractureParams` [S1, unofficial].
2. **Initialization:**
   - Generate a noise buffer of $10^6$ uniform random floats in $[0.0, 1.0]$ on the CPU [S1, unofficial].
   - Bind the voxel grid, `erosionMask`, and noise buffer to Shader Storage Buffer Objects (SSBOs) [S1, unofficial].
3. **Iterative Erosion Loop:**
   For each iteration from 1 to `numIterations`:
   a. **Boundary Detection:** Call `detectBoundaries(1)` to identify surface voxels [S1, unofficial]. This step counts the number of active boundary voxels [S1, unofficial].
   b. **Normalization:** Normalize the activation count: $activations = activations / maskSize$ [S1, unofficial].
   c. **Shader Execution:**
      - Bind the compute shader `_erodeShader` [S1, unofficial].
      - Bind SSBOs: `_ssbo` (grid), `gridSSBO` (marching cubes grid), `maskSSBO` (erosion mask), `noiseSSBO` (random noise) [S1, unofficial].
      - Set uniforms: `numActivationsFloat` (normalized activations), `gridDims`, `maskSize`, `maskSize2` ($maskSize^2$), `numCells`, `noiseBufferSize`, `erosionProbability`, `erosionThreshold` [S1, unofficial].
      - Execute the shader [S1, unofficial].
   d. **Grid Update:** Copy the modified grid back using `_copyGridShader` [S1, unofficial].
4. **Post-Processing:**
   - Remove isolated regions (disconnected components) from the grid [S1, unofficial].
   - Update the final grid state [S1, unofficial].
   - Delete the mask and noise SSBOs [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def voxel_erode_fracture(grid, convolution_size, num_iterations, erosion_probability, erosion_threshold, fracture_params):
    # 1. Kernel Preparation
    if convolution_size % 2 == 0:
        convolution_size += 1

    mask_size = convolution_size ** 3
    convolution_center = math.floor(convolution_size / 2.0)
    epsilon = 1e-6

    erosion_mask = [0.0] * mask_size

    if fracture_params == "SQUARE":
        erosion_mask = [1.0] * mask_size
    elif fracture_params == "CROSS":
        for x in range(convolution_size):
            for y in range(convolution_size):
                for z in range(convolution_size):
                    if x == convolution_center or y == convolution_center or z == convolution_center:
                        erosion_mask[x * convolution_size**2 + y * convolution_size + z] = 1.0
    elif fracture_params == "ELLIPSE":
        for x in range(convolution_size):
            for y in range(convolution_size):
                for z in range(convolution_size):
                    dx = x - convolution_center
                    dy = y - convolution_center
                    dz = z - convolution_center
                    dist = math.sqrt(dx**2 + dy**2 + dz**2)
                    if dist < convolution_center + epsilon:
                        erosion_mask[x * convolution_size**2 + y * convolution_size + z] = 1.0

    # 2. Initialization
    noise_buffer = [random.uniform(0.0, 1.0) for _ in range(1000000)]

    # 3. Iterative Loop
    for _ in range(num_iterations):
        # a. Boundary Detection
        activations = detect_boundaries(grid, convolution_size)

        # b. Normalization
        num_activations_float = activations / mask_size

        # c. Shader Execution
        grid = apply_erode_shader(grid, erosion_mask, noise_buffer, num_activations_float, erosion_probability, erosion_threshold)

        # d. Grid Update
        grid = copy_grid(grid)

    # 4. Post-Processing
    grid = remove_isolated_regions(grid)
    return grid

def detect_boundaries(grid, convolution_size):
    count = 0
    dims = grid.dimensions
    for x in range(dims[0]):
        for y in range(dims[1]):
            for z in range(dims[2]):
                if not grid.is_active(x, y, z):
                    continue
                for dx in range(-1, 2):
                    for dy in range(-1, 2):
                        for dz in range(-1, 2):
                            if dx == 0 and dy == 0 and dz == 0:
                                continue
                            nx, ny, nz = x + dx, y + dy, z + dz
                            if 0 <= nx < dims[0] and 0 <= ny < dims[1] and 0 <= nz < dims[2]:
                                if not grid.is_active(nx, ny, nz):
                                    count += 1
                                    break
                            else:
                                count += 1
                                break
                        else:
                            continue
                        break
    return count

def apply_erode_shader(grid, erosion_mask, noise_buffer, num_activations_float, erosion_probability, erosion_threshold):
    new_grid = grid.copy()
    for x in range(grid.dimensions[0]):
        for y in range(grid.dimensions[1]):
            for z in range(grid.dimensions[2]):
                if not grid.is_active(x, y, z):
                    continue
                if not is_boundary(grid, x, y, z):
                    continue
                noise_val = noise_buffer[random.randint(0, len(noise_buffer) - 1)]
                if noise_val < erosion_threshold * (1.0 - erosion_probability) * num_activations_float:
                    new_grid.set_active(x, y, z, False)
    return new_grid

def is_boundary(grid, x, y, z):
    dims = grid.dimensions
    for dx in range(-1, 2):
        for dy in range(-1, 2):
            for dz in range(-1, 2):
                if dx == 0 and dy == 0 and dz == 0:
                    continue
                nx, ny, nz = x + dx, y + dy, z + dz
                if 0 <= nx < dims[0] and 0 <= ny < dims[1] and 0 <= nz < dims[2]:
                    if not grid.is_active(nx, ny, nz):
                        return True
                else:
                    return True
    return False

def copy_grid(grid):
    return grid.copy()

def remove_isolated_regions(grid):
    active_voxels = grid.get_active_voxels()
    if not active_voxels:
        return grid
    visited = set()
    largest_component = []
    for start in active_voxels:
        if start in visited:
            continue
        component = []
        queue = [start]
        visited.add(start)
        while queue:
            curr = queue.pop(0)
            component.append(curr)
            for neighbor in grid.get_neighbors(curr):
                if neighbor not in visited and grid.is_active(*neighbor):
                    visited.add(neighbor)
                    queue.append(neighbor)
        if len(component) > len(largest_component):
            largest_component = component
    grid.clear()
    for v in largest_component:
        grid.set_active(*v, True)
    return grid
```

**Edge Cases and Pitfalls:**
- **Even Kernel Size:** `convolutionSize` must be odd for symmetric kernel centering; even values are auto-incremented to odd [S1, unofficial].
- **Precision:** Floating-point comparisons in the shader for `erosionThreshold` and `erosionProbability` may be sensitive to precision issues [S1, unofficial].
- **Boundary Conditions:** The `detectBoundaries` function must correctly handle grid boundaries to avoid false positives or negatives in surface detection [S1, unofficial].

## Subtopics

### Weathering Simulation
Simulates the stochastic nature of real weathering phenomena by applying a spatially variant structuring element for mathematical morphology [S2, book]. Dorsey et al. model weathering of stone by simulating the flow of moisture through the surface into the stone, governing erosion from the surface and confining weathering to a thick crust [S2, book]. Ozawa and Fujishiro use mathematical morphology with a spatially variant structuring element to simulate the stochastic nature of real weathering phenomena [S2, book]. Choose this when simulating natural, non-uniform surface degradation [S2, book].

### Mathematical Morphology for Thawing
A phenomenological modelling operator used by Fuijishiro and Aoki to simulate the effects of thawing, where the volume model is thought of being made of ice and left in open air [S2, book]. It simulates the relegation of water on the base of volumetric ice statues using a cellular automata mechanism [S2, book]. Choose this when simulating phase-change erosion like melting ice [S2, book].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Measured Performance:** Specific performance metrics are not provided in the sources [S1, unofficial].
- **Strengths:** GPU-accelerated, allows for configurable fracture patterns via kernel shapes and probability thresholds, suitable for generating large datasets for ML training [S1, unofficial].
- **Limitations:** Requires dense voxel grid representation, stochastic nature may lead to inconsistent results across runs, post-processing step to remove isolated regions adds overhead [S1, unofficial].
- **When to Use:** When generating fragmented voxel data for machine learning training, or when simulating stochastic fracture/weathering effects on dense voxel volumes [S1, unofficial].
- **When Not to Use:** When deterministic erosion is required, or when working with sparse voxel structures where [Sparse Voxel Morphology (Dilate/Erode)](20127-sparse-voxel-morphology-dilate-erode.md) would be more efficient [S1, unofficial].

## Background
The method originates from work on GPU-based fragmentation of voxelizations using OpenGL compute shaders, aimed at generating datasets for training fragment assembly models, specifically for archaeological artefacts [S1, unofficial]. The underlying principles of using mathematical morphology for natural phenomena like weathering and thawing were explored by Dorsey et al. [60], Ozawa and Fujishiro [249], and Fuijishiro and Aoki [85] [S2, book].

## Sources
[S1] AlfonsoLRz/VoxelFragmentML, https://github.com/AlfonsoLRz/VoxelFragmentML, fetched 2026-10-26 (unofficial)
[S2] Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
