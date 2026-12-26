# Adaptive Stream Line Seeding

Also called: Adaptive Line Extension, Adaptive seeding of stream lines, Streamline Subdivision

## Overview
Adaptive Stream Line Seeding is a method for visualizing vector fields by dynamically increasing the density of streamlines in regions where the flow diverges, such as turbulent areas or vortices, while keeping the density low in laminar regions [S1, S2, unofficial]. It solves the problem of under-sampling complex flow structures by subdividing pairs of neighboring streamlines that exceed a specified distance threshold [S1, S2, unofficial]. Unlike static seeding strategies, this method recursively adds new seeds between diverging lines, and unlike single-seed integration methods, it explicitly manages the geometric relationship between existing lines to determine where new trajectories are needed [S1, S2, unofficial].

## How it works
The algorithm operates iteratively on the GPU using two alternating CUDA kernels: a control kernel for adaptivity (subdivision) and an evaluation kernel for integrating the streamlines [S1, unofficial]. The CPU orchestrates the alternation between these kernels [S1, unofficial]. The method uses atomic operations to manage a pre-allocated static array as a dynamic buffer for seeds and line pairs, allowing for variable output sizes without reallocation [S1, unofficial].

### Inputs and Outputs
**Inputs:**
*   `linePairs`: Array of `uint2` structures, where each element contains the indices of two neighboring streamlines to be tested for divergence [S1, S2, unofficial].
*   `lineVertices`: Array of `float3` structures containing the vertex positions of all streamlines. The layout is contiguous, with `verticesPerLine` floats per line [S2, unofficial].
*   `lineLengths`: Array of `uint` values, storing the number of vertices in each streamline [S2, unofficial].
*   `seeds`: Array of `float3` structures, storing the initial seed position for each streamline [S2, unofficial].
*   `maxAllowedLineDist`: Scalar `float`, the maximum distance between corresponding points of two lines before subdivision is triggered [S1, S2, unofficial].
*   `verticesPerSample`: `uint`, the stride (number of vertices) between sampled points along a line during the divergence test [S2, unofficial].

**Outputs:**
*   `outLinePairs`: Array of `uint2` structures, storing the updated list of neighboring line pairs for the next iteration [S2, unofficial].
*   `outPairsIndex`: Pointer to `uint`, an atomic counter tracking the number of pairs written to `outLinePairs` [S2, unofficial].
*   `outLinesIndex`: Pointer to `uint`, an atomic counter tracking the number of new seeds/lines written to the output buffers [S2, unofficial].
*   `linesMaxCount`: `uint`, the maximum capacity of the output line buffers [S2, unofficial].

### Data Structures
*   **Line Pair (`uint2`)**: A pair of indices `(x, y)` referencing two streamlines in the `lineVertices` and `seeds` arrays [S2, unofficial].
*   **Seed Buffer (`float3*`)**: A contiguous array of 3D vectors. New seeds are inserted at indices determined by `outLinesIndex` [S2, unofficial].
*   **Pair Buffer (`uint2*`)**: A contiguous array of line pair indices. New pairs are linked to form a chain representing the subdivision structure [S2, unofficial].

### Algorithm Steps
1.  **Initialization**: Start with an initial set of streamlines (e.g., two lines) and their corresponding seed positions [S1, unofficial]. Initialize `outLinesIndex` and `outPairsIndex` to 0 [S1, unofficial].
2.  **Divergence Test (Control Kernel)**:
    *   Each thread processes one pair from `linePairs` [S2, unofficial].
    *   Calculate the global thread ID `id`. If `id >= linePairsCount`, terminate [S2, unofficial].
    *   Retrieve the current pair indices: `currPair = linePairs[id]` [S2, unofficial].
    *   Determine the minimum length of the two lines: `count = min(lineLengths[currPair.x], lineLengths[currPair.y])` [S2, unofficial].
    *   If `count < 2`, terminate (lines are too short to sample) [S2, unofficial].
    *   Sample 32 points along the lines to find the maximum distance between corresponding points [S1, S2, unofficial]:
        *   Initialize `maxDist = 0`.
        *   Loop `i` from 0 to `count` with step `count / 32` [S1, S2, unofficial].
        *   Get vertices: `v1 = lineVertices[currPair.x * verticesPerLine + i * verticesPerSample]` and `v2 = lineVertices[currPair.y * verticesPerLine + i * verticesPerSample]` [S2, unofficial].
        *   Update `maxDist = max(maxDist, length(v1 - v2))` [S2, unofficial].
    *   If `maxDist < maxAllowedLineDist`, terminate (lines are sufficiently close) [S1, S2, unofficial].
    *   Calculate the number of new lines to insert: `newLines = floor(sqrt(maxDist / maxAllowedLineDist))` [S1, S2, unofficial].
    *   Atomically allocate space for new seeds: `outLineIndex = atomicAdd(outLinesIndex, newLines)` [S2, unofficial].
    *   If `outLineIndex + newLines >= linesMaxCount`, rollback the allocation (`atomicAdd(outLinesIndex, -newLines)`) and terminate (buffer full) [S1, S2, unofficial].
    *   Calculate the seed step vector: `seedStep = (seeds[currPair.y] - seeds[currPair.x]) / (newLines + 1)` [S1, S2, unofficial].
    *   Atomically allocate space for new pairs: `outPairIndex = atomicAdd(outPairsIndex, 1)` [S2, unofficial].
    *   Store the original pair in the output: `outLinePairs[outPairIndex].x = currPair.x`, `outLinePairs[outPairIndex].y = currPair.y` [S2, unofficial].
    *   Loop `i` from 0 to `newLines - 1`:
        *   Set new seed: `seeds[outLineIndex + i] = seeds[currPair.x] + (i + 1) * seedStep` [S1, S2, unofficial].
        *   Atomically allocate next pair index: `nextOutPairIndex = atomicAdd(outPairsIndex, 1)` [S2, unofficial].
        *   Link the previous pair's end to the new seed: `outLinePairs[lastOutPairIndex].y = outLineIndex + i` [S2, unofficial].
        *   Link the new seed to the current pair's end: `outLinePairs[nextOutPairIndex].x = outLineIndex + i`, `outLinePairs[nextOutPairIndex].y = currPair.y` [S2, unofficial].
        *   Update `lastOutPairIndex = nextOutPairIndex` [S2, unofficial].
3.  **Evaluation**: The CPU invokes the evaluation kernel to integrate the new streamlines from the newly seeded positions using the vector field data [S1, unofficial].
4.  **Iteration**: The output `outLinePairs` becomes the input `linePairs` for the next iteration [S1, unofficial]. The process repeats until no new lines are generated or a maximum iteration count is reached [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# CUDA-style pseudocode for the control kernel
# Assumes standard atomic operations and vector math are available.

def get_global_thread_id(block_idx, block_dim, thread_idx):
    return block_idx * block_dim + thread_idx

def compute_line_adaptive_extension_kernel(
    max_allowed_line_dist,
    line_pairs,
    line_pairs_count,
    line_vertices,
    vertices_per_line,
    vertices_per_sample,
    line_lengths,
    seeds,
    out_line_pairs,
    out_pairs_index,
    out_lines_index,
    lines_max_count,
    block_idx,
    block_dim,
    thread_idx
):
    thread_id = get_global_thread_id(block_idx, block_dim, thread_idx)
    
    if thread_id >= line_pairs_count:
        return

    curr_pair = line_pairs[thread_id]
    
    # Atomically reserve space for the original pair in output
    out_pair_index = atomic_add(out_pairs_index, 1)
    out_line_pairs[out_pair_index].x = curr_pair.x
    out_line_pairs[out_pair_index].y = curr_pair.y

    # Get minimum length of the two lines
    count = min(line_lengths[curr_pair.x], line_lengths[curr_pair.y])
    
    if count < 2:
        return  # Lines too short

    # Test 32 samples for divergence
    max_dist = 0.0
    step = count // 32
    if step == 0:
        step = 1
        
    for i in range(0, count, step):
        # Calculate indices into the flat vertex array
        idx1 = curr_pair.x * vertices_per_line + i * vertices_per_sample
        idx2 = curr_pair.y * vertices_per_line + i * vertices_per_sample
        
        v1 = line_vertices[idx1]
        v2 = line_vertices[idx2]
        
        dist = length(v1 - v2)
        if dist > max_dist:
            max_dist = dist

    if max_dist < max_allowed_line_dist:
        return  # Lines do not diverge

    # Calculate number of new lines
    new_lines = floor(sqrt(max_dist / max_allowed_line_dist))

    # Atomically allocate space for new seeds
    out_line_index = atomic_add(out_lines_index, new_lines)
    
    if (out_line_index + new_lines) >= lines_max_count:
        atomic_add(out_lines_index, -new_lines)  # Rollback
        return  # Not enough space

    # Calculate seed step
    seed_step = (seeds[curr_pair.y] - seeds[curr_pair.x]) / (new_lines + 1)

    last_out_pair_index = out_pair_index
    
    for i in range(new_lines):
        # Set new seed
        seeds[out_line_index + i] = seeds[curr_pair.x] + (i + 1) * seed_step
        
        # Atomically allocate next pair index
        next_out_pair_index = atomic_add(out_pairs_index, 1)
        
        # Link previous pair end to new seed
        out_line_pairs[last_out_pair_index].y = out_line_index + i
        
        # Link new seed to current pair end
        out_line_pairs[next_out_pair_index].x = out_line_index + i
        out_line_pairs[next_out_pair_index].y = curr_pair.y
        
        last_out_pair_index = next_out_pair_index
```

### Parameters
*   `maxAllowedLineDist`: The maximum distance between corresponding points of two lines before subdivision is triggered. Typical values depend on the scale of the vector field [S1, S2, unofficial].
*   `verticesPerSample`: Stride between sampled points in the `lineVertices` buffer. Set to `count / 32` to ensure exactly 32 samples are taken [S1, S2, unofficial].

### Edge Cases and Pitfalls
*   **Buffer Overflow**: If the pre-allocated buffer for lines is insufficient, the algorithm rolls back the atomic increment and skips the subdivision for that pair [S1, S2, unofficial].
*   **Short Lines**: If either line in a pair has fewer than 2 vertices, the divergence test is skipped [S2, unofficial].
*   **Performance**: The algorithm can be slow at the beginning because the number of new lines grows exponentially ($2^n$) in early iterations if divergence is high [S1, unofficial]. The square root formula helps mitigate this by limiting the number of added seeds based on the distance [S1, unofficial].
*   **Thread Communication**: Implementing adaptive algorithms on GPU is challenging due to the difficulty of thread communication. This method avoids complex synchronization by using atomic operations on static arrays [S1, unofficial].

## Subtopics

### [Adaptive Streamline Generation](7692-adaptive-streamline-generation.md)
An iterative algorithm to generate streamlines by starting with a fixed number of seeds, extending them via CUDA kernels, and recursively adding new seeds based on the endpoints of previously generated lines until a maximum number of adaptive steps is reached or no new lines are generated. It sets itself apart by focusing on geometric subdivision of lines rather than the integration engine. Choose it when explicit geometric refinement of existing trajectories is required.

### [Multi-Seed Streamline Tracking](12156-multi-seed-streamline-tracking.md)
Multi-Seed Streamline Tracking is a vector field visualization method that integrates multiple seed points simultaneously to generate streamlines, often within Adaptive Mesh Refinement (AMR) hierarchies. It solves the problem of visualizing flow connectivity and structure in complex datasets by allowing dense, parallel integration of paths. It sets itself apart from single-seed methods by processing multiple trajectories concurrently, and from static seeding strategies by supporting dynamic or neighborhood-based seed generation. Unlike [Adaptive Streamline Generation](7692-adaptive-streamline-generation.md) which focuses on geometric subdivision of lines, this method focuses on the integration engine and seed distribution logic. Choose it when high-throughput parallel integration is prioritized over explicit geometric subdivision.

### [Entropy-based Seeding](14471-entropy-based-seeding.md)
Entropy-based Seeding is a method for selecting streamline seed locations in 3D vector fields by using Shannon’s entropy to measure local information content. It places seeds proportionally to entropy values to quantitatively capture critical flow features, such as turbulent cores, ensuring important regions are densely sampled. It sets itself apart by using information-theoretic metrics rather than geometric distance. Choose it when quantitative feature importance mapping is required.

### [Feature Streamlines](19628-feature-streamlines.md)
Feature Streamlines visualizes vector fields by placing streamlines near significant features such as object surfaces, high velocity regions, or vortices. It extends Jobard et al.'s evenly-spaced placement by applying a smooth Degree of Interest (DOI) function to control seeding locations and streamline termination. Unlike sibling methods that rely on entropy or multi-seed strategies, this approach allows explicit, brush-based definition of focal interest regions. Choose it when user-guided or feature-specific focal visualization is needed.

## Operating characteristics
*   **Time Complexity**: The divergence test is $O(N)$ per pair, where $N$ is the number of samples (fixed at 32). The number of iterations depends on the flow complexity. The initial iterations can be slow due to exponential growth in the number of lines [S1, unofficial].
*   **Memory Complexity**: Requires pre-allocation of buffers for the maximum possible number of lines and pairs. The use of atomic operations allows dynamic growth within these static bounds [S1, unofficial].
*   **Performance**: The alternation between control and evaluation kernels invoked by the CPU makes the overall algorithm less efficient than a fully non-adaptive version, but the results are significantly better in capturing flow features [S1, unofficial].
*   **Strengths**: Effectively captures turbulent and vortex structures by increasing sampling density where needed [S1, unofficial].
*   **Limitations**: Performance overhead from CPU-GPU synchronization and atomic operations. Requires careful tuning of `maxAllowedLineDist` [S1, S2, unofficial].

## Background
The method was developed for real-time visualization of 3D vector fields using CUDA [S1, unofficial]. It addresses the challenge of implementing adaptive algorithms on GPU, where thread communication is difficult and memory management is complex [S1, unofficial]. The approach uses a subdivision strategy starting with two streamlines and iteratively adding seeds between diverging lines [S1, unofficial].

## Sources
[S1] Realtime visualization of 3D vector fields using CUDA | Marek's blog, https://marekfiser.com/projects/realtime-visualization-of-3D-vector-fields-using-CUDA/, fetched 2026-10-28 (unofficial)
[S2] NightElfik/Vector-field-visualization-using-cuda NightElfik/Vector-field-visualization-using-cuda on GitHub, https://github.com/NightElfik/Vector-field-visualization-using-cuda, fetched 2026-10-29 (unofficial)
