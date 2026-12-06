# Minibatch Splitting
Also called: Chunked Ray Rendering Loop, Ray Batching, Ray Chunking, Staged Ray Rendering

## Overview
Minibatch splitting manages GPU memory usage during volume rendering by processing large ray bundles in fixed-size chunks [S1, S2, unofficial]. It aggregates the results from individual chunk renders into final tensors, ensuring full-resolution output is maintained while preventing out-of-memory errors [S1, S2, unofficial]. It differs from standard batch rendering by explicitly iterating over subsets of rays rather than processing the entire ray bundle in a single forward pass [S1, S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A tensor of ray parameters (origins, directions, or query points) representing the full ray bundle for a frame or scene [S2, unofficial].
*   **Output:** A dictionary or tensor of rendered results (e.g., color, depth, normals) with the same batch/ray dimension as the input, aggregated from chunked processing [S1, unofficial].

**Data Structures:**
*   **Chunk List:** A list of tensors, each containing a subset of the input rays [S2, unofficial].
*   **Result List:** A list of dictionaries or tensors, where each entry holds the output tensors for one chunk [S1, unofficial].

**Parameters:**
*   `chunksize`: The number of rays per minibatch. The default value is 8192 ($1024 \times 8$) [S2, unofficial].

**Steps:**
1.  Split the input ray bundle tensor into a list of minibatches using a list comprehension with a step size equal to `chunksize` [S2, unofficial].
2.  Initialize an empty list to store results for each output key [S1, unofficial].
3.  Iterate through each minibatch in the chunk list:
    a. Call the rendering function (e.g., `render_rayschunk`) with the current minibatch [S1, unofficial].
    b. Append the resulting tensors to the corresponding lists in the result accumulator [S1, unofficial].
4.  Concatenate all accumulated tensors along the batch/ray dimension (`DIM_BATCHIFY`) to form the final output tensors [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def minibatch_splitting(inputs: torch.Tensor, chunksize: int = 8192) -> torch.Tensor:
    """
    Splits a ray bundle tensor into chunks, processes them, and concatenates results.
    
    Args:
        inputs: Tensor of ray parameters (shape: [N, ...]).
        chunksize: Number of rays per chunk.
        
    Returns:
        Concatenated result tensor.
    """
    # Step 1: Split inputs into chunks
    chunks = [inputs[i:i + chunksize] for i in range(0, inputs.shape[0], chunksize)]
    
    # Step 2: Initialize result accumulator
    all_results = []
    
    # Step 3: Process each chunk
    for chunk in chunks:
        # [G] The sources do not provide the internal rendering implementation.
        # In practice, this calls the renderer's forward pass for the chunk.
        chunk_result = render_rayschunk(chunk)
        all_results.append(chunk_result)
        
    # Step 4: Concatenate results along the batch dimension (DIM_BATCHIFY)
    final_output = torch.cat(all_results, dim=0)
    
    return final_output
```

**Edge Cases and Pitfalls:**
*   **Memory Limits:** If `chunksize` is too large, GPU out-of-memory errors may still occur [S2, unofficial].
*   **Boundary Conditions:** The list comprehension naturally handles the final chunk containing fewer rays than `chunksize` [S2, unofficial].
*   **Precision and Overhead:** Not given in the sources.

## Operating characteristics
*   **Memory Usage:** Bounded by `chunksize` per chunk rather than the full ray bundle, preventing out-of-memory errors [S1, S2, unofficial].
*   **Performance:** Not given in the sources.
*   **Strengths:** Prevents OOM errors; allows full-resolution output; simple to implement [S1, S2, unofficial].
*   **Limitations:** Not given in the sources.

## Background
Minibatch splitting is a technique used in deep learning-based volume rendering, particularly in NeRF implementations, to handle large datasets or high-resolution images by splitting ray bundles into manageable minibatches [S1, S2, unofficial].

## Sources
[S1] ziyc/L-Tracing, https://github.com/ziyc/L-Tracing, fetched 2026-10-26 (unofficial)
[S2] rigved-sanku/NeRF-Implementation-for-Efficient-3D-Scene-Reconstruction, https://github.com/rigved-sanku/NeRF-Implementation-for-Efficient-3D-Scene-Reconstruction, fetched 2026-10-27 (unofficial)
