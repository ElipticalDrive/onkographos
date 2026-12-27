# Voxel Data Packing and Mapping


## Overview
Voxel Data Packing and Mapping optimizes volume data storage and transfer by converting floating-point datasets into compact 8-bit integer formats for graphics memory [S1, unofficial]. It solves bandwidth and memory constraints during data loading by packing up to four data values into a single 32-bit voxel [S1, unofficial]. It differs from [Voxel Material Packing](4907-voxel-material-packing.md) by focusing on initial host-to-GPU format conversion rather than material indexing [S1, unofficial]. It differs from [Voxel Block Data Layout](7171-voxel-block-data-layout.md) by operating on a per-voxel packing basis rather than a hierarchical block structure [G].

## How it works
### Inputs and Outputs
*   **Input:** Floating-point volume dataset stored on disk or in host memory.
*   **Output:** Packed voxel buffer in graphics memory (32-bit integers) or pipeline-ready formats.

### Data Structures
**Graphics Memory Voxel (32-bit):**
*   Layout: 4 bytes total.
*   Content: Up to four 8-bit integer values.
*   Source: [S1, unofficial]

### Steps
1.  Load the floating-point dataset from disk. [S1, unofficial]
2.  Apply a user-specified mapping function to convert each floating-point value to an 8-bit integer. [S1, unofficial]
3.  Pack up to four converted values into a single 32-bit voxel. [S1, unofficial]
4.  Transfer the packed voxel buffer to graphics memory. [S1, unofficial]

### Formulas and Parameters
*   **Mapping:** $V_{int} = \text{Map}(V_{float})$, where $V_{int} \in [0, 255]$ and $\text{Map}$ is user-specified. [S1, unofficial]
*   **Memory Size:** $Size_{voxel} = 32 \text{ bits} = 4 \text{ bytes}$. [S1, unofficial]
*   **Parameters:** The mapping function is user-specified and can be changed dynamically within the Cave environment. [S1, unofficial]

### Edge Cases and Pitfalls
*   **Mapping Updates:** Changing the floating-point-to-integer mapping requires a full update of the dataset in graphics memory, which may take a few seconds. [S1, unofficial]
*   **Precision:** Converting to 8-bit integers inherently loses precision compared to the original floating-point data. [S1, unofficial]

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def pack_volume_to_gpu(float_data, mapping_func):
    """
    Converts a flat list of floating-point values to a packed 32-bit integer buffer for GPU upload.
    
    Args:
        float_data: List or array of floating-point values.
        mapping_func: Callable mapping a float to an 8-bit integer (0-255).
        
    Returns:
        packed_buffer: List of 32-bit integers ready for graphics memory.
    """
    packed_buffer = []
    num_voxels = len(float_data) // 4
    for i in range(num_voxels):
        voxel_32bit = 0
        for j in range(4):
            idx = i * 4 + j
            val_8bit = mapping_func(float_data[idx])
            voxel_32bit |= (val_8bit << (8 * j))
        packed_buffer.append(voxel_32bit)
    return packed_buffer
```

## Subtopics

### [Voxel Format Handling](22610-voxel-format-handling.md)
Voxel format handling provides flexible support for varying bit-depths and field compositions in volume rendering, distinguishing between data stored in system memory ("memory voxels") and data processed in rendering pipelines ("pipeline voxels"). It solves the problem of hardware and API incompatibility with diverse voxel layouts by allowing simple transformations (e.g., table lookups) to convert memory formats into pipeline-ready formats. This approach sets it apart from rigid, fixed-format renderers by enabling user-defined field sequences and modular shader binding, though it introduces complexity in managing multiple format definitions.

## Operating characteristics
*   **Memory:** Each voxel occupies 32 bits (4 bytes) in graphics memory when using the 4-value 8-bit packing scheme. [S1, unofficial]
*   **Performance:** A 500×500×100 voxel dataset fits entirely in graphics memory. [S1, unofficial] Animating 48 time steps required offline downsampling to 128×128×100. [S1, unofficial]
*   **Scaling:** Not given in the sources.
*   **Strengths:** Reduces memory bandwidth requirements by converting to 8-bit integers; allows flexible field definitions. [S1, unofficial]
*   **Limitations:** Loss of precision due to 8-bit conversion; updating the mapping requires a full graphics memory update taking a few seconds. [S1, unofficial]

## Background
The method originated in the context of the IEEE Visualization 2004 Contest for the Cave environment. [S1, unofficial] It was used to explore large datasets like hurricane simulations. [S1, unofficial]

## Sources
[S1] IEEE Visualization 2004 Contest: User Friendly Volume Data Set Exploration in the Cave, http://vis.computer.org/vis2004contest/brown/, fetched 2026-10-28 (unofficial)
