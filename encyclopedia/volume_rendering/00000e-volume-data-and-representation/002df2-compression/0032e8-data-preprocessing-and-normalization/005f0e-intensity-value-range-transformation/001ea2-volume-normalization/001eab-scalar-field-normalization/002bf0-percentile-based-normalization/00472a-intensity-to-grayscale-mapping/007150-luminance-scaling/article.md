# Luminance Scaling

Also called: Image Data Type Casting, Luminance Mapping

## Overview
Luminance Scaling converts a multi-component unsigned char volume to a single-component unsigned short volume using luminance scaling [S1, unofficial]. It replaces the volume structure rather than appending the computed luminance to the original data, distinguishing it from Luminance Conversion [S1, unofficial]. It builds on [Intensity-to-Grayscale Mapping](11937-intensity-to-grayscale-mapping.md) by preparing multi-component data for single-channel rendering pipelines [S1, unofficial].

## How it works
**Inputs:** A volume dataset with type `VTK_UNSIGNED_CHAR` containing multi-component scalar data [S1, unofficial].

**Outputs:** A volume dataset with type `VTK_UNSIGNED_SHORT` containing a single-component scalar field [S1, unofficial].

**Data Structures:** Source pointer cast to `unsigned char*` and destination pointer cast to `unsigned short*` [S1, unofficial].

**Formula:** The output value $V_{out}$ for each voxel is calculated as:
$$ V_{out} = (0.299 \cdot C_0 + 0.587 \cdot C_1 + 0.114 \cdot C_2) \times 255.0 $$
where $C_0, C_1, C_2$ are the input scalar components [S1, unofficial].

**Parameters:** Weights are $0.299$ (Red), $0.587$ (Green), and $0.114$ (Blue) [S1, unofficial]. The scale factor is $255.0$ [S1, unofficial].

**Steps:**
1. Get the volume extent [S1, unofficial].
2. Loop over voxel indices $(i, j, k)$ [S1, unofficial].
3. If the data type is `VTK_UNSIGNED_CHAR`, cast the source pointer to `unsigned char*` and the destination pointer to `unsigned short*` [S1, unofficial].
4. Compute the weighted sum: $0.299 \cdot R + 0.587 \cdot G + 0.114 \cdot B$ [S1, unofficial].
5. Scale the result: $\text{temp} \times 255.0$ [S1, unofficial].
6. Assign the result to the destination buffer [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def luminance_scaling(src_data: list[int], extent: tuple[int, int, int]) -> list[int]:
    I, J, K = extent
    num_voxels = I * J * K
    dst_data = [0] * num_voxels
    for i in range(I):
        for j in range(J):
            for k in range(K):
                idx = i * J * K + j * K + k
                r = src_data[3 * idx]
                g = src_data[3 * idx + 1]
                b = src_data[3 * idx + 2]
                luminance = 0.299 * r + 0.587 * g + 0.114 * b
                temp = luminance * 255.0
                dst_data[idx] = int(temp)
    return dst_data
```

**Edge Cases and Pitfalls:**
- Input type must be `VTK_UNSIGNED_CHAR` for the direct casting path [S1, unofficial].
- The formula scales the weighted sum by 255.0, producing values up to 65025, which fits within a 16-bit unsigned short (max 65535) [G].
- Floating-point intermediate results are truncated to integers upon assignment to the destination buffer [G].

## Subtopics

### Luminance Conversion
Converts a multi-scalar-component volume (e.g., RGB) into a single-channel representation by computing luminance and appending it to the original data [S1, unofficial]. This is used when independent component rendering is disabled [S1, unofficial]. The formula is $L = 0.299 \cdot C_0 + 0.587 \cdot C_1 + 0.114 \cdot C_2$ [S1, unofficial]. The parameter `independentcomponents` (bool) controls whether multi-component volumes are merged via luminance appending (false) or processed separately (true) [S1, unofficial].

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] juanprietob/QtVTKViewer, https://github.com/juanprietob/QtVTKViewer, fetched 2026-10-27 (unofficial)
