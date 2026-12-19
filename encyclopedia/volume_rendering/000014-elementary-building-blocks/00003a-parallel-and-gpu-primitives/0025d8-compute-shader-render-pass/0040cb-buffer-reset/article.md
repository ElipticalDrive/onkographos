# Buffer Reset

Also called: resetBuffer

## Overview
Buffer Reset uses a compute shader to reset a buffer to a specific value [S1, unofficial]. It provides a bulk initialization step for GPU-side data structures, distinct from per-pixel or per-fragment operations.

## How it works
**Inputs and Outputs:**
- Input: An SSBO bound to the compute shader and an element count [S1, unofficial].
- Input: A uniform `value` specifying the target reset value [S1, unofficial].
- Output: The bound buffer is overwritten with `value` [S1, unofficial].

**Data Structures:**

**Steps:**
1. Bind the SSBO to the compute shader [S1, unofficial].
2. Set the uniform `arraySize` to the element count [S1, unofficial].
3. Set the uniform `value` to the target reset value [S1, unofficial].
4. Execute the shader with `numGroups = ComputeShader::getNumGroups(count)` and `group size = ComputeShader::getMaxGroupSize()` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def reset_buffer(ssbo, count, value):
    # 1. Bind ssbo to the compute shader
    # 2. Set uniform "arraySize" to count
    # 3. Set uniform "value" to value
    group_size = 256  # Typical compute shader group size
    num_groups = (count + group_size - 1) // group_size
    # 4. Execute shader with numGroups and group size
    # Dispatch compute shader with (num_groups, 1, 1)
    pass
```

**Parameters:**
- `arraySize`: Uniform set to the element count [S1, unofficial].
- `value`: Uniform set to the target reset value [S1, unofficial].
- `group_size`: Determined by `ComputeShader::getMaxGroupSize()` [S1, unofficial].

**Edge Cases and Pitfalls:**

## Subtopics

### Pixel Buffer Clear
Clears a tile's pixels in the framebuffer to 0 [S2, unofficial]. The method calculates width $w = \text{screensize}.x$, initializes $yoffset = \text{tileorg}.y \times w$, loops $y$ from $\text{tileorg}.y$ to $\text{tileorg}.y + \text{TILESIZE} - 1$ while incrementing $yoffset$ by $w$, loops $x$ from $\text{tileorg}.x$ to $\text{tileorg}.x + \text{TILESIZE} - 1$, and sets $\text{pixels}[x + yoffset] = 0$ [S2, unofficial].

## Operating characteristics

## Background

## Sources
[S1] AlfonsoLRz/VoxelFragmentML, https://github.com/AlfonsoLRz/VoxelFragmentML, fetched 2026-10-26 (unofficial)
[S2] bsegovia/mini.q, https://github.com/bsegovia/mini.q, fetched 2026-10-26 (unofficial)
