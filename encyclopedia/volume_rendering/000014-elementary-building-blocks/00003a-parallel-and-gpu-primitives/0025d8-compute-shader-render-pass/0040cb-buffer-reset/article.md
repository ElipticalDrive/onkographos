# Buffer Reset

Also called: resetBuffer

## Overview
Buffer Reset is a compute shader primitive used to reset a buffer to a specific value [S1, unofficial]. It builds on [Compute Shader Render Pass](3658-compute-shader-render-pass.md) and is cited for bulk buffer initialization [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A buffer (ssbo) and a count of elements [S1, unofficial].
- Input: A scalar `value` to fill the buffer with [S1, unofficial].
- Output: The buffer contents are overwritten with `value` [S1, unofficial].

**Data Structures:**
- Not given in the sources.

**Steps:**
1. Bind the ssbo to the compute shader [S1, unofficial].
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
    # 4. Execute shader with numGroups = ComputeShader::getNumGroups(count), group size = ComputeShader::getMaxGroupSize()
    pass # GPU dispatch implementation not provided in the sources.
```

**Parameters:**
- `arraySize`: The total number of elements in the buffer [S1, unofficial].
- `value`: The scalar value to write into the buffer [S1, unofficial].
- `group_size`: Determined by `ComputeShader::getMaxGroupSize()` [S1, unofficial].

**Edge Cases and Pitfalls:**
- Not given in the sources.

## Subtopics

### Pixel Buffer Clear
Clears a tile's pixels in the framebuffer to 0 [S2, unofficial]. It is chosen when resetting a specific rectangular region of the screen buffer rather than a generic compute buffer [S2, unofficial].

**Steps:**
1. Calculate width $w = \text{screensize}.x$ [S2, unofficial].
2. Initialize $yoffset = \text{tileorg}.y \times w$ [S2, unofficial].
3. Loop $y$ from $\text{tileorg}.y$ to $\text{tileorg}.y + \text{TILESIZE} - 1$, incrementing $yoffset$ by $w$ each iteration [S2, unofficial].
4. Loop $x$ from $\text{tileorg}.x$ to $\text{tileorg}.x + \text{TILESIZE} - 1$ [S2, unofficial].
5. Set $\text{pixels}[x + yoffset] = 0$ [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def clear_pixel_tile(pixels, screensize, tileorg, tilesz):
    w = screensize.x
    for y in range(tileorg.y, tileorg.y + tilesz):
        yoffset = y * w
        for x in range(tileorg.x, tileorg.x + tilesz):
            pixels[x + yoffset] = 0
```

## Operating characteristics
- Time Complexity: Not given in the sources.
- Memory Complexity: Not given in the sources.
- Performance: Not given in the sources.
- Strengths: Not given in the sources.
- Limitations: Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] AlfonsoLRz/VoxelFragmentML, https://github.com/AlfonsoLRz/VoxelFragmentML, fetched 2026-10-26 (unofficial)
[S2] bsegovia/mini.q, https://github.com/bsegovia/mini.q, fetched 2026-10-26 (unofficial)
