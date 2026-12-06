# Chunk Draw Call Preparation

Also called: Block Rendering, Chunk Draw

## Overview
Chunk Draw Call Preparation iterates through a chunk's 3D block array to invoke rendering for each block instance [S1, unofficial]. It prepares a `ChunkDrawCall` structure containing the chunk pointer, total index count, and shader position offset [S2, unofficial]. This method focuses on immediate draw-state preparation per chunk, unlike [Chunk-Based Voxel Rendering](21851-chunk-based-voxel-rendering.md) which manages long-term vertex buffer updates [G].

## How it works
**Inputs and Outputs:**
*   **Input:** A `Chunk` object containing a 3D array of `Block` instances [S1, unofficial].
*   **Output:** A populated `ChunkDrawCall` structure and executed draw calls for visible blocks [S1, unofficial][S2, unofficial].

**Data Structures:**
*   `ChunkDrawCall`: Holds `chunk` pointer, `numIndices` counter, and `shaderPositionOffset` [S2, unofficial].
*   `Block`: Represents a single voxel unit.
*   `BlockMask`: Associated with each block, containing `doRender` (boolean array of size 6), `faces` (array of 6 `VertexContainer` objects), `render` flag, and `outline` flag [S1, unofficial].

**Steps:**
1. Initialize the `ChunkDrawCall` structure with the chunk pointer, set `numIndices` to 0, and set `shaderPositionOffset` to the chunk's position [S2, unofficial].
2. Iterate through the chunk's 3D block array using nested loops [S1, unofficial].
3. For each `Block`, invoke its `draw()` method [S1, unofficial].
4. Inside `Block.draw()`, if the block's render flag is true and a mask exists, call `mask.draw()` [S1, unofficial].
5. Inside `mask.draw()`, iterate through the 6 faces ($i = 0$ to $5$) [S1, unofficial].
6. If `doRender[i]` is true, retrieve the face (lazily initializing via `makeFace(i)` if null) and render it [S1, unofficial].
7. If `outline` is true, set line color and width, then draw the block's wireframe [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class ChunkDrawCall:
    def __init__(self):
        self.chunk = None
        self.numIndices = 0
        self.shaderPositionOffset = 0.0

class VertexContainer:
    def render(self):
        pass

class BlockMask:
    def __init__(self):
        self.render = False
        self.outline = False
        self.doRender = [False] * 6
        self.faces = [None] * 6
        self.OUTLINE_R = 1.0
        self.OUTLINE_G = 1.0
        self.OUTLINE_B = 1.0
        self.OUTLINE_WIDTH = 2.0

def gl_color3f(r, g, b):
    pass

def gl_line_width(w):
    pass

def draw_rect_prism(a, b):
    pass

def prepare_chunk_draw_calls(chunk):
    draw_call = ChunkDrawCall()
    draw_call.chunk = chunk
    draw_call.numIndices = 0
    draw_call.shaderPositionOffset = chunk.position

    for x in range(chunk.width):
        for y in range(chunk.height):
            for z in range(chunk.depth):
                block = chunk.blocks[x][y][z]
                if block is not None:
                    draw_block(block)
    return draw_call

def draw_block(block):
    if not block.render:
        return
    mask = block.mask
    if mask is None:
        return
    mask_draw(mask)

def mask_draw(mask):
    if not mask.render:
        return
    for i in range(6):
        if mask.doRender[i]:
            face = mask_get_face(mask, i)
            face.render()
    if mask.outline:
        gl_color3f(mask.OUTLINE_R, mask.OUTLINE_G, mask.OUTLINE_B)
        gl_line_width(mask.OUTLINE_WIDTH)
        draw_rect_prism(mask.block.a, mask.block.b)

def mask_get_face(mask, i):
    if mask.faces[i] is None:
        mask.faces[i] = mask_make_face(mask, i)
    return mask.faces[i]

def mask_make_face(mask, i):
    return VertexContainer()
```

**Parameters:**
*   `OUTLINE_R`, `OUTLINE_G`, `OUTLINE_B`: Outline color components [S1, unofficial].
*   `OUTLINE_WIDTH`: Line width for debug outlines [S1, unofficial].

**Edge Cases:**
*   **Null Blocks:** The loop must handle null entries in the block array if the chunk is sparse [G].
*   **Lazy Initialization:** `mask_get_face` must handle null `VertexContainer` instances by calling `mask_make_face` to generate geometry on demand [S1, unofficial].

## Subtopics

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of blocks in the chunk, as every block is visited [G].
*   **Memory Complexity:** $O(1)$ additional memory per visible block for the draw call structure, plus lazy geometry storage [G].
*   **Strengths:** Simple implementation; separates visibility culling from geometry generation [G].
*   **Limitations:** Iterating every block every frame can be costly for dense chunks; does not support batching across chunks [G].

## Background
This method is derived from the `voxel-party` and `Cube` repositories, which implement basic voxel rendering engines [S1, unofficial][S2, unofficial]. It reflects a straightforward object-order approach where each block is treated as an independent drawable entity within a chunk [G].

## Sources
[S1] aaasen/voxel-party, https://github.com/aaasen/voxel-party, fetched 2026-10-27 (unofficial)
[S2] gabkhanfig/Cube, https://github.com/gabkhanfig/Cube, fetched 2026-10-27 (unofficial)
