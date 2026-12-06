# Voxel Texture Atlas


## Overview
A technique to combine multiple discrete voxel textures into a single large 2D texture (atlas) at runtime to reduce CPU-bound performance overhead caused by frequent material binding calls during rendering [S1, unofficial]. It addresses the inefficiency of legacy systems where voxel data is organized as multiple separate textures per entity (e.g., 3–4 textures per building in `.SET` files) by sub-allocating them within one unified texture object [S1, unofficial]. Unlike [Texture Uniting (Multi-Channel Packing)](2470-texture-uniting-multi-channel-packing.md) or [3D Volume Atlas Packing](7158-3d-volume-atlas-packing.md), this method specifically targets runtime dynamic allocation for voxel-based geometry to optimize draw call batching in CPU-limited scenarios [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A collection of voxel texture definitions (e.g., from `.SET` files), each with fixed dimensions (typically $64 \times 64$ pixels) [S1, unofficial].
- Output: A single 2D texture object (identified by `ObjectTextureID`) containing all voxel textures, and a mapping from logical texture IDs to their physical coordinates within the atlas [S1, unofficial].

**Data Structures:**
1.  **`RenderTextureAtlasManager`**:
    -   `WIDTH`: Static integer defining atlas width (e.g., 2048) [S1, unofficial].
    -   `HEIGHT`: Static integer defining atlas height (e.g., 2048) [S1, unofficial].
    -   `atlasTextureID`: Handle to the underlying GPU texture [S1, unofficial].
    -   `freeRects`: List of `Rect` objects representing free rectangular regions within the atlas for sub-allocation [S1, unofficial].
2.  **`Rect`**: Represents an allocated sub-region with fields `x`, `y`, `width`, and `height` [S1, unofficial].
3.  **`RenderVoxelLoadedTexture`**: Holds the initialized texture data and references the atlas entry [S1, unofficial].

**Numbered Steps:**
1.  **Initialization**: Create the atlas texture using the renderer's `createObjectTexture` function with dimensions $WIDTH \times HEIGHT \times 1$ (no mipmaps) [S1, unofficial]. Store the resulting `ObjectTextureID` [S1, unofficial].
2.  **Heap Setup**: Initialize the 2D heap to represent the entire atlas area as a single free rectangle [S1, unofficial].
3.  **Texture Loading**: For each voxel texture definition: load the texture file into RAM, create a `ScopedObjectTextureRef`, and initialize a `RenderVoxelLoadedTexture` object [S1, unofficial].
4.  **Atlas Allocation**:
    a. Call `textureAtlasManager.add(textureBuilder)` [S1, unofficial].
    b. The manager searches the 2D heap for a free rectangle fitting the texture dimensions ($64 \times 64$) [S1, unofficial].
    c. If found, lock the atlas texture (`renderer.lockObjectTexture()`), write the texels from the `TextureBuilder` into the allocated rectangle, and unlock the texture (`renderer.unlockObjectTexture()`) [S1, unofficial].
    d. If no free rectangle is found, log an error: "Couldn't find a free $W \times H$ rect in atlas" [S1, unofficial].
5.  **Batching Update**: Modify the `RenderVoxelChunkManager` to compare `RenderTextureAtlasEntryID` (the atlas index) with adjacent faces instead of the original `ObjectTextureID` [S1, unofficial].
6.  **Shader Update**: Update fragment shaders to use UV coordinates mapped to the specific sub-region of the atlas rather than the default $[0, 1]$ range [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Rect:
    def __init__(self, x, y, width, height):
        self.x = x
        self.y = y
        self.width = width
        self.height = height
    def isEmpty(self):
        return self.width <= 0 or self.height <= 0

class RenderTextureAtlasManager:
    WIDTH = 2048
    HEIGHT = 2048

    def __init__(self):
        self.atlasTextureID = None
        self.freeRects = []

    def init(self, renderer):
        self.atlasTextureID = renderer.createObjectTexture(self.WIDTH, self.HEIGHT, 1)
        if self.atlasTextureID < 0:
            return False
        self.freeRects.append(Rect(0, 0, self.WIDTH, self.HEIGHT))
        return True

    def add(self, renderer, textureBuilder):
        targetWidth = textureBuilder.width
        targetHeight = textureBuilder.height
        
        rect = self._findFreeRect(targetWidth, targetHeight)
        if rect.isEmpty():
            print("Couldn't find a free %dx%d rect in atlas." % (targetWidth, targetHeight))
            return Rect()
        
        self._allocateRect(rect, targetWidth, targetHeight)
        
        renderer.lockObjectTexture(self.atlasTextureID)
        renderer.populateObjectTexture(self.atlasTextureID, textureBuilder.texels, rect.x, rect.y)
        renderer.unlockObjectTexture(self.atlasTextureID)
        
        return rect

    def _findFreeRect(self, width, height):
        for rect in self.freeRects:
            if rect.width >= width and rect.height >= height:
                return rect
        return Rect(0, 0, 0, 0)

    def _allocateRect(self, rect, width, height):
        self.freeRects.remove(rect)
        # Standard guillotine split [G]
        if rect.width > width:
            self.freeRects.append(Rect(rect.x + width, rect.y, rect.width - width, height))
        if rect.height > height:
            self.freeRects.append(Rect(rect.x, rect.y + height, width, rect.height - height))
```

**Parameters:**
-   **Atlas Dimensions**: `WIDTH` and `HEIGHT` are static integers. Typical value is 2048, but 1024 or 4096 are also supported [S1, unofficial].
-   **Voxel Texture Dimensions**: Assumed to be $64 \times 64$ pixels to simplify 2D heap packing logic [S1, unofficial].
-   **Mipmapping**: Not used in this engine [S1, unofficial].

**Edge Cases and Pitfalls:**
-   **UV Mapping**: Fragment shaders must be revised to map UVs to the specific sub-region of the atlas; default $[0, 1]$ UVs will sample the wrong texture [S1, unofficial].
-   **Batching Logic**: The `RenderVoxelChunkManager` must compare `RenderTextureAtlasEntryID` with adjacent faces, not the original `ObjectTextureID`, to correctly batch textures from the same atlas [S1, unofficial].
-   **Allocation Failure**: If the heap cannot find a free rectangle, an error is logged, and the texture is not added [S1, unofficial].

## Operating characteristics
-   **Time Complexity**: Not given in the sources.
-   **Memory Complexity**: Not given in the sources.
-   **Measured Performance**: Reduces CPU-bound performance issues in dense scenes (e.g., cities) by minimizing material bind calls [S1, unofficial].
-   **Strengths**: Simple implementation, effective for fixed-size textures, reduces state changes [S1, unofficial].
-   **Limitations**: No mipmapping support, static atlas size requires runtime reallocation or resizing if full, fixed texture dimensions simplify packing but reduce flexibility [S1, unofficial].

## Background
The method was proposed by afritz1 in GitHub Issue #341 on September 7, 2026, for the OpenTESArena project [S1, unofficial]. It was introduced to address CPU-bound rendering bottlenecks in city scenes, even when using Vulkan, by replacing the legacy approach of 3–4 separate textures per building in `.SET` files with a single sub-allocated texture [S1, unofficial].

## Sources
[S1] Add voxel texture atlas to reduce draw calls, https://github.com/afritz1/OpenTESArena/issues/341, fetched 2026-10-27 (unofficial)
