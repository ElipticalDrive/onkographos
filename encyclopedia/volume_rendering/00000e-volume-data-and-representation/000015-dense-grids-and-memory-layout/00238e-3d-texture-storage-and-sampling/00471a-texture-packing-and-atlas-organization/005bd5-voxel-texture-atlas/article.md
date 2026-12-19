# Voxel Texture Atlas


## Overview
A Voxel Texture Atlas combines multiple distinct voxel texture resources into a single large 2D texture at runtime to reduce material bind calls during rendering [S1, unofficial]. Unlike legacy approaches that store 3–4 separate textures per building in `.SET` files, this method sub-allocates a unified texture space, requiring fragment shaders to map UV coordinates to specific sub-regions rather than using the default 0–1 range [S1, unofficial]. It addresses CPU-bound performance issues in dense scenes such as cities, even when using modern APIs like Vulkan [S1, unofficial].

## How it works
The method manages the lifecycle of a single large texture resource and a memory allocator for sub-textures.

**Inputs and Outputs:**
*   **Input:** A collection of voxel texture definitions (e.g., from `.SET` files), each with specific width and height dimensions [S1, unofficial].
*   **Output:** A single `ObjectTextureID` representing the atlas, and a mapping from logical texture IDs to physical rectangular regions (`Rect`) within that atlas [S1, unofficial].

**Data Structures:**
1.  **`RenderTextureAtlasManager`**: Contains `WIDTH` and `HEIGHT` (static constexpr integers), `atlasTextureID` (`ObjectTextureID`), and methods `init()` and `add()` [S1, unofficial].
2.  **`Rect`**: Represents an allocated region with `x`, `y`, `width`, and `height` fields [S1, unofficial].
3.  **`TextureBuilder`**: Contains the pixel data (texels) and dimensions (`width`, `height`) of the source texture [S1, unofficial].
4.  **2D Heap**: Tracks free rectangular regions within the atlas to manage sub-allocation [S1, unofficial].

**Parameters:**
*   **Atlas Dimensions:** `WIDTH` and `HEIGHT` are static constexpr integers, typically 2048, but can be 1024 or 4096 [S1, unofficial].
*   **Voxel Texture Dimensions:** Assumed to be 64 $\times$ 64 pixels to simplify the 2D heap packing logic [S1, unofficial].
*   **Mipmapping:** Disabled; the engine does not generate mipmaps [S1, unofficial].

**Steps:**
1.  **Initialization:** Create a 2D texture of fixed dimensions `WIDTH` and `HEIGHT` using the renderer's `createObjectTexture` function, storing the resulting `ObjectTextureID` in `atlasTextureID` [S1, unofficial].
2.  **Allocation:** When `add(textureBuilder)` is called, query the 2D heap for a free rectangular region matching the `TextureBuilder`'s dimensions [S1, unofficial]. If none exists, log an error indicating the failure to find a free width $\times$ height rectangle and return an empty `Rect` [S1, unofficial]. If found, lock the atlas texture via `lockObjectTexture()`, write the `TextureBuilder`'s texels into the allocated region, and unlock via `unlockObjectTexture()` [S1, unofficial]. Update the 2D heap to mark the region as occupied [S1, unofficial].
3.  **Loading:** In `LoadVoxelDefTextures`, create a `ScopedObjectTextureRef` for the source texture, initialize a `RenderVoxelLoadedTexture`, and pass the `TextureBuilder` to `textureAtlasManager.add()` [S1, unofficial].
4.  **Rendering & Batching:** Fragment shaders must be revised to use UV coordinates mapped to the specific sub-region of the atlas rather than the default 0 to 1 range [S1, unofficial]. `RenderVoxelChunkManager`'s batching logic must be revised to compare `RenderTextureAtlasEntryID` with adjacent faces instead of `ObjectTextureID` [S1, unofficial].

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

class TextureBuilder:
    def __init__(self, width, height, pixels):
        self.width = width
        self.height = height
        self.pixels = pixels  # Raw byte array of texels

class TwoDimensionalHeap:
    """Tracks free rectangular regions for sub-allocation [G]."""
    def __init__(self):
        self.free_regions = []
    def findFreeRect(self, w, h):
        # Standard 2D bin-packing or skyline algorithm [G]
        for region in self.free_regions:
            if region.width >= w and region.height >= h:
                return Rect(region.x, region.y, w, h)
        return None
    def allocate(self, rect):
        # Split remaining free space after allocation [G]
        pass

class ScopedObjectTextureRef:
    """Manages lifetime of a texture reference in VRAM [G]."""
    def __init__(self, texture_id, renderer):
        self.texture_id = texture_id
        self.renderer = renderer
    def __enter__(self): return self
    def __exit__(self, *args): pass

class RenderVoxelLoadedTexture:
    def __init__(self):
        self.atlasRect = None
    def init(self, asset, texture_ref):
        pass

def createObjectTexture(width, height, depth):
    # Allocates GPU memory for a texture of given dimensions [G]
    return 1  # Simulated handle

def lockObjectTexture(texture_id):
    # Maps texture memory to CPU-accessible buffer [G]
    pass

def unlockObjectTexture(texture_id):
    # Unmaps CPU buffer, uploading changes to GPU [G]
    pass

def copyTextureData(texture_id, rect, pixels):
    # Copies pixel bytes into texture memory at rect offset [G]
    pass

class RenderTextureAtlasManager:
    WIDTH = 2048
    HEIGHT = 2048

    def __init__(self):
        self.atlasTextureID = None
        self.heap = TwoDimensionalHeap()

    def init(self):
        self.atlasTextureID = createObjectTexture(self.WIDTH, self.HEIGHT, 1)
        if self.atlasTextureID < 0:
            return False
        return True

    def add(self, textureBuilder):
        rect = self.heap.findFreeRect(textureBuilder.width, textureBuilder.height)
        if rect is None or rect.isEmpty():
            print(f"Couldn't find a free {textureBuilder.width}x{textureBuilder.height} rect in atlas.")
            return Rect(0, 0, 0, 0)

        lockObjectTexture(self.atlasTextureID)
        copyTextureData(self.atlasTextureID, rect, textureBuilder.pixels)
        unlockObjectTexture(self.atlasTextureID)

        self.heap.allocate(rect)
        return rect

class RenderVoxelChunkManager:
    def loadVoxelDefTextures(self, textureAtlasManager):
        textures = []
        # Iterate through voxel definitions (e.g., from .SET files)
        for textureAsset in voxel_definitions:
            with ScopedObjectTextureRef(textureAsset.id, None) as voxelTextureRef:
                newTexture = RenderVoxelLoadedTexture()
                newTexture.init(textureAsset, voxelTextureRef)
                textures.append(newTexture)
                
                textureBuilder = TextureBuilder(textureAsset.width, textureAsset.height, textureAsset.pixels)
                textureRect = textureAtlasManager.add(textureBuilder)
                
                if not textureRect.isEmpty():
                    newTexture.atlasRect = textureRect
```

## Subtopics

### [World-coord-keyed canonical encoding via bidirectional UVW↔RGB atlas](24535-world-coord-keyed-canonical-encoding-via-bidirectional-uvw-r.md)
Collapses spatial identity and color identity into a single coordinate system, mapping 3D voxel coordinates directly to 2D texture coordinates and RGB values. Enables $O(1)$ bidirectional lookup without explicit mapping storage.

## Operating characteristics
*   **Time Complexity:** Not given in the sources. Texture upload is linear in the number of texels [G].
*   **Memory Complexity:** $WIDTH \times HEIGHT \times \text{bytesPerTexel}$ [G].
*   **Performance:** Significantly reduces CPU overhead by minimizing material bind calls and draw call state changes, particularly beneficial in CPU-bound scenarios like city rendering [S1, unofficial].
*   **Limitations:** Requires fragment shaders to use custom UV transformation logic. No mipmapping support is provided in the base implementation [S1, unofficial].
*   **When to use:** High-density voxel environments with many small textures where draw call overhead dominates [G].
*   **When not to use:** Scenes with very few unique textures or where dynamic texture updates are frequent and fragmented [G].

## Background
The concept was proposed by afritz1 in GitHub Issue #341 on September 7, 2026, for the OpenTESArena project [S1, unofficial]. It addresses the legacy practice of organizing voxel textures in `.SET` files as 3–4 separate textures per building, advocating for a modern approach of a single big texture sub-allocated within an atlas to improve rendering efficiency [S1, unofficial].

## Sources
[S1] Add voxel texture atlas to reduce draw calls, https://github.com/afritz1/OpenTESArena/issues/341, fetched 2026-10-27 (unofficial)
