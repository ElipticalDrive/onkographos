# Chunk Data Structure — Dictionary with Embedded Chunk Data

Also called: Dictionary with Embedded Chunk Data

## Overview
This method stores voxel chunks in a dictionary, with block data stored directly on every chunk [S1, unofficial]. It is used for managing active chunks in infinite voxel worlds [S1, unofficial]. It is reported as pretty slow at chunk loading compared to fixed-size array approaches [S1, unofficial].

## How it works
**Inputs and outputs:** Not given in the sources. [G]

**Data structures:** A dictionary maps chunk coordinates to chunk objects, with block data stored directly on each chunk [S1, unofficial]. Exact layouts, fields, sizes, and bit packing are not given in the sources. [G]

**Steps:**
1. Compute the chunk coordinates for the requested position [G].
2. Query the dictionary for the chunk key [G].
3. If the key exists, return the stored chunk object [G].
4. If the key is absent, generate or load the block data, instantiate a chunk object, insert it into the dictionary, and return it [S1, unofficial].

**Formulas:** Not given in the sources. [G]

**Parameters:** Not given in the sources. [G]

**Edge cases and pitfalls:** Reported as pretty slow at chunk loading [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Chunk:
    def __init__(self, x, z, blocks):
        self.x = x
        self.z = z
        self.blocks = blocks

class World:
    def __init__(self):
        self.chunks = {}

    def get_chunk(self, x, z):
        key = (x, z)
        if key in self.chunks:
            return self.chunks[key]
        # Chunk generation and block data layout not specified in sources [G]
        blocks = []
        chunk = Chunk(x, z, blocks)
        self.chunks[key] = chunk
        return chunk
```

## Subtopics

### Dual Dictionary Chunk Storage
This variant stores chunks in a dictionary and block data in a separate dictionary [S1, unofficial]. It causes chunk loading speed to drop by about 10 times due to two dictionary lookups and multiple memory jumps to access chunk data [S1, unofficial].

## Operating characteristics

## Background
Originated from discussions on implementing infinite voxel terrain in Unity, specifically comparing dictionary-based approaches to array-based shifting [S1, unofficial].

## Sources
[S1] Unity3D: Efficiently loading chunks in an infinite voxel engine, https://gamedev.stackexchange.com/questions/101463/unity3d-efficiently-loading-chunks-in-an-infinite-voxel-engine, fetched 2026-10-26 (unofficial)
