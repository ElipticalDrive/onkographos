# Procedural Tree Generation

Also called: Bezier Curve Tree Generation, Quadratic Bezier Tree, Tree Generation

## Overview
Procedural tree generation places voxel-based trees onto a terrain surface by identifying valid ground positions and filling a defined volume with trunk and leaf blocks [S2, unofficial]. It differs from sibling methods like [Deterministic Fixture Worlds](3941-deterministic-fixture-worlds.md) by focusing on organic, vertical structures rather than static geometric fixtures, and from [Biome and Voxel Layer Determination](4167-biome-and-voxel-layer-determination.md) by operating on specific placement logic rather than global layer composition [G]. The primary challenge is ensuring trees fit within chunk boundaries and do not intersect with existing geometry [S2, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
- `x`, `z`: Chunk-local integer coordinates for tree placement [G].
- `terrainHeight`: The height of the ground block at the placement coordinate [S2, unofficial].
- `chunkWidth`, `chunkHeight`: Dimensions of the voxel chunk [S2, unofficial].
- `TREE_PROBABILITY`: A float between 0 and 1 determining the likelihood of tree generation at a valid spot [G].
- `TREE_HEIGHT`: The height of the trunk in blocks [G].
- `world.ShouldPlaceTree(x, z)`: A boolean function determining if a tree is allowed at this location (e.g., biome checks) [S2, unofficial].

**Outputs:**
- Modified voxel array where trunk, leaf, and base blocks are set [S2, S4, unofficial].

### Data Structures
- `voxels`: A 3D array or flattened 1D array representing the chunk [G].
- Block types: Integer IDs or enums for ground, trunk, and leaf blocks [G].

### Steps
1. **Validation**: Call `world.ShouldPlaceTree(x, z)`. If false, abort [S2, unofficial].
2. **Probability Check**: Generate a random number `rnd`. If `rnd > TREE_PROBABILITY`, abort [G].
3. **Boundary Check**: Ensure the tree fits within the chunk.
   - Check `x` and `z` offsets against chunk borders to prevent leaf overflow (e.g., `x < 2` or `x > chunkWidth - 3`) [S2, unofficial].
   - Check `terrainHeight + TREE_HEIGHT` against `chunkHeight` [G].
4. **Placement Logic**:
   - **Base**: Place a ground block at `(x, terrainHeight, z)` [G].
   - **Trunk**: Place trunk blocks from `terrainHeight + 1` to `terrainHeight + trunkHeight` [S2, unofficial].
   - **Canopy**: Place leaf blocks in a shape defined by the specific variant (cone, box, ball) [S2, S4, unofficial].

### Formulas and Parameters
- **Trunk Height**: `trunkHeight = 4` (typical value in [S2, unofficial]).
- **Canopy Shape (Cone Variant)**: Uses Manhattan distance `distance = |offsetX| + |offsetZ|` [S2, unofficial].
- **Canopy Shape (Ball Variant)**: Checks squared Euclidean distance `distSq = (baseX - x)^2 + (baseZ - z)^2 + (baseY + height - y)^2` against `radius^2` [S4, unofficial].
- **Canopy Shape (Box Variant)**: Iterates over rectangular bounds `baseX ± leafWidth`, `baseZ ± leafWidth`, `baseY + trunkHeight ± leafHeight` [S4, unofficial].

### Edge Cases and Pitfalls
- **Chunk Overflow**: Trees placed near chunk edges must be clipped or prevented to avoid out-of-bounds writes [S2, unofficial].
- **Precision**: Integer arithmetic is sufficient for block placement [G].
- **Degenerate Input**: If `terrainHeight` is invalid (e.g., below sea level or above chunk height), placement must fail gracefully [G].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import random

# Constants
AIR = 0
GROUND = 1
TRUNK = 2
LEAVES = 3

def get_block(voxels, x, y, z):
    return voxels[x, y, z]

def set_block(voxels, x, y, z, block_type):
    voxels[x, y, z] = block_type

def place_tree(voxels, x, z, terrain_height, chunk_width, chunk_height, tree_height):
    # 1. Validation
    if not world.ShouldPlaceTree(x, z):
        return False

    # 2. Probability Check
    if random.random() > 0.5:  # Probability threshold [G]
        return False

    # 3. Boundary Check
    if x < 2 or x > chunk_width - 3:
        return False
    if z < 2 or z > chunk_width - 3:
        return False
    if terrain_height + tree_height >= chunk_height:
        return False

    # 4. Place Base
    set_block(voxels, x, terrain_height, z, GROUND)

    # 5. Place Trunk
    trunk_height = 4  # Typical value [S2, unofficial]
    for y in range(terrain_height + 1, terrain_height + trunk_height + 1):
        set_block(voxels, x, y, z, TRUNK)

    # 6. Place Canopy (Cone/Manhattan variant from [S2, unofficial])
    for leaf_y in range(terrain_height + trunk_height - 1, terrain_height + trunk_height + 2):
        for offset_z in range(-2, 3):
            for offset_x in range(-2, 3):
                distance = abs(offset_x) + abs(offset_z)
                if distance > 3:
                    continue
                set_block(voxels, x + offset_x, leaf_y, z + offset_z, LEAVES)

    return True
```

## Subtopics

### [PlaceTreeCone](5090-placetreecone.md)
PlaceTreeCone generates a procedural voxel tree consisting of a trunk and a leaf canopy shaped as a truncated cone. It places wood blocks for the trunk and leaf blocks in a conical shape, respecting chunk boundaries. The method is distinguished by two documented implementations: a radial gradient with a circular cross-section check, and a fixed Manhattan distance heuristic for the canopy shape. When to choose it: Not given in the sources. [PlaceTreeCone](5090-placetreecone.md)

### PlaceTreeBall
PlaceTreeBall generates a tree with a spherical leaf canopy by checking the squared Euclidean distance from the center of the leaf volume [S4, unofficial]. It is distinguished by its constant-radius spherical shape compared to the tapered cone of PlaceTreeCone [G]. When to choose it: Not given in the sources.

### PlaceTreeBox
PlaceTreeBox generates a tree with a rectangular prism leaf canopy by iterating over a 3D box centered on the trunk and placing leaf blocks probabilistically [S4, unofficial]. It is distinguished by its simple, blocky shape compared to the curved profiles of PlaceTreeCone and PlaceTreeBall [G]. When to choose it: Not given in the sources.

### Two-Pass Vegetation System
Two-Pass Vegetation System is a procedural generation strategy that decouples terrain creation (Pass 1) from vegetation decoration (Pass 2) to prevent chunk boundary corruptions [S5, unofficial]. Pass 1 generates stone/dirt/grass foundation. Pass 2 places tree trunks and leaves. It is distinguished by its explicit separation of terrain and vegetation logic [S5, unofficial]. When to choose it: Not given in the sources.

## Operating characteristics
- **Time Complexity**: Not given in the sources.
- **Memory Complexity**: Not given in the sources.
- **Performance**: Very fast. The primary cost is the random number generation and boundary checks [G].
- **Strengths**: Simple to implement, low memory overhead, easy to tune parameters [G].
- **Limitations**: Trees are static and do not adapt to terrain irregularities (e.g., slopes) [G]. Can look repetitive if not randomized [G].
- **When to use**: Not given in the sources.
- **When not to use**: Not given in the sources.

## Background
Procedural tree generation is a staple of voxel-based games like Minecraft [G]. The base placement logic originates from implementations that check for valid ground positions and apply probability thresholds [S2, unofficial]. Chunk boundary checks to prevent leaf overflow were introduced to maintain visual consistency across chunk borders [S2, unofficial]. Advanced variants utilize quadratic Bezier curves for branch generation and distance calculations for wood rings and bark [S3, unofficial]. The specific variants (Cone, Ball, Box) represent common simplifications used in voxel engines to balance visual appeal with computational cost [G].

## Sources
[S1] StanislavPetrovV/Minecraft, https://github.com/StanislavPetrovV/Minecraft, fetched 2026-10-26 (unofficial)
[S2] philip2012/voxel-forge, https://github.com/philip2012/voxel-forge, fetched 2026-10-27 (unofficial)
[S3] How Does It Work?, https://www.voxelquest.com/news/how-does-it-work, fetched 2026-10-29 (unofficial)
[S4] mayakeele/bad-minecraft, https://github.com/mayakeele/bad-minecraft, fetched 2026-10-27 (unofficial)
[S5] MProgramingUnityCsharp/VoxelCoreEngine, https://github.com/MProgramingUnityCsharp/VoxelCoreEngine, fetched 2026-10-27 (unofficial)
