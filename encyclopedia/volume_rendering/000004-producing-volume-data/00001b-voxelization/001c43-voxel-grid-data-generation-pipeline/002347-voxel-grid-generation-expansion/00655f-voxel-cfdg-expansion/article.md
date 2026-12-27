# Voxel CFDG Expansion
Also called: Context-Free Grammar Voxel Generation, Recursive Branching Voxel Generation

## Overview
Voxel CFDG Expansion generates a 3D voxel structure using a Context-Free Grammar (CFDG) style recursive branching algorithm with probability-based face selection [S1, unofficial].

## How it works
**Inputs:**
- `PARAMS`: Configuration object containing `rootSize`, `scaleDecay`, `maxDepth`, `spread`, `upBias`, `trunkChance`, `sideChance` [S1, unofficial].
- `MAX_VOXELS`: Integer hard limit on generated voxels (default: 10000) [S1, unofficial].
- `rng()`: Pseudo-random number generator function returning values in $[0, 1)$ [S1, unofficial].

**Outputs:**
- `voxels`: Array of voxel objects, each containing `x`, `y`, `z` (rounded coordinates), `size` (integer), and `depth` [S1, unofficial].

**Data Structures:**
- `Queue`: FIFO structure storing voxel objects with fields: `x` (float), `y` (float), `z` (float), `size` (float), `depth` (int), `fromDir` (array of 3 floats or `null`) [S1, unofficial].
- `Voxel`: Object with fields `x`, `y`, `z` (integers), `size` (integer) [S1, unofficial].

**Steps:**
1. Initialize `queue` with a single root voxel: `{x: 0, y: 0, z: 0, size: PARAMS.rootSize, depth: 0, fromDir: null}` [S1, unofficial].
2. Initialize `voxels` as an empty array [S1, unofficial].
3. While `queue.length > 0` and `voxels.length < MAX_VOXELS`:
   a. Pop `voxel` from `queue` [S1, unofficial].
   b. Calculate `iSize = max(1, round(voxel.size))` [S1, unofficial].
   c. Push `{x: round(voxel.x), y: round(voxel.y), z: round(voxel.z), size: iSize}` to `voxels` [S1, unofficial].
   d. Calculate `childSize = voxel.size * PARAMS.scaleDecay` [S1, unofficial].
   e. If `voxel.depth >= PARAMS.maxDepth` or `childSize < 0.5`, continue to next iteration [S1, unofficial].
   f. Calculate `iChildSize = max(1, round(childSize))` [S1, unofficial].
   g. Calculate `step = (iSize * 0.5 + iChildSize * 0.5) * PARAMS.spread` [S1, unofficial].
   h. Define `FACES = [[1,0,0], [-1,0,0], [0,-1,0], [0,1,0], [0,0,1], [0,0,-1]]` [S1, unofficial].
   i. For each `face` in `FACES`:
      i. Calculate probability `prob` [S1, unofficial].
         - If `voxel.fromDir` is `null`: `prob = 0.5 - face[1] * PARAMS.upBias * 0.4` [S1, unofficial].
         - Else:
           - Calculate `d = dot3(face, voxel.fromDir)` [S1, unofficial].
           - If `d < 0`, skip this face [S1, unofficial].
           - If `d > 0`, `prob = PARAMS.trunkChance` [S1, unofficial].
           - If `d == 0`, `prob = PARAMS.sideChance` [S1, unofficial].
      ii. If `rng() <= prob`, push `{x: voxel.x + face[0]*step, y: voxel.y + face[1]*step, z: voxel.z + face[2]*step, size: childSize, depth: voxel.depth + 1, fromDir: face}` to `queue` [S1, unofficial].
4. Return `voxels` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def voxel_cfdg_expansion(params, max_voxels, rng):
    queue = [{'x': 0.0, 'y': 0.0, 'z': 0.0, 'size': params['rootSize'], 'depth': 0, 'fromDir': None}]
    voxels = []
    faces = [[1,0,0], [-1,0,0], [0,-1,0], [0,1,0], [0,0,1], [0,0,-1]]
    
    while len(queue) > 0 and len(voxels) < max_voxels:
        voxel = queue.pop(0)
        
        i_size = max(1, round(voxel['size']))
        voxels.append({
            'x': round(voxel['x']),
            'y': round(voxel['y']),
            'z': round(voxel['z']),
            'size': i_size
        })
        
        child_size = voxel['size'] * params['scaleDecay']
        
        if voxel['depth'] >= params['maxDepth'] or child_size < 0.5:
            continue
            
        i_child_size = max(1, round(child_size))
        step = (i_size * 0.5 + i_child_size * 0.5) * params['spread']
        
        for face in faces:
            if voxel['fromDir'] is None:
                prob = 0.5 - face[1] * params['upBias'] * 0.4
            else:
                d = face[0]*voxel['fromDir'][0] + face[1]*voxel['fromDir'][1] + face[2]*voxel['fromDir'][2]
                if d < 0:
                    continue
                elif d > 0:
                    prob = params['trunkChance']
                else:
                    prob = params['sideChance']
            
            if rng() <= prob:
                queue.append({
                    'x': voxel['x'] + face[0] * step,
                    'y': voxel['y'] + face[1] * step,
                    'z': voxel['z'] + face[2] * step,
                    'size': child_size,
                    'depth': voxel['depth'] + 1,
                    'fromDir': face
                })
                
    return voxels
```

**Parameters:**
- `rootSize`: Initial voxel size. Not given in the sources. [S1, unofficial]
- `scaleDecay`: Size multiplier per depth level. Not given in the sources. [S1, unofficial]
- `maxDepth`: Maximum recursion depth. Not given in the sources. [S1, unofficial]
- `spread`: Distance multiplier between parent and child voxels. Not given in the sources. [S1, unofficial]
- `upBias`: Bias factor for upward branching probability. Not given in the sources. [S1, unofficial]
- `trunkChance`: Probability of branching along the same direction as parent. Not given in the sources. [S1, unofficial]
- `sideChance`: Probability of branching along perpendicular directions. Not given in the sources. [S1, unofficial]
- `MAX_VOXELS`: 10000 [S1, unofficial].

**Edge Cases and Pitfalls:**
- Precision: Coordinates are rounded to integers upon insertion into the `voxels` array, but float arithmetic is used for queue positions and step calculations [S1, unofficial].
- Boundaries: The algorithm does not enforce external boundaries; voxels may grow indefinitely if `MAX_VOXELS` and `maxDepth` are not constrained [S1, unofficial].
- Degenerate Input: If `childSize < 0.5`, branching stops for that branch [S1, unofficial].

## Operating characteristics
- Time Complexity: Linear with respect to the number of generated voxels, bounded by `MAX_VOXELS` and `maxDepth`. Each voxel is processed once [S1, unofficial].
- Memory Complexity: Linear with respect to the number of generated voxels, storing the `voxels` array and the `queue` [S1, unofficial].
- Strengths: Simple CPU-based generation; produces organic, tree-like structures suitable for smoke/fog simulation [S1, unofficial].
- Limitations: No spatial coherence beyond local branching; may produce gaps or overlaps depending on `spread` and `scaleDecay` [S1, unofficial].
- When to use: When generating initial smoke volumes from a point source with hierarchical growth [S1, unofficial].
- When not to use: When precise fluid dynamics or large-scale uniform volumes are required [S1, unofficial].

## Background
The algorithm is defined in [S1, unofficial]. It is used in procedural geometry generation for 3D graphics, specifically for creating smoke and fog volumes [S1, unofficial].

## Sources
[S1] meodai/heerich, https://github.com/meodai/heerich, fetched 2026-10-26 (unofficial)
