# Selective Cutting
Also called: Selective Cutting Tool
## Overview
Selective Cutting is an interaction method for volume visualization that allows users to remove volume data layer by layer, explicitly excluding internal parts from being cut [S1, unofficial]. It builds on [Clipping plane for volume suppression](887-clipping-plane-for-volume-suppression.md) by enabling sequential, non-destructive removal of outer layers to reveal internal structures [S1, unofficial].
## How it works
Inputs and outputs: The input is a volumetric dataset and user commands specifying the cut sequence [G]. The output is a visualization state where specified outer layers are hidden, exposing inner volumes [G].

Data structures: Exact layouts, fields, sizes, and bit packing are not given in the sources [S1, unofficial]. The volume is conceptually represented as a 3D voxel grid with an associated visibility mask tracking which layers have been cut [G].

Numbered steps:
1. Initialize the visualization with the full volume dataset [G].
2. Receive user input specifying an outer layer to cut [S1, unofficial].
3. Identify voxels belonging to the current outermost visible layer [G].
4. Update the visibility mask to exclude these voxels [G].
5. Re-render the volume, hiding the excluded voxels [G].
6. Repeat steps 2–5 to sequentially expose deeper layers [S1, unofficial].

Formulas: Not given in the sources [S1, unofficial].

Parameters: Not given in the sources [S1, unofficial].

Edge cases and pitfalls: Not given in the sources [S1, unofficial].

Pseudocode:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def selective_cut(volume_data, visibility_mask, user_cut_command):
    # volume_data: 3D list of voxel values
    # visibility_mask: 3D list of booleans, True for visible voxels
    # user_cut_command: specifies which layer to cut
    # Returns: updated visibility_mask
    
    # Identify voxels in the current outermost visible layer
    # The sources do not specify how layers are spatially or value-defined. [G]
    layer_mask = [[False] * len(row) for row in visibility_mask]
    
    # Update visibility state to exclude the cut layer
    visibility_mask = [[v and not l for v, l in zip(row_v, row_l)] for row_v, row_l in zip(visibility_mask, layer_mask)]
    
    return visibility_mask
```
## Subtopics

### [Hand-rail cut gesture](22303-hand-rail-cut-gesture.md)
The hand-rail cut gesture is a whole-hand interaction technique that partitions volume data along a plane defined by the orientation and movement direction of the user's hand rail. It builds on [Selective Cutting](14293-selective-cutting.md) by allowing the user to cut the volume layer by layer, excluding internal parts from being cut. It sets itself apart from standard clipping by treating the cut as a physical incision via a sliding hand motion, providing immediate visual feedback through a drawn line.

## Operating characteristics
Time and memory complexity: Not given in the sources [S1, unofficial].
Measured performance: Not given in the sources [S1, unofficial].
Scaling: Not given in the sources [S1, unofficial].
Strengths and limitations: Not given in the sources [S1, unofficial].
When to use it and when not: Not given in the sources [S1, unofficial].

## Background
Origin: Described in the context of volume visualization interaction techniques [S1, unofficial].
History and development: Mentioned as a feature in approaches using cutting planes to visualize inner parts of anatomical datasets, such as those in anatomical atlases by Höhne et al. [S1, unofficial].
Where it is used: Anatomical atlases and volume visualization for exploring internal structures [S1, unofficial].

## Sources
[S1] Enhanced perception in volume visualization, https://doi.org/10.5821/dissertation-2117-94929, fetched 2026-10-26 (unofficial)
