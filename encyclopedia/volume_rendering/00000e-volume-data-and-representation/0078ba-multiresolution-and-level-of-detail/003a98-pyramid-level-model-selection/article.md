# Pyramid Level Model Selection

Also called: Native vs Legacy Pyramid Policy

## Overview
Pyramid Level Model Selection determines the level-of-detail (LOD) hierarchy model for streaming volume bricks based on dataset metadata and a user-defined policy [S1, unofficial]. It resolves conflicts between stored brick dimensions and renderer expectations by selecting between a native metadata-driven model and a uniform virtual model [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A dataset metadata object containing the original volume dimensions and the dimensions of each pyramid level; a policy string parameter (`'native'`, `'legacy'`, or `unset`) [S1, unofficial].
*   **Output:** A pyramid structure (list of level dimensions) or an `undefined` value to trigger a fallback mechanism [S1, unofficial].

**Data Structures**
The metadata contains the original volume dimensions and the dimensions of each pyramid level [S1, unofficial].

**Steps**
1.  Evaluate the `policy` parameter provided by the user or configuration [S1, unofficial].
2.  If `policy` is `'native'`, return `metadata.pyramid` directly [S1, unofficial].
3.  If `policy` is `'legacy'` or `unset`, return `undefined` to trigger a fallback to a uniform 2:1 virtual pyramid [S1, unofficial].
4.  The rendering engine detects the `undefined` return and constructs the virtual pyramid by repeatedly halving the original dimensions [S1, unofficial].

**Parameters**
*   `pyramid`: String enum.
    *   `'native'`: Uses per-axis factors from metadata [S1, unofficial].
    *   `'legacy'`: Forces a uniform 2:1 virtual pyramid [S1, unofficial].
    *   `unset`: Enables automatic fallback to the legacy model [S1, unofficial].

**Edge Cases and Pitfalls**
*   **Native Model Failure:** The native model fails if a coarse level is slightly smaller than half its parent's dimensions, which triggers the legacy fallback unless explicitly disabled [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def select_pyramid_model(metadata: dict, policy: str | None) -> list | None:
    """Selects the pyramid level model for volume streaming."""
    if policy == 'native':
        return list(metadata['pyramid'])
    # 'legacy' or unset triggers fallback to a uniform 2:1 virtual pyramid
    return None
```

## Subtopics

### [Composite Voxel Manager with Multi-resolution Selection](18732-composite-voxel-manager-with-multi-resolution-selection.md)
Resolves texture limit failures by maintaining multiple representations (sub-resolution, sub-region, server-side bricks) and selecting the optimal one based on resolution ceilings and region coverage. It sets itself apart by ensuring users see a reduced-resolution image rather than a failure while preserving measurement consistency. Choose it when large datasets exceed device texture limits.

### [Partial Diamond Mesh Volume](18964-partial-diamond-mesh-volume.md)
A sparse representation encoding only relevant diamonds from a hierarchical mesh, clustering them into "supercubes" to exploit spatial coherence. It sets itself apart by explicitly clustering diamonds to reduce overhead compared to explicit diamond-based or vertex-based representations. Choose it when efficient storage and transmission of volumetric data is required.

## Operating characteristics
*   The selection logic performs constant-time evaluation of the policy parameter [G].
*   The fallback mechanism generates a virtual pyramid by repeatedly halving dimensions, requiring storage proportional to the number of levels [S1, unofficial].

## Background
Not given in the sources.

## Sources
[S1] Show HN: Kiln – WebGPU-native out-of-core volume rendering for multi-GB datasets, https://github.com/MPanknin/kiln-render, fetched 2026-10-26 (unofficial)
