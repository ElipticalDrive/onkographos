# Warp Animation

Also called: Linear Interpolation between Views, View Configuration Animation

## Overview
Warp Animation is an interactive visualization technique that generates a dense sequence of intermediate frames between two distinct view configurations ($V_1$ and $V_2$) by linearly interpolating the spatial position of data points [S1]. It solves the problem of visual discontinuity when switching between different representations (e.g., 3D volume rendering and 2D histograms), allowing users to track data patterns and preserve their mental map during transitions [S1]. Unlike static dual-view layouts, it creates a continuous morphing effect where shading remains fixed to ensure visual consistency of specific data groups [S1].

## How it works
**Inputs:**
- Source view configuration $V_1$ contains points $p_1$ [S1].
- Target view configuration $V_2$ contains corresponding points $p_2$ [S1].
- The time parameter $t$ controls interpolation progress [S1].

**Outputs:**
- The output is an interpolated view $V(t)$ with points $p(t)$ and fixed shading $s(p)$ [S1].

**Data Structures:**
- Points are represented as coordinates in their respective view spaces; for 3D DVR, $p$ includes $(x, y, z)$, and for 2D, $(x, y)$ [S1].
- Shading $s(p)$ is a scalar or vector (e.g., RGB color) associated with each point [S1].

**Steps:**
1. Step 1 identifies the corresponding point $p_2 \in V_2$ for each point $p_1 \in V_1$ [S1]. The sources do not specify an automatic algorithm for this mapping; it is implied that the correspondence is defined by the visualization context or user interaction [G].
2. Step 2 calculates the interpolated position $p(t)$ using linear interpolation:
   $$p(t) = (1 - t)p_1 + t p_2$$
   where $p_1$ is the position in $V_1$, $p_2$ is the position in $V_2$, and $t$ is the time parameter [S1].
3. Step 3 assigns the shading $s(p)$ of the interpolated point to be identical to the shading of the corresponding source or target point [S1]. For 2D images, $s$ is the pixel color; for 3D volumes, $s$ is the DVR voxel color [S1].
4. Step 4 renders the set of points $\{p(t)\}$ with their fixed shading $s(p)$ [S1].

**Parameters:**
- The time parameter $t$ controls animation progress and direction [S1].
- The range $[0, 1]$ covers forward animation ($V_1 \to V_2$), while values outside this range allow reverse animation [S1].
- The parameter is controlled by horizontal mouse drag [S1].

**Edge Cases and Pitfalls:**
- When animating towards a 2D view (e.g., histogram) from a 3D DVR view, depth ordering must be handled explicitly [S1].
- The $z$ (depth) values from the 3D view $V_1$ are used to order pixels in the 2D view $V_2$, ensuring pixels with low $z$ values are rendered under pixels with high $z$ values [S1].
- The method imposes no constraints on the configurations $V_1$ and $V_2$, allowing them to map different data attributes to axes differently [S1].
- Logical correspondence must be maintained by the user or system [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def warp_animation(p1, p2, t, s):
    """
    Calculate the interpolated position and fixed shading for a single point.
    
    Args:
        p1: Position vector in source view V1.
        p2: Position vector in target view V2.
        t: Interpolation factor.
        s: Fixed shading value (pixel color for 2D, DVR voxel color for 3D).
        
    Returns:
        p_t: Interpolated position vector.
        s: Fixed shading value.
    """
    # Linear interpolation of position
    p_t = (1.0 - t) * p1 + t * p2
    # Shading is fixed to the source/target point's color
    return p_t, s
```

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Strengths:** Creates a dense sequence of intermediate frames that makes data patterns more visible than in either static view alone [S1]. Allows users to visually track patterns and preserve mental maps [S1]. Supports interaction (brushing, digging) in the interpolated view [S1].
- **Limitations:** Requires manual or predefined correspondence between points in $V_1$ and $V_2$ [S1]. Depth ordering issues arise when transitioning between 3D and 2D views [S1].
- **When to use:** When exploring relationships between different visual representations of the same data (e.g., DVR and scatterplot) and when users need to maintain context during view changes [S1].

## Background
Warp Animation was introduced in the context of "Color Tunneling" for interactive exploration and selection in volumetric datasets [S1]. It extends a dual-view design originally used for trajectory analysis to the more general case of DVR data exploration [S1]. The technique has been applied to exploring brain structures, detecting astronomical outliers, and eliminating complex regions in 2D images [S1].

## Sources
[S1] Color Tunneling: Interactive Exploration and Selection in Volumetric Datasets, https://doi.org/10.1109/pacificvis.2014.61, fetched 2026-10-26
