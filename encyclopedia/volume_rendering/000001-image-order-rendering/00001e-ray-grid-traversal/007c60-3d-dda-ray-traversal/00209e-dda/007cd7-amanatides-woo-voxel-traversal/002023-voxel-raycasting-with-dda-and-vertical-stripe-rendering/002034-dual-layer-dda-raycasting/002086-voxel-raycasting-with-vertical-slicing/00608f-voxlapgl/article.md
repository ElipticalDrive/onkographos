# VoxlapGL

Also called: VoxelRenderer

## Overview
VoxlapGL is a raycasting technique that renders a 3D voxel grid by exploiting vertical ray coherence to slice the space with multiple planes [S1, unofficial]. It determines visible voxel segments in software and projects them as rectangles onto the screen using an OpenGL stencil buffer [S1, unofficial]. Unlike its sibling [Voxel Raycasting with Vertical Slicing](2296-voxel-raycasting-with-vertical-slicing.md), which renders and combines lines, VoxlapGL projects rectangles and contains no quadrant distinctions in its traversal code [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D voxel array (Voxel Space) and camera position/orientation [S1, unofficial].
*   **Output:** A 2D screen image [S1, unofficial].

**Data Structures:**
The memory layout matches the VXL format [S1, unofficial].
1.  **Column Pointers:** A 1024x1024 array of pointers, each pointing to the start of a column's data [S1, unofficial].
2.  **Column Data:** Each column stores a simple array containing the number of visible parts, their length, and the actual voxel data [S1, unofficial].
    *   *Memory Note:* Storing solid/air information in a separate boolean array for a 1024x1024x256 map requires 32MB of memory without any actual voxel data [S1, unofficial].

**Algorithm Steps:**
1.  **Plane Selection:** Determine the number of raycast planes based on the view direction [S1, unofficial]: ~300 planes when looking towards the horizon, ~800 when viewing from above, and ~1000 when looking straight up or down [S1, unofficial].
2.  **Grid Traversal:** For each plane, step through all columns hit by the raycast plane using efficient grid stepping without quadrant distinctions, relying on bitwise operations and incremental updates [S1, unofficial].
3.  **Visibility Determination:** In software, determine which parts of the columns are visible [S1, unofficial].
4.  **Projection:** Project all visible parts in the plane onto a virtual projection line that maintains a constant distance to the eye point and is perpendicular to the ground [S1, unofficial].
5.  **Rendering:** Use OpenGL to project a rectangle onto the screen using a stencil buffer, filling the entire screen with the projected data [S1, unofficial].

**Grid Traversal Pseudocode:**
The core grid stepping logic handles all directional cases in a single loop using incremental operations [S1, unofficial]. Adapted to valid Python syntax:

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def step_grid(tp, ti, ipi, ip):
    # tp: list of two integers representing target positions on grid boundaries for x and y axes
    # ti: list of two integers representing step increments (+1 or -1) for each axis
    # ipi: list of two integers representing index increments for the column array for each axis
    # ip: integer representing the current column index
    # d: integer representing the distance to the next grid boundary
    # k: axis index (0 or 1) with the smaller target position
    k = 1 if tp[1] < tp[0] else 0  # Implements sign-extraction equivalent to C's unsigned shift
    d = tp[k]
    tp[k] += ti[k]
    ip += ipi[k]
    return d, ip
```
*Note: `BLOCKSCAN.KC` from EVALDRAW provides a working example of this algorithm [S1, unofficial].*

**Parameters:**
*   **Field of View:** 90 degrees [S1, unofficial].
*   **Viewspace Culling:** Provides a 4x speed boost when looking towards the horizon [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Memory Usage:** Storing solid/air information in a simple array for a 1024x1024x256 map requires 32MB of memory without any actual voxel data [S1, unofficial].
*   **Performance:** Using OpenGL for the second pass (copy & project color data) yields minimal or negative speedup on older graphics hardware, and may cause deceleration on newer hardware [S1, unofficial].
*   **Boundary Calculation:** Calculating grid boundaries for "perfect" looking cubes using interpolation requires one multiplication per column [S1, unofficial].

## Operating characteristics
*   **Hardware Requirements:** Requires at least a Pentium Pro CPU and a graphics adapter supporting OpenGL [S1, unofficial].
*   **Performance:** Viewspace culling is critical for performance, providing a 4x speed boost at a 90-degree FOV when looking towards the horizon [S1, unofficial].
*   **Limitations:** The reliance on OpenGL for the second pass can be a bottleneck; software-based projection might be faster on older hardware, while newer hardware may also suffer from deceleration due to this approach [S1, unofficial].
*   **Complexity:** The grid traversal is optimized to avoid quadrant distinctions, reducing branching overhead [S1, unofficial].

## Background
VoxlapGL was developed by Sebastian Scholz in 2004/2005 as a forum demo [S1, unofficial]. The author discusses and compares the method with VoxLap in a forum context, noting differences in implementation such as rectangle projection via stencil buffer versus line combination [S1, unofficial]. The demo was distributed as a ZIP archive with batch files for execution [S1, unofficial].

## Sources
[S1] Forum archive / Ken Silverman / VoxlapGL, https://jonof.id.au/forum/topic-166.html, fetched 2026-10-24 (unofficial)
