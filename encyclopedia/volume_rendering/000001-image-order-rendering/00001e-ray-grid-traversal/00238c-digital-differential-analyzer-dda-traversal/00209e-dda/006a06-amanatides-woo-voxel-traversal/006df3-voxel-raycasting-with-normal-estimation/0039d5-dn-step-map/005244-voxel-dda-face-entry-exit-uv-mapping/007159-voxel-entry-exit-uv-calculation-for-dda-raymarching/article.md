# Voxel Entry/Exit UV Calculation for DDA Raymarching

## Overview
This method computes the normalized entry and exit UV coordinates of a ray within a voxel during Digital Differential Analyzer (DDA) traversal, enabling smooth terrain rendering by determining if the ray passes through voxel content or exits [S1, unofficial].

## How it works
**Inputs and Outputs**
- **Inputs**: Current ray position, last ray position, ray direction, voxel index ($I \in [0, 7]$), and a traversal mask ($M$) [S1, unofficial].
- **Outputs**: Entry UV ($U_{entry}$), exit UV ($U_{exit}$), voxel center ($C$), midpoint ($U_{mid}$), and a boolean flag indicating whether to break the traversal loop [S1, unofficial].

**Data Structures**
- **Mask ($M$)**: A `bool3` where exactly one component is `true`, indicating the axis and direction of the face intersection [S1, unofficial].
- **Ray Position**: A 3D vector representing the intersection point in voxel space [S1, unofficial].

**Steps**
1. **Compute Exit UV**: Subtract the last array position from the current ray position to obtain the exit UV [S1, unofficial]:
   $$U_{exit} = P_{curr} - P_{prev}$$
2. **Compute Entry UV**: Subtract the floor of the current ray position from the current ray position to obtain the entry UV [S1, unofficial]:
   $$U_{entry} = P_{curr} - \lfloor P_{curr} \rfloor$$
3. **Calculate Voxel Center**: Map the voxel index ($I \in [0, 7]$) to a value between 1 and 8, then scale to [0, 1] [S1, unofficial]:
   $$C = (I + 1) \times 0.125$$
4. **Compute Midpoint**: Average the entry and exit UVs to find the ray's position in the middle of the voxel segment [S1, unofficial]:
   $$U_{mid} = \frac{U_{entry} + U_{exit}}{2}$$
5. **Determine Traversal Continuation**: Compare the midpoint to the center to decide if the ray has exited the relevant content [S1, unofficial]:
   - If $U_{mid} < C$, break the traversal [S1, unofficial].
   - For side faces (e.g., X-axis entry), compute boundary Y coordinates using linear interpolation between adjacent corners [S1, unofficial]:
     $$Y_{min\_max} = (Y_{left} + Y_{right}) \times 0.5$$
     $$Y_{height} = U_{entry}.x \times (Y_{min\_max}.y - Y_{min\_max}.x) + Y_{min\_max}.x$$
     If $U_{entry}.y < Y_{height}$, break [S1, unofficial].

**Parameters**
- **$d$**: Distance to the next voxel face along the ray direction, computed via length check or mask multiplication [S1, unofficial].
- **$M$**: A `bool3` indicating which voxel faces the ray enters/exits; exactly one boolean is true per step [S1, unofficial].

**Pitfalls**
- The mask must contain exactly one true boolean; otherwise, the length trick for extracting distance fails [S1, unofficial].
- Entry/exit checks require separate handling for upward/downward traversal (e.g., `ray_step.y == 1` implies hitting from below, requiring additional voxel flags for inverted surfaces) [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_voxel_uv(P_curr, P_prev, voxel_index, mask, Y_left, Y_right):
    # Step 1: Compute Exit UV
    U_exit = P_curr - P_prev

    # Step 2: Compute Entry UV
    U_entry = P_curr - floor(P_curr)

    # Step 3: Calculate Voxel Center
    center = (voxel_index + 1) * 0.125

    # Step 4: Compute Midpoint
    U_mid = (U_entry + U_exit) * 0.5

    # Step 5: Determine Traversal Continuation
    if U_mid < center:
        return U_entry, U_exit, True

    # Handle side faces for smooth terrain
    if mask.x:
        Y_min_max = (Y_left, Y_right) * 0.5
        Y_height = U_entry.x * (Y_min_max.y - Y_min_max.x) + Y_min_max.x
        if U_entry.y < Y_height:
            return U_entry, U_exit, True

    return U_entry, U_exit, False
```

## Subtopics

### Voxel DDA Face Entry/Exit UV Mapping
The parent method that provides the basic DDA traversal framework. This method extends it by adding UV calculation. [Voxel DDA Face Entry/Exit UV Mapping](14681-voxel-dda-face-entry-exit-uv-mapping.md)

## Operating characteristics
Not given in the sources.

## Background
This method originates from discussions on implementing smooth voxel terrain using DDA raymarching, as described in an unofficial video tutorial [S1, unofficial].

## Sources
[S1] Trying to make smooth voxel terrain with DDA raymarching, https://www.youtube.com/watch?v=jiGCB9jTEzs, fetched 2026-10-25 (unofficial)
