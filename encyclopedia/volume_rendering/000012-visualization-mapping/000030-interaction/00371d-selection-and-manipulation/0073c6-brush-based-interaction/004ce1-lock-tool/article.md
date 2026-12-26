# Lock Tool
Also called: Lock Brush
## Overview
The Lock Tool is a selection and manipulation mechanism that specifies data points immune to modification by other brush or dig tools, allowing users to protect specific data subsets during exploration [S1]. It sets apart from standard brushing by inverting the visibility logic: locked points are rendered visible while unlocked points are hidden, effectively isolating the protected subset [S1].
## How it works
The Lock Tool operates on a set of data points $P$ (voxels or samples) within a view [S1]. It maintains a locked set $L \subseteq P$ [S1]. The core mechanism involves a 'lock brush' defined by a center $c$ and size $s$, which determines the spatial predicate for selection [S1].

**Inputs and Outputs:**
*   **Input:** User interaction events (mouse clicks, wheel scrolls, double-clicks) and the current state of the locked set $L$ [S1].
*   **Output:** Updated locked set $L$ and the rendering state where $p \in L$ is visible and $p \notin L$ is invisible [S1].

**Data Structures:**
*   **Locked Set ($L$):** A boolean flag or bitmask associated with each data point $p \in P$ [S1].

**Steps:**
1.  **Brush Definition:** The lock brush is defined by its center $c$ (screen coordinates) and size $s$ [S1].
2.  **Size Adjustment:** The lock-brush size is adjusted via the mouse wheel [S1].
3.  **Add Mode:** Invoked by holding `Shift` and clicking the left mouse button [S1]. For all points $p$ within the brush ($\|p - c\| \le s$), add $p$ to the locked set $L$ [S1].
4.  **Remove Mode:** Invoked by holding `Control` and clicking the left mouse button [S1]. For all points $p$ within the brush ($\|p - c\| \le s$), remove $p$ from the locked set $L$ [S1].
5.  **Invert Mode:** Invoked by double-clicking in the view [S1]. For all points $p \in P$, toggle the locked status: if $p \in L$, remove it; if $p \notin L$, add it [S1].
6.  **Rendering:** Render all points $p \in L$ as visible [S1]. Do not render points $p \notin L$ (invisible) [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def update_lock_state(points, center, radius, mode):
    """
    Updates the locked status of points based on brush interaction.
    points: List of data point objects with attributes .position and .locked.
    center: (x, y) coordinates of the brush center.
    radius: float radius of the brush.
    mode: 'add', 'remove', or 'invert'.
    """
    for p in points:
        if mode == 'invert':
            p.locked = not p.locked
        else:
            dist = ((p.position[0] - center[0])**2 + (p.position[1] - center[1])**2)**0.5
            if dist <= radius:
                if mode == 'add':
                    p.locked = True
                elif mode == 'remove':
                    p.locked = False
    return points

def process_lock_interaction(event, points, brush_radius):
    """
    Processes user interaction to update the lock set and brush radius.
    event: Dict with keys 'type', 'modifiers', 'delta', 'position'.
    points: List of all data points in the view.
    brush_radius: Current brush radius.
    """
    if event['type'] == 'wheel':
        brush_radius = max(0.0, brush_radius + event['delta'])
        return brush_radius

    if event['type'] == 'double_click':
        # Invert lock set for all points in the view
        update_lock_state(points, (0, 0), float('inf'), 'invert')
        return brush_radius

    if event['type'] == 'click':
        center = event['position']
        if event['modifiers'].get('shift'):
            mode = 'add'
        elif event['modifiers'].get('ctrl'):
            mode = 'remove'
        else:
            return brush_radius # No action without modifiers

        update_lock_state(points, center, brush_radius, mode)

    return brush_radius

def draw(p):
    # Standard graphics API call to render point p [G]
    pass

def render_locked_data(points):
    """
    Renders only locked points.
    """
    for p in points:
        if p.locked:
            draw(p)
```

**Parameters:**
*   **Brush Size ($s$):** Adjustable via mouse wheel [S1].
*   **Modifiers:** `Shift` for add, `Control` for remove [S1].

**Edge Cases and Pitfalls:**
*   **Inversion Scope:** Double-clicking inverts the lock set for *all* points in the view, not just those under the brush [S1].
*   **Visibility Logic:** Unlocked points are completely invisible, which may hide context if the user forgets the lock state [S1].
## Subtopics

### Filtering Brush
A variant that removes uninteresting data points or reduces clutter, combined with locking to selectively affect only locked or unlocked points [S1]. In remove mode, only locked points are affected by the filtering brush [S1]. In add mode, only unlocked points are affected [S1]. It uses the same interaction model: `Ctrl` + Left Click to remove, `Shift` + Left Click to add back, and mouse wheel to adjust size [S1].

## Operating characteristics
The Lock Tool provides immediate visual feedback by toggling visibility, allowing for rapid isolation of features [S1]. It is best used when exploring complex datasets with noise, such as medical volumes, to isolate structures like the skull from surrounding tissue [S1].
## Background
The method was introduced for interactive exploration and selection in volumetric datasets [S1]. It facilitates the exploration of structures like the human head by hiding uninteresting noise and protecting specific data subsets from modification by brush or dig tools [S1].
## Sources
[S1] Color Tunneling: Interactive Exploration and Selection in Volumetric Datasets, https://doi.org/10.1109/pacificvis.2014.61, fetched 2026-10-26
