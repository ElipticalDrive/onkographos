# RemoveInstancesOp

Also called: Instance Deletion with Undo, Ordered Instance Removal

## Overview
`RemoveInstancesOp` is an interaction primitive that removes selected Gaussian instances from the live rendering list while preserving their underlying data to enable strict Last-In-First-Out (LIFO) undo operations [S1, unofficial]. It differs from standard undo mechanisms by enforcing a rigid edit history where older operations cannot be undone until the current operation is reversed, ensuring that selection ranges remain meaningful for subsequent actions [S1, unofficial].

## How it works
The method operates on a list of Gaussian splats, managing their active state and history [S1, unofficial].

**Inputs and Outputs:**
*   **Input:** A list of instances with associated state flags (specifically `State.selected` and `State.locked`), and a selection range definition [S1, unofficial].
*   **Output:** The modified instance list (with selected instances removed from the active set) and a history stack entry containing the removed instances for undo [S1, unofficial].

**Data Structures:**
*   `instances`: A dynamic list or array of Gaussian splats [S1, unofficial].
*   `flags`: An array parallel to `instances`, where `flags[i]` indicates the state of instance `i` [S1, unofficial].
*   `removed`: A temporary storage buffer holding the instances removed in the current operation [S1, unofficial].
*   `ranges`: A data structure defining the contiguous or scattered indices of selected instances [S1, unofficial].

**Steps:**
1.  **Compute Selection Ranges:** Iterate through the instance list to identify indices where the selection predicate is true [S1, unofficial].
    *   Predicate: `flags[i] === State.selected` [S1, unofficial].
    *   Constraint: Exclude instances where `flags[i] === State.locked` [S1, unofficial]. Locked instances are immune to removal [S1, unofficial].
2.  **Execute Removal:**
    *   Call the removal routine on the instance container: `this.splat.instances.remove(this.ranges)` [S1, unofficial].
    *   Store the removed instances in the undo buffer: `this.removed` [S1, unofficial].
    *   Update the rendering state: `updateState()` [S1, unofficial].
3.  **Undo Operation:**
    *   Restore instances: Call `this.splat.instances.insert(this.removed)` [S1, unofficial].
    *   Clear the undo buffer: `this.removed` is cleared [S1, unofficial].
    *   Update the rendering state: `updateState()` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class State:
    selected = 1
    locked = 2

class RemoveInstancesOp:
    def __init__(self, instances, flags):
        self.instances = instances
        self.flags = flags
        self.removed = []

    def execute(self):
        # 1. Compute selection ranges using predicate flags[i] === State.selected
        selected_indices = [i for i in range(len(self.instances))
                            if self.flags[i] == State.selected and self.flags[i] != State.locked]

        # Convert indices to contiguous ranges
        ranges = []
        if selected_indices:
            start = selected_indices[0]
            end = selected_indices[0]
            for idx in selected_indices[1:]:
                if idx == end + 1:
                    end = idx
                else:
                    ranges.append((start, end))
                    start = idx
                    end = idx
            ranges.append((start, end))

        # 2. Execute removal: remove instances at computed ranges
        self.removed = []
        for start, end in reversed(ranges):
            for i in range(start, end + 1):
                self.removed.append(self.instances.pop(i))

        # 3. Update rendering state
        self.update_state()

    def undo(self):
        # 4. Undo operation: insert removed instances back
        for inst in reversed(self.removed):
            self.instances.insert(0, inst)

        # Clear the undo buffer
        self.removed = []

        # Update rendering state
        self.update_state()

    def update_state(self):
        # Rebuild acceleration structures or refresh view
        pass
```

**Parameters:**
*   `State.selected`: Boolean flag indicating user selection [S1, unofficial].
*   `State.locked`: Boolean flag preventing modification [S1, unofficial].
*   Typical values: Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Locked Instances:** Instances marked as locked must be excluded from the removal range even if selected [S1, unofficial].
*   **LIFO Enforcement:** The method strictly enforces LIFO order [S1, unofficial]. Older operations remain blocked from undoing until the current operation is undone [S1, unofficial].

## Subtopics

### Object Removal without Bounding Boxes
In scenarios where instances do not have explicit bounding boxes, object removal is accomplished by reducing the density of points associated with the target instance to zero [S2]. This approach avoids the need for geometric bounding volume calculations, relying instead on attribute manipulation to effectively hide or remove the instance from the rendered scene [S2].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of selected instances for range computation [G]. Removal and insertion complexity depends on the underlying data structure of `splat.instances` (e.g., $O(N)$ for array-based lists, $O(1)$ for linked lists with pointers) [G].
*   **Memory Complexity:** $O(K)$ where $K$ is the number of removed instances, stored in `this.removed` for undo [G].
*   **Strengths:** Strict LIFO undo history ensures predictable interaction behavior; locked instance protection prevents accidental data loss [S1, unofficial].
*   **Limitations:** Relies on a specific state flag system; undo history is strictly linear and cannot branch [S1, unofficial].
*   **When to use:** Interactive editing of Gaussian splat scenes where undo/redo fidelity is critical [S1, unofficial].
*   **When not to use:** When non-LIFO undo is required or when instances lack a selectable state flag [S1, unofficial].

## Background
The method originates from interactive Gaussian splatting editing workflows [S1, unofficial]. It addresses the need for robust scene editing where users frequently need to remove specific instances while maintaining the ability to reverse mistakes [S1, unofficial]. The strict LIFO undo mechanism was designed to prevent the ambiguity that can arise when multiple overlapping selection operations are undone out of order [S1, unofficial].

## Sources
[S1] playcanvas/supersplat, https://github.com/playcanvas/supersplat, fetched 2026-10-27 (unofficial)
[S2] Semantically-aware Neural Radiance Fields for Visual Scene Understanding: A Comprehensive Review, https://link.springer.com/article/10.1007/s11263-025-02663-5, fetched 2026-10-27
