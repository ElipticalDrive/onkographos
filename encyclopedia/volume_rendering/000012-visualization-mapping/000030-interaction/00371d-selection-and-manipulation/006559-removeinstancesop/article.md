# RemoveInstancesOp

Also called: Instance Deletion with Undo, Ordered Instance Removal

## Overview
`RemoveInstancesOp` removes selected Gaussian instances from the live list while preserving their data for strict LIFO undo operations [S1, unofficial]. It differs from standard undo by strictly enforcing LIFO edit history: nothing older is undone until the current operation has been, keeping ranges meaningful for older ops [S1, unofficial].

## How it works
The method operates on an instance list, a parallel state flags array, and a selection range definition [S1, unofficial]. It outputs the modified instance list and a stored buffer of removed instances for undo [S1, unofficial].

**Data Structures:**
* `instances`: The live list of Gaussian instances [S1, unofficial].
* `flags`: An array parallel to `instances`, where `flags[i]` holds the state of instance `i` [S1, unofficial].
* `removed`: A temporary buffer storing instances removed in the current operation [S1, unofficial].
* `ranges`: A collection of index ranges defining the selected instances [S1, unofficial].

**Steps:**
1. Compute selection ranges using predicate `flags[i] === State.selected` [S1, unofficial].
2. Exclude instances that are both selected and locked, ensuring locked gaussians survive deletion [S1, unofficial].
3. Execute: call `this.splat.instances.remove(this.ranges)`, store result in `this.removed`, call `updateState()` [S1, unofficial].
4. Undo: call `this.splat.instances.insert(this.removed)`, clear `this.removed`, call `updateState()` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class State:
    selected = 1
    locked = 2

class RemoveInstancesOp:
    def __init__(self, splat, flags):
        self.splat = splat
        self.flags = flags
        self.removed = []

    def execute(self):
        # 1. Compute selection ranges using predicate flags[i] === State.selected
        selected_indices = [i for i in range(len(self.flags))
                            if self.flags[i] == State.selected and self.flags[i] != State.locked]

        # Convert indices to contiguous ranges (start, end)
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

        # 2. Execute removal: call this.splat.instances.remove(this.ranges)
        self.removed = self.splat.instances.remove(ranges)

        # 3. Call updateState()
        self.updateState()

    def undo(self):
        # 4. Undo: call this.splat.instances.insert(this.removed)
        self.splat.instances.insert(self.removed)

        # 5. Clear this.removed
        self.removed = []

        # 6. Call updateState()
        self.updateState()

    def updateState(self):
        # Refresh view or rebuild acceleration structures
        pass
```

**Parameters:**
* `State.selected` and `State.locked`: Constants defining the selection and lock states used in the predicate [S1, unofficial].
* Typical values: Not given in the sources.

**Edge Cases and Pitfalls:**
* Locked instances must be excluded from the removal range even if selected [S1, unofficial].
* The strict LIFO enforcement blocks older operations from undoing until the current operation is undone [S1, unofficial].

## Subtopics

### Object Removal without Bounding Boxes
In scenarios without bounding boxes, object removal is accomplished by reducing the density of points associated with the target instance to zero [S2].

## Operating characteristics
* Time complexity: Not given in the sources.
* Memory complexity: $O(K)$ where $K$ is the number of removed instances stored in `this.removed` [G].
* Strengths: Strict LIFO undo history ensures predictable interaction behavior; locked instance protection prevents accidental data loss [S1, unofficial].
* Limitations: Relies on a specific state flag system; undo history is strictly linear and cannot branch [S1, unofficial].
* When to use: Not given in the sources.
* When not to use: Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] playcanvas/supersplat, https://github.com/playcanvas/supersplat, fetched 2026-10-27 (unofficial)
[S2] Semantically-aware Neural Radiance Fields for Visual Scene Understanding: A Comprehensive Review, https://link.springer.com/article/10.1007/s11263-025-02663-5, fetched 2026-10-27
