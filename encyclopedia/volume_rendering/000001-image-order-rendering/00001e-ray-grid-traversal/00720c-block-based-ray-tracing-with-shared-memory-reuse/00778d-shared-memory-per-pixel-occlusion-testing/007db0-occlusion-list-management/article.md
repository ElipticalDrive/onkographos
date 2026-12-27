# Occlusion List Management

Also called: OccList, OcclusionRec

## Overview
Occlusion List Management is a data structure and algorithm used to track visible and occluded horizontal screen intervals (columns) to determine which faces can be rendered without overwriting previously drawn closer faces [S1, unofficial]. It solves the depth-sorting problem in image-order rendering by maintaining a sorted list of non-overlapping intervals, allowing the renderer to clip new faces against existing occlusions efficiently [S1, unofficial]. It sets itself apart from sibling methods by using a dynamic linked list of boundary records rather than a fixed-size array or z-buffer [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A face interval $[left, rght]$ representing horizontal screen columns [S1, unofficial].
- Output: A boolean indicating if a valid unoccluded range exists, and the clipped interval $[nClipLeft, nClipRght]$ [S1, unofficial].

**Data Structures:**
The core structure is `OcclusionRec`, stored in a `std::list<OcclusionRec>` named `occList` [S1, unofficial].
- `OcclusionRec` struct:
  - `left` (int): The left boundary of the interval [S1, unofficial].
  - `rght` (int): The right boundary of the interval [S1, unofficial].
- `occList` layout:
  - The list maintains sorted intervals [S1, unofficial].
  - It is initialized with two sentinel elements: `{INT_MIN, -1}` and `{ScreenWidth(), INT_MAX}` [S1, unofficial].
  - This ensures at least two elements exist and prevents processing ranges beyond screen boundaries [S1, unofficial].

**Algorithm Steps:**
1. **Precondition Check:** Verify `occList` has at least 2 elements, `front.left == INT_MIN`, and `back.rght == INT_MAX` [S1, unofficial]. Violations trigger error messages [S1, unofficial].
2. **Search for Insertion Point:** Initialize `iterLeft` to the first element and `iterRght` to the second [G]. Iterate forward through the list: if `rec.left < iterRght.rght`, an insertion point exists (`bFound = true`) and break; otherwise advance both iterators [G].
3. **Check for Full Occlusion:** If `bFound` is false, the face is fully occluded [S1, unofficial]. Set clip values to -1 and return false [S1, unofficial].
4. **Determine Left Clip:** If there is no overlap with the left neighbor, set `nClipLeft = rec.left` [S1, unofficial].
5. **Determine Right Clip:** If `iterLeft.rght + 1 >= iterRght.left`, set `nClipRght = iterRght.left - 1` [S1, unofficial]. Otherwise, set `nClipRght = rec.rght` [S1, unofficial].
6. **Return Result:** If `nClipLeft < nClipRght`, insert the new `OcclusionRec` between `iterLeft` and `iterRght` and return true [S1, unofficial]. Otherwise return false [S1, unofficial].
7. **Termination Check:** If `SizeOccList(occList)` drops to 1, the screen is totally occluded and processing can stop [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
INT_MIN = -2147483648
INT_MAX = 2147483647

class OcclusionRec:
    def __init__(self, left, rght):
        self.left = left
        self.rght = rght

def InsertOccList(occList, rec):
    # Precondition checks
    if len(occList) < 2:
        raise ValueError("List must have at least 2 elements")
    if occList[0].left != INT_MIN:
        raise ValueError("Front left must be INT_MIN")
    if occList[-1].rght != INT_MAX:
        raise ValueError("Back rght must be INT_MAX")

    iterLeft = occList[0]
    iterRght = occList[1]
    bFound = False

    # Search for insertion point
    for i in range(1, len(occList) - 1):
        if rec.left < iterRght.rght:
            bFound = True
            break
        iterLeft = iterRght
        iterRght = occList[i + 1]

    # Handle case where insertion point is after the last real record
    if not bFound and rec.left < iterRght.rght:
        bFound = True

    # Check for full occlusion
    if not bFound:
        return False, -1, -1

    # Determine left clipping value
    nClipLeft = rec.left

    # Determine right clipping value
    if iterLeft.rght + 1 >= iterRght.left:
        nClipRght = iterRght.left - 1
    else:
        nClipRght = rec.rght

    # Return result
    if nClipLeft < nClipRght:
        occList.insert(occList.index(iterRght), rec)
        return True, nClipLeft, nClipRght
    else:
        return False, -1, -1

def SizeOccList(occList):
    return len(occList)
```

**Edge Cases and Pitfalls:**
- **Total Occlusion:** If the list size drops to 1, the screen is totally occluded and processing can stop [S1, unofficial].
- **Boundary Violations:** If `front.left != INT_MIN` or `back.rght != INT_MAX`, the algorithm fails [S1, unofficial].
- **Precision:** Integers are used for screen columns, avoiding floating-point precision issues for interval boundaries [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1, unofficial].
- **Memory Complexity:** Not given in the sources [S1, unofficial].
- **Measured Performance:** Not given in the sources [S1, unofficial].
- **Scaling:** Not given in the sources [S1, unofficial].
- **Strengths and Limitations:** Not given in the sources [S1, unofficial].
- **When to Use:** Not given in the sources [S1, unofficial].
- **When Not to Use:** Not given in the sources [S1, unofficial].

## Background
- **Origin:** Not given in the sources [S1, unofficial].
- **History and Development:** Not given in the sources [S1, unofficial].
- **Usage:** Not given in the sources [S1, unofficial].

## Sources
[S1] Joseph21-6147/Raycaster-with-occlusion-list-and-quad-rendering, https://github.com/Joseph21-6147/Raycaster-with-occlusion-list-and-quad-rendering, fetched 2026-11-04 (unofficial)
