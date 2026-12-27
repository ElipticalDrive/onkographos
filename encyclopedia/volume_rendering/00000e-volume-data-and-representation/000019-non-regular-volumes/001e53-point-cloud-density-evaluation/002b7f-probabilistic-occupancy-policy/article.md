# Probabilistic Occupancy Policy

Also called: Intensity-based Occupancy Thresholding, Signed Intensity Occupancy Policy

## Overview
The Probabilistic Occupancy Policy converts point cloud intensity values into discrete occupancy states (FREE, OCCUPIED, UNKNOWN) based on proximity to ideal binary values (0.0 and 1.0) within a defined tolerance range [S1, unofficial]. It distinguishes itself from sibling methods like Signed Intensity Occupancy Policy by using a symmetric tolerance band around 0 and 1 rather than a sign-based threshold relative to zero [S1, unofficial].

## How it works
**Inputs and Outputs**
- Input: A point $p$ from a point cloud, expected to contain a field named `intensity` of type float [S1, unofficial].
- Output: An `OccupancyStatus` enum value [S1, unofficial].

**Data Structures**
The method uses a simple enumeration for status [S1, unofficial]:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```cpp
enum OccupancyStatus { FREE = 0, OCCUPIED = 1, UNKNOWN = 2 };
```
The point structure $p$ must support field access via `p.intensity` [S1, unofficial]. If the field is absent, the method returns `UNKNOWN` [S1, unofficial].

**Parameters**
- `TOLLERANCE`: A static constant float with value $0.2$, used as the tolerance threshold for determining if an intensity value is close to 0 or 1 [S1, unofficial].

**Algorithm**
1. Check if the point $p$ possesses an `intensity` field. If not, return `UNKNOWN` [S1, unofficial].
2. Let $v$ be the value of $p.intensity$.
3. If $|v| < \text{TOLLERANCE}$, return `FREE` [S1, unofficial].
4. If $v > 1.0 - \text{TOLLERANCE}$, return `OCCUPIED` [S1, unofficial].
5. Otherwise, return `UNKNOWN` [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def get_occupancy_status(p):
    """
    Determines occupancy status based on intensity field.
    Args:
        p: Point object with an 'intensity' attribute.
    Returns:
        int: 0 for FREE, 1 for OCCUPIED, 2 for UNKNOWN.
    """
    if not hasattr(p, 'intensity'):
        return 2  # UNKNOWN
    
    v = p.intensity
    TOLLERANCE = 0.2
    
    if abs(v) < TOLLERANCE:
        return 0  # FREE
    
    if v > (1.0 - TOLLERANCE):
        return 1  # OCCUPIED
    
    return 2  # UNKNOWN
```

**Edge Cases and Pitfalls**
- **Missing Field**: If the point cloud does not contain an `intensity` field, the policy defaults to `UNKNOWN` [S1, unofficial].
- **Tolerance Band Width**: The tolerance value of $0.2$ creates a wide "unknown" band between $0.2$ and $0.8$, meaning intensity values in this range are classified as `UNKNOWN` rather than free or occupied [S1, unofficial].

## Subtopics

### [Initial Occupancy Estimation](20837-initial-occupancy-estimation.md)
Converts sparse SfM point clouds into a discrete voxel grid occupancy map. It relies on simple density thresholds of raw SfM points rather than learned priors or complex probabilistic aggregation.

## Operating characteristics
- **Time Complexity**: Not given in the sources [S1, unofficial].
- **Memory Complexity**: Not given in the sources [S1, unofficial].
- **Strengths and Limitations**: Not given in the sources [S1, unofficial].
- **When to Use / When Not to Use**: Not given in the sources [S1, unofficial].

## Background
The Probabilistic Occupancy Policy originates from the `basic_next_best_view` ROS package by RMonica [S1, unofficial]. The implementation is found in the `ray_tracer.h` header file of the repository [S1, unofficial].

## Sources
[S1] RMonica/basic_next_best_view, https://github.com/RMonica/basic_next_best_view, fetched 2026-10-24 (unofficial)
