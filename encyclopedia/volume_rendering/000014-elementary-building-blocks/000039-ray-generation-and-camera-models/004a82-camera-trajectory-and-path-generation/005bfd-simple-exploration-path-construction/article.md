# Simple Exploration Path Construction
Also called: Inspection Walkthrough Path Construction
## Overview
An algorithm for generating an inspection walkthrough path for complex volume models, ensuring all representative views (keypoints) are visited [S1]. It constructs a minimal length path on a bounding sphere of the object or region of interest [S1]. It sets itself apart from siblings like [B-Spline Camera Path Interpolation](11453-b-spline-camera-path-interpolation.md) by using an exhaustive search for the shortest path through a small set of discrete candidates rather than continuous curve fitting [S1]. It differs from [Improved Exploration Path Construction](#improved-exploration-path-construction) by not deviating from the shortest path to maximize local information [S1].
## How it works
**Inputs and Outputs:**
- Input: A set of $N$ representative viewpoints (keypoints) on a bounding sphere, typically $N \in \{3, 4\}$ [S1].
- Input: The viewpoint with the highest entropy, denoted $B_0$ [S1].
- Output: An ordered sequence of camera positions on the bounding sphere that visits all keypoints [S1].

**Data Structures:**
- `keypoints`: A list of $N$ 3D positions on the bounding sphere [S1].
- `best_view`: The 3D position of $B_0$ within `keypoints` [S1].
- `path`: An ordered list of 3D positions representing the camera trajectory [S1].

**Steps:**
1. **Identify Key Points:** Use the important viewpoints selected in the previous section as key points [S1]. Let the set of key points be $K = \{k_1, k_2, ..., k_N\}$ [S1].
2. **Identify Best View:** Determine the viewpoint with the highest entropy, $B_0$, from $K$ [S1].
3. **Enforce Constraint:** Ensure $B_0$ is visited in the second position of the path [S1]. This allows the camera to visit the surroundings of $B_0$, which are intuitively more informative [S1].
4. **Compute Minimal Path:** Compute the minimal length path that passes through all representative views in $K$, subject to the constraint that $B_0$ is second [S1].
5. **Exhaustive Search:** Since there are only three to four candidates ($N \le 4$), an exhaustive search of all permutations of the remaining $N-1$ viewpoints is performed to find the shortest path [S1].
6. **Construct Path:** The resulting sequence of positions forms the simple exploration path [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import itertools
import math

def distance(p1, p2):
    return math.sqrt(sum((a-b)**2 for a, b in zip(p1, p2)))

def simple_exploration_path(keypoints, best_view):
    """Generates a simple exploration path visiting all keypoints.
    The best_view (highest entropy) must be visited second."""
    remaining = [k for k in keypoints if k != best_view]
    n = len(remaining)
    best_length = float('inf')
    best_path = None
    
    for perm in itertools.permutations(remaining):
        # Path structure: [first_remaining, best_view, rest_remaining]
        current_path = [perm[0], best_view] + list(perm[1:])
        current_length = sum(distance(current_path[i], current_path[i+1]) for i in range(n))
        if current_length < best_length:
            best_length = current_length
            best_path = current_path
    return best_path
```

**Parameters:**
- Number of candidate viewpoints: Typically three to four [S1].

**Edge Cases and Pitfalls:**
- If $N < 2$, the constraint "best view in second place" is undefined; the sources assume $N \ge 3$ based on the typical candidate count [S1].
- The sources do not specify the exact distance metric, but since positions lie on a bounding sphere, arc length or angular distance should be used for path length calculation [G].
- The algorithm assumes the bounding sphere is already defined and the keypoints lie on it [S1].

## Subtopics

### Improved Exploration Path Construction
An improvement to the simple path where the camera deviates from the short path to maximize information gathered, evaluated by entropy [S1]. For each step, it analyzes the entropy of three candidate positions placed toward the destination point, separated by $\pm 4$ to $6$ degrees [S1]. It chooses the candidate with the highest entropy [S1]. The allowed total deviation is limited and reduced as the camera gets closer to the next key point to ensure all keypoints are visited [S1]. The speed of the camera is reduced when visiting points nearby the best view ($B_0$) because they show a higher amount of valuable information [S1]. This approach gathers a higher amount of details than the simple method [S1]. Time depends on the number of steps produced, as it requires the evaluation of entropy at each step [S1].

## Operating characteristics
- **Time Complexity:** The simple path calculation time is negligible due to the exhaustive search over a small number of candidates ($N \le 4$) [S1].
- **Memory Complexity:** Not given in the sources.
- **Measured Performance:** The simple path is described as having "fast response" and "ease of use" [S1].
- **Strengths:** Provides a global vision of complex models by visiting all representative views; fast computation; no parameter definition required [S1].
- **Limitations:** Does not actively maximize information gain along the path (unlike the improved variant); relies on pre-selected representative views [S1].
- **When to use:** When a quick, comprehensive inspection of a volume model is needed without the computational cost of entropy evaluation at every step [S1].
- **When not to use:** When maximizing local detail and information gain is critical, in which case the Improved Exploration Path Construction should be used [S1].

## Background
Originated in the context of medical volume visualization, specifically for radiologists inspecting complex anatomical structures like kidneys and thorax [S1]. The method was proposed to address the insufficiency of a static set of views for providing a global vision of complex models [S1]. It is designed to be easily incorporated into daily work by radiologists with null cost [S1]. The technique is applicable to other rendering metaphors beyond medical imaging [S1].

## Sources
[S1] Representative Views and Paths for Volume Models, https://doi.org/10.1007/978-3-540-85412-8_10, fetched 2026-10-26
