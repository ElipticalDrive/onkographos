# Auto Max Depth Calculation
## Overview
Calculates the maximum octree depth for 3D Tiles tiling based on the input splat count and a target splat density per leaf node [S1, unofficial].
## How it works
**Inputs:**
- $N$: The total input splat count (integer) [S1, unofficial].
- $r$: The sampling rate per level (float, $0 < r < 1.0$) [S1, unofficial].
- `AUTO_MAX_DEPTH_TARGET_SPLATS`: The target number of splats per leaf tile (integer, default 160000) [S1, unofficial].

**Outputs:**
- $d$: The calculated maximum octree depth (integer) [S1, unofficial].

**Data Structures:**
None. The method uses scalar values.

**Steps:**
1. Validate inputs. If $N$ is not finite or $N \le 160000$, return 0 [S1, unofficial].
2. If $r$ is not finite or $r \ge 1.0$, return 0 [S1, unofficial].
3. Compute the raw depth using the formula: $d_{raw} = \frac{\log(160000 / N)}{\log(r)}$ [S1, unofficial].
4. If $d_{raw}$ is not finite or $d_{raw} \le 0.0$, return 0 [S1, unofficial].
5. Return $\lceil d_{raw} \rceil$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def calculate_auto_max_depth(splat_count: int, sampling_rate_per_level: float) -> int:
    TARGET_SPLATS = 160000  # AUTO_MAX_DEPTH_TARGET_SPLATS [S1, unofficial]
    
    if not math.isfinite(splat_count) or splat_count <= TARGET_SPLATS:
        return 0  # Step 1 [S1, unofficial]
    if not math.isfinite(sampling_rate_per_level) or sampling_rate_per_level >= 1.0:
        return 0  # Step 2 [S1, unofficial]
        
    numerator = math.log(TARGET_SPLATS / splat_count)
    denominator = math.log(sampling_rate_per_level)
    raw_depth = numerator / denominator
    
    if not math.isfinite(raw_depth) or raw_depth <= 0.0:
        return 0  # Step 3 [S1, unofficial]
        
    return math.ceil(raw_depth)  # Step 4 [S1, unofficial]
```

**Parameters:**
- `AUTO_MAX_DEPTH_TARGET_SPLATS`: Default value is 160000 [S1, unofficial].

**Edge Cases and Pitfalls:**
The validation $N \le 160000$ returns 0 for small splat counts, restricting the formula to $N > 160000$ [S1, unofficial]. For $N > 160000$, $160000/N < 1$ yields a negative numerator, which divided by the negative $\log(r)$ (since $r < 1.0$) produces a positive $d_{raw}$ [G]. As $N \to \infty$, $d_{raw} \to \infty$, handled by the finiteness check [G]. As $r \to 1.0^-$, $\log(r) \to 0^-$, increasing $d_{raw}$; the check $r \ge 1.0$ prevents division by zero or positive logs [S1, unofficial].
## Subtopics

### Node Content Target Resolution
Calculates the target splat count for a specific node based on its depth and the global splat count [S1, unofficial].
1. Check for override: if `node.contentTargetOverride` is finite and $> 0$, return `normalizeSplatTargetCount(node.contentTargetOverride, inputSplatCount)` [S1, unofficial].
2. Calculate sampling divisor: `const divisor = samplingDivisorForDepth(depth, lodMaxDepth, samplingRatePerLevel)` [S1, unofficial].
3. Calculate raw target: `const targetRaw = Math.max(1, Math.min(splatCount, Math.ceil(splatCount / divisor)))` [S1, unofficial].
4. Constrain target: return `constrainTargetSplatCount(targetRaw, inputSplatCount, occupiedChildCount)` [S1, unofficial].
This variant computes per-node resolution targets rather than a global maximum depth [S1, unofficial]. The helper functions `normalizeSplatTargetCount`, `samplingDivisorForDepth`, and `constrainTargetSplatCount` are implementation-specific and not detailed in the sources [G].

## Operating characteristics
Time complexity: $O(1)$ [G]. Memory complexity: $O(1)$ [G]. Strengths: Simple deterministic calculation preventing excessive tree depth for large datasets [G]. Limitations: Only applies when $N > 160000$; does not account for spatial distribution, only count [S1, unofficial]. When to use: Not given in the sources.
## Background
Origin and history: Not given in the sources. Application: Part of the tiling logic for converting 3D Gaussian Splatting data into the 3D Tiles format, specifically handling hierarchical tiling refinement [S1, unofficial].
## Sources
[S1] lzy-0618/3DGS-PLY-3DTiles-Converter, https://github.com/lzy-0618/3DGS-PLY-3DTiles-Converter, fetched 2026-10-27 (unofficial)
