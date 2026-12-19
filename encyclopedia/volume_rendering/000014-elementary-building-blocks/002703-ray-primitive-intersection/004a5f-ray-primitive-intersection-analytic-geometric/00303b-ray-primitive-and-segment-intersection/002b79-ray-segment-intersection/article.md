# Ray-Segment Intersection

Also called: 2D Ray-Segment Intersection, 2D cross-product intersection, Cramer's-rule ray-segment intersection, Ray vs. Line-Segment Intersection, rayTrace

## Overview
Computes the intersection between a 2D ray (origin $O$, direction $D$) and a line segment (endpoints $A, B$), returning the intersection point and validity parameters $t$ and $s$ [S1, S2, unofficial]. It is distinguished from [Linear Edge Intersection](868-linear-edge-intersection.md) by its explicit handling of the ray's forward direction constraint and the segment's bounded domain via Cramer's rule, rather than solving for infinite lines [S1, S2, unofficial].

## How it works
**Inputs and Outputs:**
- Ray origin: $O = (ox, oy)$ [S1, unofficial]
- Ray direction: $D = (dx, dy)$ (normalized or unnormalized) [G]
- Segment endpoints: $A = (ax, ay)$, $B = (bx, by)$ [S1, unofficial]
- Intersection point: $P = (x, y)$
- Ray parameter: $t$
- Segment parameter: $s$
- Validity flag: `valid` (boolean) [S1, unofficial]

**Data Structures:**
- No complex structures; returns a tuple or object containing $t, s, x, y, valid$ [S1, unofficial].

**Numbered Steps:**
1. Compute segment vector: $S = B - A = (sx, sy) = (bx - ax, by - ay)$ [S1, S2, unofficial].
2. Compute denominator: $denom = D \times S = dx \cdot sy - dy \cdot sx$ [S1, S2, unofficial].
3. Check for parallelism: If $|denom| < \epsilon$ (where $\epsilon = 10^{-9}$), return null/invalid [S1, unofficial].
4. Compute ray parameter $t$ and segment parameter $s$ using the formulas below.
5. Check validity: $t \ge 0$ (intersection is in forward ray direction) and $0 \le s \le 1$ (intersection lies within segment bounds) [S1, unofficial].
6. Compute intersection point coordinates using $t$ [S1, unofficial].

**Formulas:**
$$ t = \frac{(ax - ox) \cdot sy - (ay - oy) \cdot sx}{denom} $$
$$ s = \frac{(ax - ox) \cdot dy - (ay - oy) \cdot dx}{denom} $$
$$ x = ox + dx \cdot t $$
$$ y = oy + dy \cdot t $$
All symbols are defined in the inputs and steps above [S1, unofficial].

**Parameters:**
- $\epsilon = 10^{-9}$ for parallelism check [S1, unofficial].

**Edge Cases and Pitfalls:**
- Parallel rays/segments: Handled by denominator threshold [S1, unofficial].
- Intersection behind ray start: Handled by $t \ge 0$ check [S1, unofficial].
- Intersection outside segment bounds: Handled by $0 \le s \le 1$ check [S1, unofficial].
- Precision issues may arise with very small or large coordinates if $\epsilon$ is not adjusted [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ray_segment_intersect(ox, oy, dx, dy, ax, ay, bx, by):
    # 1. Segment vector
    sx = bx - ax
    sy = by - ay
    
    # 2. Denominator (2D cross product of D and S)
    denom = dx * sy - dy * sx
    
    # 3. Parallel check
    if abs(denom) < 1e-9:
        return None
        
    # 4. Ray parameter t
    t = ((ax - ox) * sy - (ay - oy) * sx) / denom
    
    # 5. Segment parameter s
    s = ((ax - ox) * dy - (ay - oy) * dx) / denom
    
    # 6. Validity check
    if t >= 0 and 0 <= s <= 1:
        # 7. Intersection point
        x = ox + dx * t
        y = oy + dy * t
        return {'t': t, 's': s, 'x': x, 'y': y, 'valid': True}
    else:
        return None
```

## Operating characteristics
- **Time Complexity:** $O(1)$ constant time operations [G].
- **Memory Complexity:** $O(1)$ space [G].
- **Strengths:** Simple, robust for 2D, handles bounded segments and forward rays explicitly [G].
- **Limitations:** Only applicable in 2D [G].
- **When to use:** 2D raycasting, collision detection with walls/edges [G].
- **When not to use:** 3D scenes, infinite lines, or when performance is critical and many intersections are expected (consider spatial partitioning) [G].

## Background
Not given in the sources.

## Sources
[S1] mithraskuipers/InteractiveLearning-Raycasting, https://github.com/mithraskuipers/InteractiveLearning-Raycasting, fetched 2026-10-24 (unofficial)
[S2] Hunternif/VoxelArchitecture, https://github.com/Hunternif/VoxelArchitecture, fetched 2026-10-27 (unofficial)
