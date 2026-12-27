# Rounding Modification


## Overview
Rounding modification alters a signed distance field (SDF) by subtracting a scalar thickness value from the raw distance, effectively creating a rounded shell or solid with a specific wall thickness [S1, unofficial]. It solves the problem of generating shapes with uniform boundary layers or hollow interiors from any base primitive [S1, unofficial]. Unlike [SDF Domain Manipulation Operators](1730-sdf-domain-manipulation-operators.md) which transform space, this method modifies the scalar output directly [S1, unofficial].

## How it works
**Inputs:**
- `shape_dist`: The raw signed distance value of the base primitive at point `p`.
- `thickness`: A non-negative scalar representing the desired modification depth.

**Outputs:**
- `rounded_dist`: The modified distance value.

**Data Structures:**
- None required; scalar arithmetic.

**Steps:**
1. Subtract `thickness` from `shape_dist`.
   $$ \text{rounded\_dist} = \text{shape\_dist} - \text{thickness} $$
2. For hollow shapes, take the absolute value of the raw distance before subtraction.
   $$ \text{hollow\_dist} = |\text{shape\_dist}| - \text{thickness} $$

**Parameters:**
- `thickness`: Typical values depend on the scale of the primitive. Must be positive for rounding [S1, unofficial].

**Pitfalls:**
- **Size Expansion:** Subtracting thickness from the distance makes the shape larger (the zero-level set moves outward) [S1, unofficial]. The base primitive's dimensions must be reduced by `thickness` prior to evaluation to maintain the intended overall size [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def round_sdf(shape_dist: float, thickness: float) -> float:
    """Rounds a signed distance field by subtracting thickness."""
    return shape_dist - thickness

def hollow_sdf(shape_dist: float, thickness: float) -> float:
    """Creates a hollow shell from a signed distance field."""
    return abs(shape_dist) - thickness
```

## Subtopics

### RoundConeField
An exact signed distance field for a round cone, defined as the convex hull of two spheres [S2, unofficial]. It uses Quilez's region classification for evaluation [S2, unofficial]. Gradients point along the direction to the nearest feature [S2, unofficial]. Evaluation is performed in `f64` and rounded once to `f32` to ensure values are independent of batching [S2, unofficial]. Intervals are widened outward by an explicit `f64` margin scaled by the side region's conditioning as the cone nears containment [S2, unofficial]. If one contained sphere degenerates to the larger one, the field handles this case [S2, unofficial]. Interval calculation relies on convexity and the 1-Lipschitz bound: the maximum is at a box corner, and the minimum is at least the center value less the half diagonal, or the segment-box distance less the larger radius [S2, unofficial].

## Operating characteristics
- **Time Complexity:** $O(1)$ per evaluation [G].
- **Memory Complexity:** $O(1)$ [G].
- **Strengths:** Simple to implement; works with any SDF primitive [S1, unofficial].
- **Limitations:** Requires manual pre-scaling of the base primitive to compensate for size expansion [S1, unofficial].
- **Measured performance, scaling, and usage boundaries:** Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] Signed Distance Fields - by Xor - GM Shaders, https://mini.gmshaders.com/p/sdf, fetched 2026-10-27 (unofficial)
[S2] Add capsule and round-cone fields with an N-ary smooth union, https://github.com/forest-rs/exedra/pull/95, fetched 2026-11-03 (unofficial)
