# Ray Marching Inside Coarse Element

Also called: Fine-grained ray marching within a single coarse tetrahedral element

## Overview
This method performs fine-grained volume rendering within a single coarse tetrahedral element, handling nested refinement levels via traversal and sampling data at each step [S1, unofficial]. It serves as the inner loop of [Two-level Nested Ray Marching](1045-two-level-nested-ray-marching.md), where the outer loop manages coarse mesh traversal and this method manages the detailed sampling inside the intersected coarse element [S1, unofficial]. It differs from [AMR Volume Ray-Casting](4032-amr-volume-ray-casting.md) by explicitly structuring the refinement traversal within the context of a fixed coarse tetrahedral boundary and using a constant adjustable step size for the inner march [S1, unofficial].

## How it works
**Inputs:**
*   `ray`: Ray structure with `org` (origin), `dir` (direction), and `t` (current distance along ray) [S1, unofficial].
*   `color`: Accumulated color (initially 0) [S1, unofficial].
*   `alpha`: Accumulated opacity (initially 0) [S1, unofficial].
*   `tMax`: Exit distance of the coarse element (upper bound for the inner loop) [S1, unofficial].
*   `coarseTetID`: Identifier of the current coarse tetrahedron [S1, unofficial].
*   `stepSize`: Constant step size for the ray march [S1, unofficial].
*   `tf`: Transfer function object with methods `inRange(scalar)` and `getColor(scalar)` [S1, unofficial].
*   `childCounts`: Data structure used to traverse the refinement tree [S1, unofficial].
*   `tf.opacity`: Global opacity multiplier [S1, unofficial].

**Outputs:**
*   Updated `color` and `alpha` after processing the ray segment within the coarse element [S1, unofficial].

**Data Structures:**
*   `tetVertices`: Array of 4 vertex positions for the current fine tetrahedron [S1, unofficial].
*   `sampleTetID`: Identifier of the specific fine tetrahedron containing the sample point [S1, unofficial].

**Algorithm:**
1.  Initialize `tExit` to `tMax`, `sampleTetID` to 0, and `tetVertices` to empty [S1, unofficial].
2.  Loop while `ray.t < tMax`:
    1.  Calculate sample point: `samplePoint = ray.org + ray.t * ray.dir` [S1, unofficial].
    2.  If `ray.t >= tExit`:
        1.  Traverse the refinement tree starting from `coarseTetID` using `childCounts` to find the specific `sampleTetID` and its `tetVertices` containing `samplePoint` [S1, unofficial].
        2.  Calculate the distance to the next face intersection `tExit` using `intersectFaces(ray.t, samplePoint, ray.dir, tetVertices)` [S1, unofficial].
    3.  Sample the scalar value at `samplePoint` using `sampleTetID` and `tetVertices` [S1, unofficial].
    4.  Advance the ray: `ray.t = ray.t + stepSize` [S1, unofficial].
    5.  If `tf.inRange(scalar)`:
        1.  Get color and opacity from transfer function: `tfColor = tf.getColor(scalar)` [S1, unofficial].
        2.  Multiply opacity by global factor: `tfColor.opacity = tfColor.opacity * tf.opacity` [S1, unofficial].
        3.  Apply opacity attenuation for the step size: `tfColor.opacity = 1 - pow(1 - tfColor.opacity, stepSize)` [S1, unofficial].
        4.  Add contribution to accumulated color: `color = color + (1 - alpha) * tfColor.color * tfColor.opacity` [S1, unofficial]. Note: The source code quotes `color = color + (1 - alpha) * tfColor.opacity + tfColor`, which contains a typographical error adding a color vector to a scalar term; standard volume rendering compositing multiplies the color by opacity [S1, unofficial].
        5.  Update accumulated alpha: `alpha = alpha + tfColor.opacity * (1 - alpha)` [S1, unofficial].
3.  Return `color` and `alpha` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def RayMarchElement(ray, color, alpha, tMax, coarseTetID, stepSize, tf, childCounts):
    tExit = tMax
    sampleTetID = 0
    tetVertices = []
    
    while ray.t < tMax:
        samplePoint = ray.org + ray.t * ray.dir
        
        if ray.t >= tExit:
            # Traverse AMR tree using childCounts to find leaf tetrahedron containing samplePoint [G]
            sampleTetID, tetVertices = traverse_tet(coarseTetID, childCounts, samplePoint)
            # Compute ray-tetrahedron intersection to find exit distance along ray [G]
            tExit = intersect_faces(ray.t, samplePoint, ray.dir, tetVertices)
            
        # Interpolate scalar value at samplePoint using barycentric coordinates within tetVertices [G]
        scalar = sample_data(samplePoint, sampleTetID, tetVertices)
        
        # Advance ray
        ray.t = ray.t + stepSize
        
        if tf.inRange(scalar):
            tfColor = tf.getColor(scalar)
            # Apply global opacity multiplier
            tfColor.opacity = tfColor.opacity * tf.opacity
            # Attenuate opacity based on step size
            tfColor.opacity = 1 - pow(1 - tfColor.opacity, stepSize)
            
            # Composite color (corrected from source typo)
            color = color + (1 - alpha) * tfColor.color * tfColor.opacity
            
            # Update alpha
            alpha = alpha + tfColor.opacity * (1 - alpha)
            
    return color, alpha

def traverse_tet(coarseTetID, childCounts, point):
    # Standard AMR descent: check barycentric containment against child tets until leaf [G]
    # Returns (leaf_tet_id, [v0, v1, v2, v3])
    return coarseTetID, [(0,0,0), (1,0,0), (0,1,0), (0,0,1)]

def intersect_faces(ray_t, origin, direction, vertices):
    # Standard ray-tetrahedron intersection returning exit distance along ray [G]
    return ray_t + 1.0

def sample_data(point, tet_id, vertices):
    # Barycentric interpolation of scalar field within tetrahedron [G]
    return 1.0

class TransferFunction:
    def __init__(self, opacity=1.0):
        self.opacity = opacity
    def inRange(self, scalar):
        return True
    def getColor(self, scalar):
        class Color:
            def __init__(self):
                self.color = (0.5, 0.5, 0.5)
                self.opacity = 0.5
        return Color()
```

**Parameters:**
*   `stepSize`: Constant adjustable step size. Typical values are not given in the sources [S1, unofficial].

**Edge Cases:**
*   If `ray.t` equals `tExit`, the traversal logic triggers again to ensure the next sample is inside a valid tetrahedron [S1, unofficial].
*   Precision issues near boundaries may require `nextafterf` as used in the coarse traversal stage [S1, unofficial].
*   Initializing `tExit` to `tMax` (instead of 0) prevents the first iteration from skipping refinement traversal due to floating-point equality at `ray.t = 0` [G].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of steps within the coarse element, determined by `tMax / stepSize` [S1, unofficial]. Each step may involve a refinement tree traversal, which depends on the depth of the AMR hierarchy [G].
*   **Memory Complexity:** Low, requiring storage for the current tetrahedron vertices and traversal state [G].
*   **Performance:** Achieves similar rendering times to [AMR Volume Ray-Casting](4032-amr-volume-ray-casting.md) [S1, unofficial].
*   **Strengths:** Handles complex nested refinement structures within a coarse element efficiently [G].
*   **Limitations:** Dependent on the efficiency of the `traverse` and `intersectFaces` functions [G].

## Background
This method is part of a volume rendering pipeline that uses a coarse mesh for initial traversal and a nested refinement tree for detailed sampling [S1, unofficial]. It is described in the context of unstructured grid volume rendering using tetrahedral elements [S1, unofficial].

## Sources
[S1] Computers & Graphics - Bilkent CS, http://www.cs.bilkent.edu.tr/~gudukbay/publications/papers/journal_articles/Unalan_Et_Al_CAG_2026.pdf, fetched 2026-11-05 (unofficial)
