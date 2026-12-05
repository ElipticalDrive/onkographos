# Implicit Free-Form Curves via Line Composition

Also called: Binary Composition Tree for Curves, Pasko Polygon Representation

## Overview
This method represents polygons and open curves as real-valued scalar fields by decomposing the geometry into a binary composition tree [S1]. Leaves are linear potential functions representing line segments, and internal nodes are R-function Boolean operators (union or intersection) that combine these primitives [S1]. It solves the problem of unwanted internal zeroes and irregular field variations found in standard implicit modeling, ensuring that extremities are perfectly controlled as half-lines [S1]. It is distinguished from standard R-function unions by its specific use of linear potential functions that define iso-potential lines at unit distance, providing a regular base for field variations [S1].

## How it works
**Inputs:** A set of control points defining the curve or polygon segments [S1].
**Outputs:** A scalar field function $f(X, Y)$ representing the implicit surface [S1].

**Data Structures:**
A binary tree where:
- **Leaves:** Store the parameters of a linear potential function $l(X, Y)$ defined by two points [S1].
- **Internal Nodes:** Store the type of R-function operator (Union or Intersection) and pointers to left and right child nodes [S1].

**Linear Potential Function:**
Each line segment is defined by a linear potential function $l(X, Y)$ [S1]. This function splits the 2D space into two half-spaces: $l(X, Y) < 0$ (inside) and $l(X, Y) > 0$ (outside) [S1]. The function is constructed such that:
1. The zero iso-potential line ($l=0$) corresponds to the geometric line segment [S1].
2. The one iso-potential line ($l=1$) is located at a distance of 1 unit from the zero iso-potential line, within the outside half-space [S1].
3. The minus one iso-potential line ($l=-1$) is located within the inside half-space [S1].

**Composition Steps:**
1. **Decomposition:** Decompose the target polygon or open curve into a sequence of line segments [S1].
2. **Leaf Construction:** For each segment, define the linear potential function $l_i(X, Y)$ based on its endpoints [S1]. The equation for a line passing through points $P_1(x_1, y_1)$ and $P_2(x_2, y_2)$ is derived and normalized such that the gradient magnitude corresponds to the unit distance property described above [S1].
3. **Tree Construction:** Build a binary tree [S1]. The leaves are the linear functions $l_i$ [S1]. The internal nodes combine two child functions $A$ and $B$ using an R-function operator [S1].
4. **Evaluation:** Evaluate the tree recursively [S1]. For a node combining $A$ and $B$:
   - **Union:** $U(A, B) = A + B + \sqrt{A^2 + B^2}$ [G].
   - **Intersection:** $I(A, B) = A + B - \sqrt{A^2 + B^2}$ [G].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def linear_potential(p1, p2, x, y):
    """Computes the normalized linear potential function l(X, Y) for a line segment."""
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    denom = (dx**2 + dy**2)**0.5
    return ((x - p1[0]) * dy - (y - p1[1]) * dx) / denom

def evaluate_tree(node, x, y):
    """Recursively evaluates the binary composition tree at point (x, y)."""
    if node.is_leaf:
        return linear_potential(node.p1, node.p2, x, y)
    left_val = evaluate_tree(node.left, x, y)
    right_val = evaluate_tree(node.right, x, y)
    if node.operator == "union":
        return left_val + right_val + (left_val**2 + right_val**2)**0.5
    elif node.operator == "intersection":
        return left_val + right_val - (left_val**2 + right_val**2)**0.5

def compute_field(control_points, tree_structure, query_points):
    """Main entry point: builds leaves from control points and evaluates the tree."""
    for i, segment in enumerate(control_points):
        tree_structure.leaves[i] = Node(is_leaf=True, p1=segment[0], p2=segment[1])
    results = []
    for x, y in query_points:
        results.append(evaluate_tree(tree_structure.root, x, y))
    return results
```

**Pitfalls:**
- Standard R-function Boolean composition operators without smooth transitions have a global impact on line potential fields, affecting the regularity of field variations [S1].
- They are $C^1$ continuous only when arguments are not equal to zero [S1]. At the junction where two zero iso-potential lines meet, the derivatives may not be continuous if standard operators are used without modification [S1].

## Subtopics

### [G1 Continuous Union Operator](24164-g1-continuous-union-operator.md)
The G1 Continuous Union Operator is a smooth Boolean union operator for Signed Distance Fields (SDFs) that replaces the sharp junction of two line segments with a continuous elliptical arc, ensuring $G^1$ continuity (tangent continuity) at the transition [G]. It solves the problem of non-smooth profiles in implicit free-form curve modeling where standard R-function unions or min/max operators produce visible corners [G]. It is distinguished from standard R-function unions by its specific elliptical blending region defined by angular parameters, and from Barthe et al.'s smooth transition operator by its specific algebraic formulation involving cotangent and tangent terms [G].

## Operating characteristics
- **Complexity:** Not given in the sources.
- **Strengths:** Avoids internal and unwanted zeroes; extremities are perfectly controlled as half-lines; provides a regular base for field variations [S1].
- **Limitations:** Standard R-function operators have a global impact on line potential fields, which can distort the regularity of field variations away from the immediate vicinity of the curve [S1]. $C^1$ continuity is not guaranteed at junctions without additional smoothing [S1].

## Background
This method is based on the work of Pasko et al., who demonstrated that polygons with straight and curved edges can be represented by real functions using a binary composition tree [S1]. It is used as a starting point for creating profiles in implicit modeling, particularly for open profiles where control points define the extremities [S1].

## Sources
[S1] Two-dimensional Potential Fields for Advanced Implicit Modeling Operators, https://doi.org/10.1111/1467-8659.t01-1-00643, fetched 2026-10-26
