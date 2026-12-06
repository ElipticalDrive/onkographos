# Interval Arithmetic Inclusion Strategies

Also called: InclusionFunction strategies

## Overview
Interval Arithmetic Inclusion Strategies compute guaranteed interval bounds for an implicit function $f$ over a spatial region, typically an axis-aligned box or ray segment [S1, unofficial]. They determine whether a region intersects the zero-level surface without exhaustive sampling, allowing non-intersecting regions to be safely pruned during ray casting [S1, unofficial]. They differ from siblings by trading off between generality (black-box compatibility with any `f(point) -> scalar`) and tightness of bounds (performance/accuracy) [S1, unofficial].

## Shared principles
All strategies compute an interval $[f]_-(\mathcal{B}), [f]_+(\mathcal{B})$ guaranteed to contain the true range of $f(\mathbf{x})$ for all $\mathbf{x} \in \mathcal{B}$ [S1, unofficial]. If $0 \notin [f]_-(\mathcal{B}), [f]_+(\mathcal{B})$, the region $\mathcal{B}$ does not intersect the zero-level set and can be pruned [S1, unofficial]. The strategies are categorized by their access to the function $f$: black-box strategies require only point evaluations $f(\mathbf{x})$ and do not assume access to symbolic formulas or gradients [S1, unofficial]; analytic strategies require access to the symbolic formula of $f$ to apply interval arithmetic rules directly to the expression tree [S1, unofficial]. The four specific strategies are `SamplingInclusion` (black-box baseline), `GradientInclusion` (default, uses gradient for tighter bounds), `NaturalIntervalInclusion` (analytic, uses Natural Interval Arithmetic), and `AffineInclusion` (analytic, uses Affine Arithmetic for the tightest bounds) [S1, unofficial]. Tighter bounds reduce the number of bisection steps needed, improving rendering performance at the cost of increased computational complexity for bound evaluation [S1, unofficial].

## Subtopics

### [Lipschitz Constant Estimation](1572-lipschitz-constant-estimation.md)
Estimates the global Lipschitz constant $\lambda$ for an implicit function $f$ by sampling gradient norms over a bounding box. This constant provides a safe upper bound on the function's rate of change, which interval inclusion strategies use to prune boxes that cannot intersect the zero-level surface. It differs from sibling methods by relying on direct gradient sampling rather than forward linear or affine arithmetic propagation.

### [Forward Linear Inclusion Function](1714-forward-linear-inclusion-function.md)
The Forward Linear Inclusion Function computes valid, linear upper and lower bounds on a scalar field function $f(t)$ along a ray, used to determine safe step sizes in sphere tracing. It solves the problem of estimating the distance to the nearest surface intersection without evaluating the function at every point, by guaranteeing that the true function value remains within the computed bounds. It sets itself apart from its siblings by using simple linear bounding lines defined by the function value and the Lipschitz constant, offering a balance between computational efficiency and bound tightness compared to higher-order methods.

### [Affine Arithmetic Range Analysis](18496-affine-arithmetic-range-analysis.md)
Affine Arithmetic Range Analysis (AARA) computes guaranteed bounds on the output range of a function over a given input domain by decomposing value intervals into affine combinations of independent unit intervals, known as affine forms. It solves the problem of determining whether a spatial region intersects an implicit surface by providing a superset of the function's true range, allowing regions where the iso-value is strictly outside the bounds to be safely pruned. Unlike its sibling [Forward Linear Inclusion Function](1714-forward-linear-inclusion-function.md), which relies on local linearization without tracking correlation, AARA explicitly tracks the dependency of each input dimension via distinct unit interval symbols, ensuring that linear operations preserve exact bounds while nonlinear operations introduce a bounded error term.

### Parallel Tape Reduction
A method that simplifies the SDF expression in specific regions of space by coupling pruning and rendering, using interval arithmetic to evaluate nodes in the construction tree [S2]. It relies on well-defined interval arithmetic queries for each node to determine pruning eligibility [S2]. It differs from Lipschitz pruning by using interval arithmetic instead of 1-Lipschitz bounds, requiring explicit interval queries per node rather than treating primitives as black boxes [S2]. It was introduced to handle large scenes with thousands of nodes by efficiently pruning both hard and smooth boolean operators [S2].

## Background
The `isoray` library popularized a set of four inclusion strategies for robust iso-surface rendering via interval-arithmetic ray casting for arbitrary implicit geometries [S1, unofficial]. These strategies were designed to handle black-box functions where only point evaluations are available, while also providing optimization paths for analytic functions using Natural Interval Arithmetic (NIA) and Affine Arithmetic (AA) [S1, unofficial]. Parallel Tape Reduction was introduced in the context of hierarchical simplification of primitive-based SDFs, aiming to handle large scenes with thousands of nodes by efficiently pruning both hard and smooth boolean operators [S2].

## Sources

[S1] GitHub - narnia-ai-mason/iso-surface-rendering: Robust iso-surface ..., https://github.com/narnia-ai-mason/iso-surface-rendering, fetched 2026-10-26 (unofficial)
[S2] Lipschitz Pruning: Hierarchical Simplification of Primitive‐Based SDFs, https://doi.org/10.1111/cgf.70057, fetched 2026-10-26
