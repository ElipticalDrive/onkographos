# Well-Conditioned Contour Assumptions
## Overview
Well-Conditioned Contour Assumptions specify the geometric and topological constraints a user-defined contour $C$ must satisfy to partition a volume surface into two parts [S1, unofficial]. The family focuses on validating the cutting boundary rather than generating the isosurface itself, building on [Cut Validity Check](24255-cut-validity-check.md) [G].

## Shared principles
The family relies on three core assumptions regarding the relationship between the contour $C$ and the volume's surface mesh [S1, unofficial].

**Assumption 1: Surface Separation**
The contour $C$ must separate the surface of the original volume into two parts and completely detach the external surface of the ROI [S1, unofficial]. Otherwise, this volume cannot be separated by any surface spanned by $C$ [S1, unofficial].

**Assumption 2: Projected Contour Integrity**
In the projection, there should exist a single closed contour, without any self-intersection [S1, unofficial].

**Assumption 3: Unique Junction Mapping**
Every junction on the resulting cutting surface should have a unique mapping on the projected surfaces [S1, unofficial].

The algorithm managing these assumptions operates as follows [S1, unofficial]:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# 1. Set J to be the set of junctions in the mesh representing the surface of the whole volume
J = set(mesh.junctions)
# 2. J <- J - H, where H is the node set representing the given contour
J = J - H
# 3. Randomly select a node v in J which is on the external surface covered by the segments of interest
v = random.choice([node for node in J if node.on_external_surface])
# 4. Find the set of nodes C_v which is connected to v
C_v = {neighbor for neighbor in v.neighbors}
# The source does not provide further steps.
```

## Subtopics
Not given in the sources.

## Background
The assumptions originate from a volume cutting algorithm that operates similarly to active deformable models, utilizing a cost minimization process [S1, unofficial]. After the algorithm finishes, the array $V[i, j]$ contains the information about the shape of the mesh, and all junctions involved in the mesh are stored in $\mathcal{G}$ [S1, unofficial].

## Sources
[S1] PDF Interactive Volume Cutting - Graphics Interface, https://graphicsinterface.org/wp-content/uploads/gi1998-13.pdf, fetched 2026-10-29 (unofficial)
