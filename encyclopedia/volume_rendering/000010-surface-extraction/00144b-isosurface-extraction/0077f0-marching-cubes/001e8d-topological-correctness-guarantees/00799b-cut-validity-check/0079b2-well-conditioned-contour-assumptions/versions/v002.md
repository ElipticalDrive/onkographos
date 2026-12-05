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
1. Set $\mathcal{J}$ to be the set of junctions in the mesh representing the surface of the whole volume [S1, unofficial].
2. $\mathcal{J} \leftarrow \mathcal{J} - \mathcal{H}$, where $\mathcal{H}$ is the node set representing the given contour [S1, unofficial].
3. Randomly select a node $v$ in $\mathcal{J}$ which is on the external surface covered by the segments of interest [S1, unofficial].
4. Find the set of nodes $\mathcal{C}_v$ which is connected to $v$ [S1, unofficial].

## Subtopics
This family does not have further subtopics in the provided context.

## Background
The assumptions originate from a volume cutting algorithm that operates similarly to active deformable models, utilizing a cost minimization process [S1, unofficial]. After the algorithm finishes, the array $V[i, j]$ contains the information about the shape of the mesh, and all junctions involved in the mesh are stored in $\mathcal{G}$ [S1, unofficial].

## Sources
[S1] PDF Interactive Volume Cutting - Graphics Interface, https://graphicsinterface.org/wp-content/uploads/gi1998-13.pdf, fetched 2026-10-29 (unofficial)
