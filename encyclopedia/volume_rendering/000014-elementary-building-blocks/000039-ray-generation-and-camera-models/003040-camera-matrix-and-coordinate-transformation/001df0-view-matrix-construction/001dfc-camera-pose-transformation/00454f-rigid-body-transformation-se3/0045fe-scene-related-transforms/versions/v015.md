# Scene-Related Transforms
## Overview
Scene-related transforms are imaging transforms that operate mainly on entire scenes, facilitating the conversion of information among scene, object, and view coordinate spaces [S1]. Unlike structure-related transforms, which focus on objects extracted from scenes, this family handles global scene manipulations [S1]. They are applicable to both grey-level and binary scenes [S1].
## Shared principles
This family operates within the framework of the parent article [Rigid Body Transformation (SE3)](11475-rigid-body-transformation-se3.md), which defines the $SE(3)$ group structure, homogeneous matrix representation, and point/vector transformation rules [G].
## Background
The classification originates from Udupa and Goncalves, who grouped basic imaging transforms into scene-related and structure-related classes [S1]. Scene-related transforms are designed to operate on the global scene structure, enabling transformations among scene, object, and view spaces [S1]. The sources also note the application of Gaussian smoothing filters within this context [S1].
## Sources
[S1] Imaging transforms for visualizing surfaces and volumes, https://doi.org/10.1007/bf03168529, fetched 2026-10-29
