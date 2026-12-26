# SplatArmor
## Overview
SplatArmor reconstructs animatable human avatars by leveraging two distinct MLPs to predict large motions in SMPL and canonical spaces [S1][S2, unofficial]. It sets itself apart from sibling methods by explicitly modeling pose-dependent effects via SE(3) fields alongside these MLPs [S1][S2, unofficial].
## How it works
**Inputs and Outputs:**
Multi-view video sequences and SMPL parameters serve as inputs [G]. The method outputs a set of drivable 3D Gaussians for novel view synthesis [G].
**Data Structures:**
The representation uses standard 3D Gaussians containing position, covariance, opacity, and spherical harmonics for color [G]. Two distinct MLPs predict large motions [S1][S2, unofficial]. SE(3) fields model pose-dependent transformations [S1][S2, unofficial].
**Method Steps:**
1. Predict large motions using two different MLPs built upon the SMPL and canonical spaces [S1][S2, unofficial].
2. Incorporate pose-dependent effects through the use of SE(3) fields [S1][S2, unofficial].
3. Splat the deformed 3D Gaussians into the target view for rendering [G].
**Formulas:**
Not given in the sources. [G]
**Parameters:**
Not given in the sources. [G]
**Edge Cases and Pitfalls:**
Not given in the sources. [G]
## Operating characteristics
**Time and Memory Complexity:** Not given in the sources. [G]
**Measured Performance:** Not given in the sources. [G]
**Scaling:** Not given in the sources. [G]
**Strengths and Limitations:** The method enables more detailed results by capturing dynamic details and pose-dependent effects [S1][S2, unofficial]. Limitations are not specified in the sources. [G]
**When to use it:** Use this method when detailed dynamic human avatar reconstruction with pose-dependent effects is required [G].
## Background
SplatArmor is cited in surveys of 3D Gaussian splatting advances as a method for animatable human avatar reconstruction [S1][S2, unofficial]. It improves upon previous approaches by capturing more dynamic details through its dual-MLP motion prediction and SE(3) field integration [S1][S2, unofficial]. The original paper is referenced as [204] in the survey literature [S1][S2, unofficial].
## Sources
[S1] Recent advances in 3D Gaussian splatting, https://doi.org/10.1007/s41095-024-0436-y, fetched 2026-10-26
[S2] PDF Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)
