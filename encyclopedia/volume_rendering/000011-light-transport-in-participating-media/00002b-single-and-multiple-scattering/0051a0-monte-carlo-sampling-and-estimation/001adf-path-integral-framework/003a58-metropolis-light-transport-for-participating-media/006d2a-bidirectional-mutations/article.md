# Bidirectional Mutations
## Overview
Bidirectional mutations are a proposal strategy within Metropolis Light Transport (MLT) for participating media that deletes a contiguous section of the current path and replaces it with a new path section by appending vertices to both ends of the created subpaths [S1]. Adapting this strategy to the generalized path integral framework is straightforward, so the source omits a detailed discussion of the method [S1].
## How it works
**Inputs and Outputs:** Not given in the sources. [S1]
**Data Structures:** Not given in the sources. [S1]
**Algorithm Steps:**
1. Delete a contiguous section of the current path and replace it with a new path section by appending vertices to both ends of the created subpaths [S1].
2. The source omits subsequent steps due to the straightforward adaptation to the generalized path integral framework [S1].
**Formulas:** Not given in the sources. [S1]
**Parameters:** Not given in the sources. [S1]
**Edge Cases and Pitfalls:** Not given in the sources. [S1]
**Pseudocode:** Not given in the sources. [S1]
## Subtopics

### [Metropolis Mutations](23376-metropolis-mutations.md)
Metropolis Mutations are local path-space sampling strategies used within Metropolis Light Transport (MLT) to explore neighborhoods of high-contribution paths with high acceptance probabilities. They exploit the fact that small variations to a path's geometry often yield similar image contributions, allowing efficient sampling of bright areas such as caustics. Unlike global mutation strategies, they alter the image location, leading to a better distribution of paths over the image plane and significantly reduced variance. Choose this strategy when fine-tuning paths in high-contribution regions is needed rather than making large topological jumps.

## Operating characteristics
**Time and memory complexity:** Not given in the sources. [S1]
**Measured performance:** Not given in the sources. [S1]
**Scaling:** Not given in the sources. [S1]
**Strengths and limitations:** Not given in the sources. [S1]
**When to use it and when not:** Not given in the sources. [S1]
## Background
The method adapts the bidirectional mutation strategy described in [VG97] to the generalized path integral framework for participating media, though the source omits a detailed discussion of this adaptation [S1]. It is a core component of Metropolis Light Transport for Participating Media, building on the parent framework of Metropolis Light Transport [12286-metropolis-light-transport.md].
## Sources
[S1] Metropolis Light Transport for Participating Media, https://doi.org/10.1007/978-3-7091-6303-0_2, fetched 2026-10-26
