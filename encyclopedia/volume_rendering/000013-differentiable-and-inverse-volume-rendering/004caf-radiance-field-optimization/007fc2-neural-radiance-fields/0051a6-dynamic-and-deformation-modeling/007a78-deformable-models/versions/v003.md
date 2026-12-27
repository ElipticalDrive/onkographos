# Deformable Models

Also called: Active Contour Models, Active Surface Models, Parametric Models

## Overview
Deformable models integrate geometric, physical, dynamic, or statistical parameters to provide laws and constraints for extraction, allowing the process to use available data and fill missing information [S1, unofficial]. They solve the problem of robustly determining model parameters iteratively to correct them, rather than in a single pass, to limit subjectivity [S1, unofficial]. They are distinguished from static representations by their capacity to adapt geometry through optimization against data, and from purely volumetric approaches by a preference for surface-based representations which are less costly in computation time and better adapted to the boundary approach of segmentation [S1, unofficial].

## Shared principles
The core mechanism involves determining the parameters of a model such that its geometry corresponds "as best as possible" to the available data [S1, unofficial]. The optimization is performed iteratively [S1, unofficial]. The parameters associated with the model are corrected in a loop rather than determined in a single pass [S1, unofficial]. This iterative correction limits the subjectivity of the model-data adequacy [S1, unofficial].

Regarding representation, not all geometric representations are suitable [S1, unofficial]. Boundary representations (B-Rep) and Constructive Solid Geometry (CSG) are noted as not being effectively usable for these models despite their modeling power [S1, unofficial]. Similarly, topological models based on combinatorial structures are less suitable because they focus on arbitrary topological complexity rather than the embedding in space (i.e., geometry) [S1, unofficial].

Surface models are the most commonly employed type within this family for segmentation and reconstruction tasks [S1, unofficial]. This preference arises because they are less costly in computation time than purely volumetric models [S1, unofficial], and they are better adapted to the boundary approach of segmentation [S1, unofficial]. A surface without a border can effectively represent the boundary of an image component [S1, unofficial].

## Background
The term "deformable model" was established to describe models whose parameters are corrected iteratively to limit subjectivity [S1, unofficial]. The approach is applied to segmentation and reconstruction from images [S1, unofficial]. It contrasts with previous methods that did not integrate physical, dynamic, or statistical parameters into the formulation [S1, unofficial].

The preference for surface models over volumetric ones in this context is rooted in computational efficiency and the nature of segmentation as a boundary problem [S1, unofficial]. While Boundary Representation (B-Rep) and Constructive Solid Geometry (CSG) are powerful modeling tools, they are not effectively usable for deformable models in this context [S1, unofficial]. Topological models are also less suitable as they prioritize topological complexity over spatial embedding [S1, unofficial].

## Sources
[S1] Extraction de surfaces à partir d'images tridimensionnelles : approche discrète et approche par modèle déformable, https://theses.hal.science/tel-00004892v1, fetched 2026-10-26 (unofficial)
