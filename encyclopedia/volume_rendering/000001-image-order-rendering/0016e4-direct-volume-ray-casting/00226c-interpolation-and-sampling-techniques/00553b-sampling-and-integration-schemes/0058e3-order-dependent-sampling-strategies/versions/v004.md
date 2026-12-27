# Order-Dependent Sampling Strategies


## Overview
Order-Dependent Sampling Strategies are a category of volume illumination approaches that tackle the order-dependence of sampling operations for numerical solutions of integrals [S1, unofficial].

## Shared principles
The numerical solutions for integrals in volume illumination equations are order-dependent [S1, unofficial]. Existing approaches tackle this issue using two primary mechanisms:
1. **Iterative Processing**: Determine a common sampling front based on camera and light positions to process all samples in the correct order, whereby each sample is only processed once [S1, unofficial].
2. **Precomputation**: Perform precomputation for a sufficient number of samples and store results in data structures such as illumination volumes or spherical harmonic representations [S1, unofficial].

## Subtopics

### Iterative Processing
Determines a common sampling front based on camera and light positions to process all samples in the correct order, whereby each sample is only processed once [S1, unofficial]. It sets itself apart by relying on slice-based rendering rather than direct ray casting [S1, unofficial]. *When to choose*: Use when slice-based rendering is acceptable, noting that it prevents early ray termination and empty space skipping [S1, unofficial]. *Link*: Iterative Processing

### Precomputation
Facilitates precomputation for solving the illumination integral for a sufficient number of samples, storing results in data structures ranging from simple illumination volumes to spherical harmonic representations [S1, unofficial]. It sets itself apart by shifting computation to a preprocessing stage rather than runtime iteration [S1, unofficial]. *When to choose*: Use for static scenes with limited light sources, as it is not viable for multimodal data with multiple light sources due to huge data structures and unnecessary computations for occluded parts [S1, unofficial]. *Link*: Precomputation

## Background
The order-dependence of sampling operations was identified as a major issue when analyzing how equivalents for volume rendering equations are resolved in single volume scenarios [S1, unofficial]. Several algorithms for iterative processing have been proposed in combination with slice-based volume rendering, while precomputation results have been stored using illumination volumes or spherical harmonic representations [S1, unofficial].

## Sources
[S1] Multimodal Volume Illumination, https://www.uni-ulm.de/fileadmin/website_uni_ulm/iui.inst.100/institut/Papers/viscom/2015/sunden15multimodal.pdf, fetched 2026-10-29 (unofficial)
