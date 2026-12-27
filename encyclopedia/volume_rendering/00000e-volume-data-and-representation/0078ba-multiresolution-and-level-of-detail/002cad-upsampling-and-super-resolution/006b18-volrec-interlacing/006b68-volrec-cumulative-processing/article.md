# VolRec Cumulative Processing

Also called: VolRec Interlacing with Convolved Volume

## Overview
VolRec Cumulative Processing is a variant of the VolRec interlacing method where newly acquired low-resolution data is merged with the last full-resolution convolved volume (`exitV`) rather than with raw interlaced data [S1]. It differs from its sibling [VolRec Non-Cumulative Processing](20869-volrec-non-cumulative.md) by using the final convolved output of the previous epoch as the base for merging [S1].

## How it works
**Inputs:**
- `rawV`: Newly acquired raw volumetric data for the current epoch [S1].
- `exitV`: Full-resolution convolved volume from the previous epoch [S1].

**Outputs:**
- `exitV`: Updated full-resolution convolved volume for the current epoch [S1].

**Data Structures:**
- `preproV`: Low-resolution volume obtained from preprocessing [S1].
- `mergedV`: Full-resolution volume resulting from the interlacing operation [S1].
- `exitV`: Full-resolution volume resulting from the convolution operation [S1].

**Steps:**
1. Preprocess newly acquired raw data to obtain a low-resolution volume (`preproV`) [S1].
2. Merge `preproV` with the last full-resolution volume (`exitV`) using the interlacing operation to produce `mergedV` [S1].
3. Apply a convolution kernel with spatial and temporal weights to `mergedV` to generate the full-resolution volume for the current epoch (`exitV`) [S1].

**Formulas:**
- `mergedV ← interl(exitV, preproV)` [S1].

**Parameters:**
Not given in the sources.

**Edge Cases and Pitfalls:**
Not given in the sources.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def preprocess(V):
    # Not given in the sources.
    return V

def interl(V1, V2):
    # Interlacing operation defined in [VolRec Interlacing](20802-volrec-interlacing.md) [S1].
    return V1 + V2

def convolve(V):
    # Apply convolution kernel with spatial and temporal weights [S1].
    # Not given in the sources.
    return V

def volrec_cumulative_processing(rawV, exitV_prev):
    # Step 1: Preprocess raw data to low-resolution volume
    preproV = preprocess(rawV)
    
    # Step 2: Interlace preproV with the previous full-resolution convolved volume
    # Formula: mergedV ← interl(exitV, preproV) [S1]
    mergedV = interl(exitV_prev, preproV)
    
    # Step 3: Convolve the interlaced volume to produce the final output
    exitV = convolve(mergedV)
    
    return exitV
```

## Subtopics

### VolRec Non-Cumulative Processing
A variant where the new low-resolution data is interlaced with the interlaced full-resolution volume of the previous epoch (`mergedV`), then convolved [S1]. The steps are: 1) Preprocess freshly acquired raw data to obtain a low-resolution volume; 2) Interlace the new low-resolution volume with the previous epoch's interlaced full-resolution volume (`mergedV`); 3) Apply the convolution kernel with temporal and spatial weights to the raw interlaced full-resolution volume to produce the final volume [S1].

## Operating characteristics
- Evaluated on an NVIDIA 1080TI GPU (3584 CUDA-cores, 11 GB VRAM, 484.4 GB/s peak bandwidth) and an Intel Xeon Gold 5218 CPU (32 cores/64 threads) [S1].

## Background
VolRec (4D real-time volumetric reconstruction) was developed for Optical Coherence Tomography (OCT) data, specifically to handle slow vs. fast eye movements in patient measurements [S1]. The cumulative processing variant was introduced as one of two evaluated alternatives (alongside non-cumulative processing) to improve reconstruction quality in real-time volumetric imaging [S1].

## Sources
[S1] VolRec: 4D real‑time volumetric reconstruction of OCT data, https://doi.org/10.1007/s11227-025-06969-6, fetched 2026-10-26
