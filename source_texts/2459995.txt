# MeshToSDF - Neural Signed Distance Functions

![Training loss over 12 epochs](banner.png)

## Overview

An MLP that learns the signed distance field of a 3D mesh directly from input
coordinates: given a point in space, it predicts the signed distance to the
surface (negative inside, positive outside). Fourier-feature encodings are
applied to the input coordinates to counteract the low-frequency bias of a plain
coordinate MLP and sharpen the reconstructed surface detail.

## Results

Trained on 400,000 sample points drawn around the mesh. MSE against ground-truth
signed distances, one value per epoch:

| epoch | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| loss | 444.30 | 109.19 | 21.30 | 13.37 | 9.72 | 4.92 | 3.70 | 3.18 | 2.83 | 2.45 | 2.24 | 2.14 |

A 208x reduction over 12 epochs. The banner above plots these values on a log
scale.

## Structure

`NeuroSDF.ipynb` holds the whole pipeline: the model definition, mesh sampling,
the near-surface point filtering, the training loop, and mesh export per epoch.

## Running it

```
pip install torch trimesh mesh-to-sdf numpy pythreejs
```

The notebook loads meshes from `boat.obj` and `lamp.obj`, which are not committed
here - point the `trimesh.load` calls in cell 4 at any mesh you have. Sampling
and training run on CPU or CUDA; the device is selected automatically.
