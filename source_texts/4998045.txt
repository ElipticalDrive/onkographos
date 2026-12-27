# Adversarial Attacks on ImageNet Classifiers

Four adversarial attacks — FGSM, PGD, MI-FGSM, and a localized patch attack — run against a pretrained ResNet-34, then replayed against DenseNet-121 to measure transferability.

`PyTorch` `torchvision` `NumPy` `Matplotlib` `Jupyter`

Coursework — deep learning course project by Raunak Choudhary and Sharayu Rasal, October 2025.

---

## What it does

The test set is a 500-image, 100-class subset of ImageNet-1K. Baseline accuracy is measured on ResNet-34, then each attack generates a perturbed copy of the whole set under an L∞ budget of ε = 0.02 (ε = 0.8 inside a 32×32 patch for the patch attack). Every adversarial set is re-evaluated on the source model and then fed to DenseNet-121, which never saw the gradients used to build them.

## Results

ResNet-34, the source model. Clean baseline: Top-1 77.40%, Top-5 93.00%.

| Attack | Top-1 | Top-5 | Attack success | Generation time |
|---|---|---|---|---|
| FGSM (ε=0.02, 1 step) | 3.40% | 20.80% | 414/500 (82.8%) | 3.9 s |
| PGD (ε=0.02, α=0.005, 10 iters) | 0.00% | 24.60% | 387/500 (77.4%) | 49.9 s |
| MI-FGSM (ε=0.02, 10 steps, decay 0.9) | 0.20% | 28.60% | 386/500 (77.2%) | 51.8 s |
| Patch (32×32, ε=0.8, 5 restarts) | 12.00% | 49.40% | 327/500 (65.4%) | 925.4 s |

DenseNet-121, which was never attacked directly. Clean baseline: Top-1 74.00%, Top-5 92.60%.

| Adversarial set | Top-1 | Top-5 |
|---|---|---|
| FGSM | 45.60% | 75.20% |
| PGD | 66.40% | 91.20% |
| Patch | 67.00% | 92.00% |

## The interesting part: strength and transferability pull in opposite directions

PGD is the strongest attack on the model it was built against — it drives ResNet-34's Top-1 to exactly 0.00%, a 100% relative drop. It is also the weakest transfer: DenseNet-121 still gets 66.40% Top-1 on the same images, barely below its 74.00% clean baseline.

Single-step FGSM is the reverse. It leaves ResNet-34 at 3.40% rather than 0%, but it costs DenseNet-121 28.4 points of Top-1 accuracy — more than twice the damage PGD transfers. Ten iterations of gradient ascent fit the perturbation to one model's decision surface; one step lands on a coarser, more shared direction. Attack strength measured on the source model is not a proxy for how dangerous the perturbation is elsewhere.

The patch attack is the outlier on cost: it took 925 seconds for the weakest source-model result, because it runs 40 iterations across 5 restarts at several candidate patch positions per image, and it transfers no better than PGD.

## Running it

The work is one notebook, run top to bottom on a CUDA GPU (Kaggle, in the original run).

```bash
pip install torch torchvision numpy matplotlib Pillow jupyter
jupyter notebook Deep_Learning_Project_3_Final.ipynb
```

The dataset is not in the repo. The notebook expects an ImageFolder tree of 500 images in 100 WordNet-ID-named folders and hardcodes `/kaggle/input/...` paths for both input and adversarial-set output — change `dataset_path` and the save paths before running elsewhere.

## Repository map

| Path | Purpose |
|---|---|
| `Deep_Learning_Project_3_Final.ipynb` | All five tasks: baseline, FGSM, PGD/MI-FGSM, patch, transfer |
| `Deep_Learning_Project_3_Final.html` | Rendered notebook, viewable without Jupyter |
| `DL_Project_3_Report.pdf`, `Deep_Learning_Project_3_Final.pdf` | Written report |
| `fgsm_visualization (1).png`, `PGD-VIZ.png`, `mi-fgsm viz.png`, `patch_visualization.png` | Original / adversarial / perturbation triptychs |
| `transferability_top1.png`, `transferability_top5.png`, `transfer_rates.png` | DenseNet-121 comparison charts |

## Limitations

- WordNet-ID folders are mapped to ImageNet class indices by inspecting the model's own predictions on sample images, so the label mapping is inferred rather than read from a ground-truth file.
- MI-FGSM was never evaluated on DenseNet-121 — the transfer table covers FGSM, PGD, and patch only, so the claim that momentum aids transferability is untested here.
- 500 images across 100 classes means 5 images per class; each accuracy figure moves in steps of 0.2 points.
- No defenses were implemented. Adversarial training and feature denoising are discussed in the notebook, not run.
