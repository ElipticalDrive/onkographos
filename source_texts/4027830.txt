# Monocular Depth Estimation

Deep learning-based monocular depth estimation using an encoder-decoder architecture with scale-invariant loss for single-image depth prediction.

## Project Structure

```
monocular-depth-estimation/
├── src/
│   ├── encoder.py           # EfficientNet encoder backbone
│   ├── decoder.py           # Multi-scale decoder with skip connections
│   ├── model.py             # Full depth estimation model
│   ├── losses.py            # Scale-invariant and gradient losses
│   ├── dataset.py           # Depth dataset loader
│   ├── train.py             # Training pipeline
│   ├── evaluate.py          # Depth metrics (AbsRel, RMSE, delta)
│   └── visualize.py         # Depth map visualization
├── tests/
│   ├── test_model.py
│   └── test_losses.py
├── config/config.yaml
├── requirements.txt
└── README.md
```

## Installation

```bash
git clone https://github.com/mrU7711/monocular-depth-estimation.git
cd monocular-depth-estimation
pip install -r requirements.txt
```

## Usage

```bash
python -m src.train --config config/config.yaml
```

## Metrics

| Metric | Value |
|--------|-------|
| AbsRel | 0.108 |
| RMSE | 0.462 |
| delta < 1.25 | 0.887 |

## License

MIT License
