# LiDAR Point Cloud Classification Web Platform

A web application for uploading, processing, and visualizing 3D LiDAR point clouds. A PyTorch **PointNet** semantic-segmentation model classifies each point into five categories — **Ground, Vegetation, Building, Water, Other** — and the result is rendered in an interactive Three.js viewer.

| | |
|---|---|
| **Backend** | FastAPI · PyTorch · Uvicorn |
| **Frontend** | React 18 · Vite · Three.js |
| **Data processing** | Laspy (LAS/LAZ) · Open3D (PLY) · NumPy |
| **Formats** | `.las` · `.laz` · `.ply` |
| **Deployment** | Docker Compose · GitHub Actions CI |
| **License** | MIT |

## Features

- **Interactive 3D viewer** — explore classified point clouds with hardware-accelerated WebGL rendering.
- **PointNet inference** — per-point semantic segmentation through a single `POST /api/classify` endpoint.
- **Robust ingestion** — extension validation, size limits (default 200 MB, configurable), normalization to the unit sphere, and downsampling/padding to the model's input size.
- **Glassmorphism UI** — upload form, progress feedback, and per-class result summary.

## How It Works

1. Upload a `.las` / `.laz` / `.ply` file from the React frontend.
2. The backend loads the points (Laspy or Open3D), normalizes them to the unit sphere, and samples 4,096 points.
3. PointNet predicts a class per point; the API returns labeled points.
4. The frontend colors the cloud by class in the Three.js viewer.

## Architecture

```
├── backend/
│   ├── src/
│   │   ├── api/routes.py               # POST /api/classify, GET /api/health
│   │   ├── core/                       # Settings (env-driven), logging
│   │   ├── ml/
│   │   │   ├── pointnet.py             # PointNetSemSeg model
│   │   │   └── model_loader.py         # Lazy singleton loader (CPU/CUDA)
│   │   └── services/
│   │       ├── preprocess.py           # Load → validate → normalize → sample
│   │       ├── classification_service.py
│   │       └── postprocess.py          # Class labels, response formatting
│   ├── tests/                          # pytest (preprocess + API)
│   ├── requirements.txt
│   └── Dockerfile.backend
├── frontend/                           # React + Vite + Three.js, jest tests
├── artifacts/pointnet_weights.pt       # Model weights (single canonical copy)
├── scripts/
│   ├── train_pointnet.py               # CPU-friendly training from LAS/LAZ
│   └── setup_dev.ps1                   # Windows dev-environment bootstrap
├── docs/project_overview.md
├── docker-compose.yml
└── .github/workflows/ci.yml            # pytest + jest on push/PR
```

## Quick Start (local)

**Prerequisites:** Python 3.12+, Node.js 18+.

```bash
# Backend
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r backend/requirements.txt
uvicorn backend.src.main:app --reload

# Frontend (second terminal)
cd frontend
npm install
npm run dev                        # http://localhost:5173
```

On Windows, `./scripts/setup_dev.ps1` creates the venv and installs both sides automatically.

## Quick Start (Docker)

```bash
docker compose up --build
# Backend:  http://localhost:8000  (Swagger UI at /docs)
# Frontend: http://localhost:5173
```

## API

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/api/health` | Readiness probe |
| `POST` | `/api/classify` | Multipart `file` upload (LAS/LAZ/PLY) → classified points |

Validation errors return `422` with a detail message; upload cap defaults to 200 MB (`MAX_UPLOAD_MB`).

## Training Your Own Model

The bundled weights are a **demonstration prototype** — for production accuracy, retrain on labeled data (e.g. Semantic3D, S3DIS):

```bash
python scripts/train_pointnet.py --data-dir data/ --output artifacts/pointnet_weights.pt
```

Training maps ASPRS LAS classification codes to the five classes (ground → 0, vegetation → 1, building → 2, water → 3) and runs on CPU.

## Configuration

| Env var | Default | Description |
|---------|---------|-------------|
| `BACKEND_ENV` | `development` | `development` / `production` / `test` (docs disabled in prod) |
| `CORS_ORIGINS` | `*` in dev | Comma-separated origins; respected in production |
| `MAX_UPLOAD_MB` | `200` | Upload size cap |
| `LOG_LEVEL` | `INFO` | Backend log level |
| `VITE_API_BASE` | `''` | Frontend API base (same-origin by default) |

## Testing

```bash
pytest backend/tests        # backend
cd frontend && npm test     # frontend
```

CI runs both suites on every push and PR (GitHub Actions).

## License

[MIT](LICENSE)
