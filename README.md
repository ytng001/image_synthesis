# SynthLab

SynthLab is a local web app for creating synthetic computer-vision training images from YOLO segmentation datasets. It imports labelled source images, lets you select segmentation instances, cuts them into transparent foregrounds, places them onto background images, and exports synthesized images with regenerated YOLO segmentation labels.

The app has a FastAPI backend and a Vite React frontend. Local projects, uploaded assets, and generated outputs are stored under `data/`, which is intentionally ignored by git.

## Features

- Import YOLO segmentation image/label folders.
- Select one or more annotated instances and save them as reusable foreground composites.
- Preserve child component class labels when exporting generated annotations.
- Place foregrounds on backgrounds with scale, rotation, shear, flips, and photometric adjustments.
- Generate single previews or batches across imported backgrounds.
- Export synthesized images and YOLO segmentation labels.
- Visualize exported labels directly from the generated YOLO files.

## Project Layout

```text
.
├── backend/                  # FastAPI API and image compositing logic
├── frontend/                 # Vite + React UI
├── background/               # Sample background images
├── test_image/               # Sample YOLO segmentation source image and label
├── data/                     # Local app state and generated assets (ignored)
├── train_yolo26s.py          # YOLO training helper
├── visualize_yolo_segmentation.py
├── requirements.txt          # Python dependencies
└── README.md
```

## Requirements

- Python 3.10 or newer
- Node.js 20 or newer
- npm

## Setup

From the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Install frontend dependencies:

```powershell
npm --prefix frontend install
```

## Run Locally

Start the backend:

```powershell
.\.venv\Scripts\Activate.ps1
python -m uvicorn backend.main:app --reload --port 8000
```

In a second terminal, start the frontend:

```powershell
npm --prefix frontend run dev
```

Open the Vite URL shown in the frontend terminal, usually:

```text
http://localhost:5173
```

The frontend expects the API at `http://localhost:8000`.

## Input Data Format

For source imports, choose a folder containing image files and YOLO segmentation `.txt` files with matching stems:

```text
my_dataset/
├── worker_001.jpg
├── worker_001.txt
├── worker_002.jpg
└── worker_002.txt
```

Each label row should use this format:

```text
class_id x1 y1 x2 y2 x3 y3 ...
```

Polygon coordinates must be normalized from `0` to `1`. Background folders only need image files.

## Development

Build the frontend:

```powershell
npm --prefix frontend run build
```

Run the backend health check after starting the API:

```powershell
Invoke-RestMethod http://localhost:8000/api/health
```

## Git Notes

The repository tracks source code, dependency manifests, docs, and small sample assets. Generated project data is ignored:

- `data/`
- `frontend/node_modules/`
- `frontend/dist/`
- Python cache folders
- TypeScript build cache

