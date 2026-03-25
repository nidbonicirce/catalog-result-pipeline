# Fashion Retrieval API

Separate FastAPI backend for the wardrobe app.

Frontend stays on Vercel. This service is deployed separately and serves:
- retrieval by taste refs
- candidate pool / shortlist / assembly
- wardrobe result and replace-item flow

Recommended host:
- Render

Acceptable alternatives:
- Railway
- Google Cloud Run

## Stack
- Python 3.11+
- FastAPI
- Uvicorn
- SQLite
- FAISS
- torchvision `efficientnet_b0`

## App Entrypoint
- ASGI app: `src.api.app:app`
- local/prod runner: `python scripts/run_api.py`

`run_api.py` reads:
- `API_HOST` with default `0.0.0.0`
- `PORT` or `API_PORT` with default `8000`

## Required Environment Variables

Required for runtime:
- `CATALOG_MANIFEST_PATH`
- `OUTPUT_DIR`
- `SQLITE_PATH`
- `FAISS_INDEX_PATH`
- `ID_MAP_PATH`
- `BUILD_META_PATH`
- `APP_REFERENCE_IMAGES_DIR`
- `CORS_ALLOW_ORIGINS`

Usually set as well:
- `RAW_CATALOG_ROOT`
- `EMBEDDINGS_CACHE_PATH`
- `EMBEDDING_MODEL`
- `EMBEDDING_DEVICE`
- `BATCH_SIZE`
- `NEAR_DUPLICATE_THRESHOLD`
- `APP_REFERENCE_MANIFEST_PATH`
- `API_HOST`
- `API_PORT`
- `MAX_CATALOG_ITEMS`

Example `.env` is in [.env.example](/D:/Project/catalog_result_pipeline/.env.example).

## Pre-Deploy Checklist
- build artifacts exist and paths are correct:
  - `SQLITE_PATH`
  - `FAISS_INDEX_PATH`
  - `ID_MAP_PATH`
  - `BUILD_META_PATH`
- reference source exists:
  - `APP_REFERENCE_IMAGES_DIR`
  - or `APP_REFERENCE_MANIFEST_PATH`
- `CORS_ALLOW_ORIGINS` includes:
  - local Vite origin
  - deployed Vercel frontend origin
- frontend points to this backend with `VITE_RETRIEVAL_API_URL`
- backend host injects `PORT` or you set `API_PORT`

## Health Endpoint
- `GET /health`
- response:

```json
{
  "ok": true,
  "service": "retrieval-api"
}
```

Legacy compatibility is also kept:
- `GET /api/health`

## CORS
Set `CORS_ALLOW_ORIGINS` as a comma-separated list, for example:

```env
CORS_ALLOW_ORIGINS=http://127.0.0.1:5173,http://localhost:5173,https://my-wardrobe-app-gamma.vercel.app
```

## Local Setup

```powershell
cd D:\Project\catalog_result_pipeline
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
Copy-Item .env.example .env
```

## Local Start Command

```powershell
python .\scripts\run_api.py
```

Startup validation is fail-fast:
- if critical runtime paths are missing, service exits immediately with a clear error
- startup logs include:
  - host
  - port
  - CORS origins count
  - retrieval artifacts found count

Service URLs:
- [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)
- [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

## Render Deploy

### 1. Prepare artifacts
Before deploy, make sure these files exist on the server filesystem:
- FAISS index
- SQLite catalog
- `id_map.json`
- `build_meta.json`
- reference images used by `selectedImages`

At minimum the runtime paths must point to:
- `catalog.faiss`
- `catalog_retrieval.sqlite3`
- `id_map.json`
- `build_meta.json`
- reference image directory

### 2. Create a Render Web Service
- Runtime: `Python 3`
- Root directory: repo root
- Build command:

```bash
pip install --upgrade pip && pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu && pip install -r requirements.txt
```

- Start command:

```bash
python scripts/run_api.py
```

### 3. Add environment variables in Render
Minimum recommended set:

```env
CATALOG_MANIFEST_PATH=/opt/render/project/src/output/data/manifests/catalog_clean.jsonl
OUTPUT_DIR=/opt/render/project/src/output/retrieval
SQLITE_PATH=/opt/render/project/src/output/retrieval/data/catalog_retrieval.sqlite3
FAISS_INDEX_PATH=/opt/render/project/src/output/retrieval/data/catalog.faiss
ID_MAP_PATH=/opt/render/project/src/output/retrieval/data/id_map.json
BUILD_META_PATH=/opt/render/project/src/output/retrieval/data/build_meta.json
APP_REFERENCE_IMAGES_DIR=/opt/render/project/src/data/reference_images
CORS_ALLOW_ORIGINS=https://my-wardrobe-app-gamma.vercel.app,http://127.0.0.1:5173,http://localhost:5173
EMBEDDING_MODEL=torchvision/efficientnet_b0
EMBEDDING_DEVICE=cpu
NEAR_DUPLICATE_THRESHOLD=6
API_HOST=0.0.0.0
```

Notes:
- Render injects `PORT` automatically
- you do not need to hardcode `PORT`
- if artifacts live elsewhere, point the env vars there

### 4. Verify after deploy
- open `/health`
- open `/docs`
- then point frontend env:

```env
VITE_RETRIEVAL_API_URL=https://your-render-service.onrender.com
```

Post-deploy smoke test:
1. `GET /health`
2. `GET /api/health`
3. open `/docs`
4. run one `POST /api/retrieval/by-taste` request with 5 known reference filenames
5. verify frontend can load similar items through `VITE_RETRIEVAL_API_URL`

## Railway / Cloud Run

Use the same service shape:
- start command: `python scripts/run_api.py`
- same env vars
- same artifact paths

Main difference:
- Railway also provides `PORT`
- Cloud Run also provides `PORT` and expects `0.0.0.0`

## Runtime Notes
- retrieval artifacts are loaded from configured filesystem paths
- startup does not force-load the full index until the first request
- if critical paths are wrong, startup validation now fails before the service begins serving traffic
- reference images must exist on the backend host, because the API reads them by filename

## API Surface
- `POST /api/retrieval/by-taste`
- `POST /api/retrieval/candidate-pool`
- `POST /api/retrieval/wardrobe-result`
- `POST /api/retrieval/wardrobe-result/replace-item`

Existing contracts are preserved.

## Frontend Integration
Frontend should point to this service via:

```env
VITE_RETRIEVAL_API_URL=https://your-backend-host
```

## Technical Debt
- artifacts still live on local filesystem; no object storage yet
- reference images must be deployed alongside the API
- SQLite + FAISS are fine for MVP, but not yet multi-instance/shared-state ready
- cold start will still be heavier than a tiny REST API because the retrieval index is loaded in-process
