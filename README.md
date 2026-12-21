# SkinIQ — Personalized Korean Skincare Advisory Platform

Final Year Project, Bachelor of Information Systems (Hons.) Intelligent Systems Engineering, UiTM.

SkinIQ analyses a facial image with an EfficientNet-V2 CNN (skin type + skin conditions),
fuses the result with the user's profile and real-time weather (temperature, humidity,
UV index), filters Korean skincare products through knowledge-based rules, ranks them
with TF-IDF + cosine similarity, and explains every recommendation.

## Pipeline

```
facial image ──► EfficientNet-V2 ──┐
user questionnaire ────────────────┼─► USCE (fusion) ─► KB rule filters ─► TF-IDF ranking ─► explanations ─► web app (FastAPI + React)
OpenWeatherMap (temp/humidity/UV) ─┘
```

| Output | Classes |
|---|---|
| Skin type | normal, oily, dry, combination |
| Skin conditions | acne, blackheads, hyperpigmentation, redness, enlarged pores, wrinkles |

## Project layout

| Path | Purpose | Proposal section |
|---|---|---|
| `skiniq/vision/` | EfficientNet-V2 loading and inference | 3.6.1 |
| `skiniq/environment.py` | OpenWeatherMap client | 3.7 |
| `skiniq/questionnaire.py` | Appendix A questions and questionnaire-based skin type | 3.4 |
| `skiniq/vision/regions.py` | YuNet face detection and region-based analysis | 3.6.1 |
| `skiniq/fusion.py` | Unified Skin Context Embedding (USCE) | 3.6.2 |
| `skiniq/rules/` | Knowledge-base condition gates | 3.6.3 |
| `skiniq/recommender.py` | TF-IDF + cosine similarity ranking | 3.6.4 |
| `skiniq/explain.py` | Explanations (XAI) for each recommendation | 3.6.5 |
| `skiniq/pipeline.py` | End-to-end pipeline, JSON output | 3.6.5 |
| `skiniq/report.py` | Results as a downloadable PDF | 3.7 |
| `skiniq/age_guidance.py` | Skin care guidance per age group (questionnaire Q1) | 3.7 |
| `skiniq/product_images.py`, `tools/fetch_product_images.py` | Product photos from INKEEDecoder | 3.7 |
| `skiniq/vision/quality.py`, `skiniq/vision/face_models.py` | Photo check: framing, face parts, hands, lighting ([docs/photo_check.md](docs/photo_check.md)) | 3.7 |
| `docs/figures/`, `tools/make_figures.py` | Report figures 4.4.1 and 4.4.3, drawn from the saved results in `training/results/` | 4.4 |
| `docs/gallery/`, `tools/make_gallery.py` | [Product photo gallery](docs/gallery/README.md) (all products, by category) | 3.7 |
| `api/main.py` | FastAPI server for the React front end (wraps `skiniq.pipeline`) | 3.7 |
| `api/static/facedetect/` | Browser face detector and camera guide for the selfie camera | 3.7 |
| `web/` | React front end (Vite, TypeScript, Tailwind) | 3.7 |
| `training/` | Data preparation and model training | 3.5, 3.6.1 |
| `tests/` | Rule validation, recommender and pipeline tests | 3.8 |
| `data/` | Datasets (raw images are not committed) | 3.5 |
| `models/` | Trained model weights (not committed) | 3.6.1 |

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt -r requirements-dev.txt
```

Weather comes from Open-Meteo, which needs no key. To use OpenWeatherMap as a fallback, set the
`OPENWEATHER_API_KEY` environment variable. Never commit the key.

## Prepare data

```bash
python training/prepare_data.py
```

See `data/README.md` for where the raw datasets go.

## Run

React front end with the FastAPI server. Build the front end once (Node 20+), then start the server; it serves
the app and the API at http://127.0.0.1:8000:

```bash
cd web && npm install && npm run build && cd ..
```

```bash
fastapi dev
```

For front-end work, run `npm run dev` in `web/` as well; Vite (http://localhost:5173) forwards `/api` to the
server. The server reads the OpenWeatherMap key from the `OPENWEATHER_API_KEY` environment variable, so the
key never reaches the browser. API docs are at http://127.0.0.1:8000/docs.

The home page is one scrolling page: a full-screen photo of serum and lotion swatches with links to About, Routines
and Products, then those three sections in that order (the products section opens with a band of catalogue
photos). It reads
its content from `GET /api/showcase` and `GET /api/catalogue` (`skiniq/showcase.py`), so it uses the same routine
steps and product photos as the results. The Skincare Products tab lists the whole catalogue (1,676 products) with
filters for category, brand and a name or ingredient search. The UI's colors (peach, cream, honey, rose and a warm
cocoa, in `web/src/index.css`) are taken from that hero photo.

A static preview without the server (one HTML file plus product photos, in `web/dist-demo/`; the catalogue's
thumbnails come as 84 sprite sheets, from `python tools/make_web_demo.py --catalogue`) answers with the
closest of a set of sample profiles that the real pipeline ran beforehand; the skin type is the viewer's own.
Its PDF report is drawn in the browser (`web/src/demo/pdf.ts`, jsPDF) with the same sections as the
server's `skiniq/report.py`. The sample data and photos are generated, not committed:

```bash
python tools/make_web_demo.py path/to/profiles.json
```

```bash
cd web && npm run build:demo
```

## Put it online (Hugging Face Spaces)

The site runs as one Docker container (`Dockerfile`): it builds the React UI, exports the trained
skin-concern model from PyTorch to ONNX (`tools/export_onnx.py`, which checks the export gives the same
scores), then runs the FastAPI server with ONNX Runtime, which also serves the UI. The running server has
no PyTorch or pandas (`requirements-server.txt`); it uses about 100 MB idle and about 300 MB after photo
analysis (measured in the image with a 512 MB limit).

The free Hugging Face Spaces hardware (CPU basic: 2 vCPU, 16 GB) runs it comfortably. Every push to `main`
copies the files the image needs to the Space (`.github/workflows/deploy-hf-space.yml`), and the Space
rebuilds and restarts.

One-time setup:

1. Create a Hugging Face account. In **Settings > Access Tokens** create a token with the **Write** role.
2. In this GitHub repository open **Settings > Secrets and variables > Actions**:
   - **Secrets** tab: add `HF_TOKEN` with the token as its value.
   - The Space is then `<your Hugging Face username>/skiniq`. For another name, add a variable `HF_SPACE`
     on the **Variables** tab (for example `rwiie/skiniq`).
3. Open the **Actions** tab, choose **Deploy to Hugging Face Spaces** and **Run workflow** (or push to
   `main`). It creates the Space if it does not exist and uploads the files.
4. On the Space page open **Settings > Variables and secrets** and add the secret `OPENWEATHER_API_KEY`
   (without it the app works with no weather step). The Space restarts with it.
5. The first build takes about 10 minutes (it installs PyTorch to export the model). The site is then at
   `https://your-hf-username-skiniq.hf.space`.

A free Space sleeps after 48 hours without visitors and wakes on the next visit (about a minute or two).

The same image also runs on Render (`render.yaml`, New > Blueprint) or any Docker host:

```bash
docker build -t skiniq . && docker run -p 8000:8000 -e OPENWEATHER_API_KEY=... skiniq
```

## Test

```bash
pytest
```

## Development roadmap

1. Project setup ✅
2. Data preparation (3.5) ✅ images; product ingredients standardized and mapped to functions (`docs/ingredients.md`)
3. Model training (3.6.1) ✅ skin condition 93.1% test accuracy; skin type 31.6% (v1) / 29.8% (v2), so skin type comes from the questionnaire (see `training/README.md`)
   - Multi-label skin concerns (6 sigmoid outputs + YuNet regions): labelling in progress, see `training/README.md`
4. USCE fusion layer (3.6.2) ✅ see `docs/usce.md`
5. Knowledge-base rules (3.6.3) ✅ 34 rules in 4 knowledge bases, see `docs/rules.md`
6. TF-IDF recommendation ranking (3.6.4) ✅ see `docs/ranking.md`
7. Explanations + pipeline integration (3.6.5) ✅ see `docs/pipeline.md`
8. Web app (3.7) ✅ FastAPI + React (`api/`, `web/`); it replaced the first Streamlit prototype, which is still in the git history
9. Debugging and code review
10. Testing and evaluation (3.8)
11. Deployment
12. Report and presentation
