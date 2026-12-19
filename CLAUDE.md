# SkinIQ

Final Year Project: Personalized Korean Skincare Advisory Platform (Streamlit, Python 3.11+).
See README.md for the pipeline, project layout and roadmap.

## Conventions

- Library code lives in the `skiniq/` package; the Streamlit app in `app/`, the FastAPI server in `api/` and the React app in `web/` only handle UI/HTTP and call `skiniq.pipeline`.
- React UI design tokens (colors, fonts) live in `web/src/index.css` (`@theme`); reuse them instead of new hex values.
- Class labels (skin types, conditions) are defined once in `skiniq/config.py`; import them, don't redefine.
- Knowledge-base rules: one module per knowledge base in `skiniq/rules/`. Every rule needs a pytest case in `tests/`, including edge-case user profiles (proposal 3.8).
- Secrets (OpenWeatherMap key) come from `st.secrets` or the `OPENWEATHER_API_KEY` env var. Never hard-code or commit them.
- Raw images and model weights are not committed (`data/raw/`, `models/` are gitignored).
- Skin concerns: multi-label (sigmoid + BCE, per-concern thresholds). Skin type: questionnaire (`SKIN_TYPE_IMAGE_WEIGHT = 0`).
- Run `pytest` before committing.

## Skills to use

| Work | Skill |
|---|---|
| Streamlit UI, caching, deployment | `developing-with-streamlit` |
| React UI design (`web/`) | `frontend-design`, `impeccable`, `better-typography`, `design-taste-frontend` |
| React code and performance | `vercel-react-best-practices` |
| Accessibility and UI review | `accessibility`, `web-design-guidelines` |
| HTTP API (`api/`) | `fastapi` |
| Dataset prep, EfficientNet-V2 training (timm), multi-label training | `huggingface-vision-trainer` |
| TF-IDF, cosine similarity, evaluation metrics, bias testing | `scikit-learn` |
| Rule and pipeline tests | `python-testing-patterns` |
| Any bug or failing test | `systematic-debugging` |
| Finding more skills | `find-skills` |
