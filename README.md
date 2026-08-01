# Smart Agriculture Assistant — Groq Edition

The application has two simple flows:

1. A submitted Crop, Fertilizer, or Yield form runs the selected trained model.
2. The prediction and its SHAP explanation are displayed and stored in memory.
3. Follow-up questions are checked through Groq to decide whether RAG is required.
4. Local sentence embeddings and FAISS return agricultural chunks only when required.
5. The Groq-hosted model answers from the question, stored messages, prediction and retrieved chunks.

Streamlit session state stores only `messages` and `prediction`.

## Explainability

The crop Random Forest, fertilizer LightGBM classifier, and yield XGBoost regressor
use real per-prediction SHAP values through `shap.TreeExplainer`. Classification
explanations are selected for the predicted class. Yield SHAP values explain the
model's `log1p(yield)` output. The app displays the largest contributions in a
chart and table. SHAP explains model behavior, not agricultural causation.

The bundled model artifacts were created with scikit-learn 1.5.1. Loading them with
a newer scikit-learn release can produce compatibility warnings. For a production
deployment, retrain and export the models with the exact library version used by
the serving environment.

The current yield model includes reported production and production-per-area among
its inputs. This creates target leakage for a true pre-season forecast, so the app
labels it as a retrospective estimate. Retrain the model without those features
before using it for forward-looking yield prediction.

## Diagnostics

This build is configured for transparent development diagnostics. Unexpected
failures display their exception type and message instead of a generic model error.
RAG decisions and retrieval failures are available in the
**Technical diagnostics** expander after an interaction.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cp .env.example .env
```

Configure the Groq API in `.env`. Never commit this file or send the key in chat:

```env
GROQ_API_KEY=your_real_groq_api_key
GROQ_BASE_URL=https://api.groq.com/openai/v1
GROQ_MODEL=llama-3.3-70b-versatile
GROQ_TIMEOUT=60
GROQ_MAX_RETRIES=3
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
TOP_K=4
RAG_MIN_RELEVANCE=0.25
DEBUG=true
```

Run:

```bash
./run_app.sh
```

This edition runs on port `8503`, so it can run beside the original project on
port `8502`. The `.gitignore` excludes `.env` and `.venv`.

## Example queries

- Which crop should I cultivate?
- Why was that crop recommended?
- How should I irrigate it?
- Which crop should I cultivate and how should I grow it?
- How can you help me in cultivation?
