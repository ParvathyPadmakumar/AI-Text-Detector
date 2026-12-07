# AI Text Detector

Research platform and web application for experimental English HUMAN/AI text classification. It follows [AI_Text_Detection_System_Design.md](AI_Text_Detection_System_Design.md): four comparable architectures, leakage-aware preparation, offline training, saved model artifacts, FastAPI inference, and a Next.js comparison UI.

The selected candidate is **A4: DeBERTa-v3-base + POS BiLSTM + gated POS-feature fusion**. This is a research hypothesis. A1–A3 are controlled ablations and remain independently trainable. The architecture note's “POS-aware feature attention” maps to the gated fusion branch; the project does not assume A4 wins.

## Requirements

- Python 3.10+, Node.js 20+. CUDA PyTorch is recommended for training.
- The Hugging Face `microsoft/deberta-v3-base` checkpoint and spaCy `en_core_web_sm` pipeline download on first use. Ensure model-host access or configure an approved local mirror.
- RAID, M4, and HC3 Plus data are not bundled. Use permitted sources and their license/access terms; no benchmark result is included until produced by an actual run.

## Install and run (PowerShell)

From this repository root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e .
python -m spacy download en_core_web_sm
```

Terminal 1:

```powershell
uvicorn aitd.api:app --reload --host 127.0.0.1 --port 8000
```

Terminal 2:

```powershell
cd web
npm install
npm run dev
```

Open [http://localhost:3000](http://localhost:3000). Missing checkpoints are shown as unavailable until trained and exported.

## Local run workflow: train, reuse checkpoints, save results

Run these commands from the repository root in PowerShell. First install the backend dependencies as shown above and place an authorized dataset at `data/raw/research.csv`. The CSV must contain `text` and `label` columns (`HUMAN`/`AI` or `0`/`1`).

1. Create reproducible train, validation, and test files:

   ```powershell
   aitd split data/raw/research.csv --out data/processed --seed 42
   ```

2. Train the selected A4 architecture (or substitute A1, A2, or A3):

   ```powershell
   aitd train --model A4 --data data/processed --epochs 3 --batch-size 4 --out artifacts/models/A4
   ```

   This saves `model.pt`, tokenizer files, and `metadata.json` in `artifacts/models/A4`. Keep this folder to reuse the trained checkpoint; training does not need to run again unless you want a new model. The API loads saved checkpoints from `AITD_MODEL_DIR` (default `artifacts/models`) on demand. For all four models, train each ID into its matching folder: `artifacts/models/A1` through `artifacts/models/A4`.

3. Evaluate against the held-out test split and save local metrics:

   ```powershell
   aitd evaluate --model A4 --data data/processed --checkpoint artifacts/models/A4
   ```

   This writes `artifacts/runs/A4-evaluation.json` and updates `artifacts/runs/summary.json`. Repeat evaluation for other trained model IDs. The website's Research Results section reads that summary file through the API; it does not contain preset benchmark values.

4. Start the API and website in separate PowerShell windows from the repository root:

   ```powershell
   uvicorn aitd.api:app --reload --host 127.0.0.1 --port 8000
   ```

   ```powershell
   cd web
   npm install
   npm run dev
   ```

   Open [http://localhost:3000](http://localhost:3000). The website uses the saved checkpoints under `artifacts/models` for predictions and the saved evaluation summary under `artifacts/runs` for research metrics. Keep both folders on the machine when you want to reuse the model and results locally.

## Prepare, train, and evaluate

CSV requires `text` and `label` columns (`HUMAN`/`AI` or `0`/`1`). An optional `group_id`, `generator`, or `source` column keeps related groups together during splitting. Without it, exact normalized text hashes form groups.

```powershell
aitd split data/raw/research.csv --out data/processed --seed 42
aitd train --model A4 --data data/processed --epochs 3 --batch-size 4 --out artifacts/models/A4
aitd evaluate --model A4 --data data/processed --checkpoint artifacts/models/A4
```

Repeat train/evaluate for A1–A3 on the same splits. Training exports `model.pt`, tokenizer files, and `metadata.json` under `artifacts/models/<model-id>`; the API loads these checkpoints lazily. Evaluation writes per-model JSON and updates `artifacts/runs/summary.json`, read by the Research Results section. Keep private datasets and large checkpoints out of source control.

## API

- `GET /api/v1/health`, `/api/v1/models`, `/api/v1/results`
- `POST /api/v1/predict/{model_id}` and `POST /api/v1/compare`
- OpenAPI UI: `http://localhost:8000/docs`

Comparison request: `{"text":"...", "explain":true}`. Prediction requires 40 words by default. Configure with `AITD_MIN_WORDS`, `AITD_MAX_INPUT_CHARS`, `AITD_MODEL_DIR`, `AITD_RESULTS_DIR`, `AITD_DEVICE`, `AITD_CORS_ORIGINS`; frontend API base is `NEXT_PUBLIC_API_BASE_URL`.

## Architecture and limitations

- A1: DeBERTa attention pooling + MLP.
- A2: contextual branch plus normalized POS unigram, bigram, trigram, and entropy features.
- A3: POS embeddings, BiLSTM, attention pooling, and contextual fusion.
- A4: contextual, POS sequence, and statistical branches with a learned input dependent sigmoid gate on auxiliary representations.
- A4 fusion as implemented: contextual vector `c ∈ R^768`, POS BiLSTM attention vector `p ∈ R^128`, and projected statistic vector `s ∈ R^128`; gate `g = sigmoid(Wg[c;p;s] + bg) ∈ R^128`; fused vector `[c; g ⊙ p; (1 − g) ⊙ s]` (1024 dimensions) goes to the classifier MLP. The gate is vector-valued and computed per example.
- Fast-tokenizer character offsets align UPOS tags to subwords. spaCy is preferred; a heuristic fallback is less reliable and should not be used for research runs.
- Current outputs are `uncalibrated_score` softmax values; threshold is 0.5. Do not call these calibrated probabilities.
- Explanation output lists POS spans, not word-level attribution or authorship evidence. Integrated Gradients is not implemented.
- Grouped splitting is a leakage-control baseline; it does not replace explicitly held-out generator/domain evaluation.
- CPU works but full DeBERTa training can be slow and memory intensive.

Record dataset access/license, source, split manifest, seed, encoder revision, environment, and command for every experiment. See `configs/` for starting configuration.

## Scientific caution

This tool provides experimental AI-text likelihood estimates. Results can be inaccurate, especially for edited, paraphrased, short, specialised, or out-of-domain text. Highlights describe model inputs and do not prove words were written by AI. Do not use results alone for disciplinary, hiring, academic-integrity, or other high-stakes decisions.
