from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from aitd.config import settings
from aitd.inference import MODEL_NAMES, ModelRegistry

registry = ModelRegistry(settings.model_dir, settings.device)


class PredictRequest(BaseModel):
    text: str = Field(min_length=1, max_length=20_000)
    explain: bool = False


class CompareRequest(PredictRequest):
    model_ids: list[str] = Field(default_factory=lambda: list(MODEL_NAMES))


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.registry = registry
    yield


app = FastAPI(title="AI Text Detector API", version="0.1.0", lifespan=lifespan,
              description="Experimental AI-text estimates. Not proof of authorship.")
app.add_middleware(CORSMiddleware, allow_origins=settings.origins, allow_methods=["GET", "POST"],
                   allow_headers=["Content-Type"])


@app.get("/api/v1/health")
def health():
    return {"status": "ok", "device": str(registry.device), "models_ready": sum(m["status"] == "ready" for m in registry.list_models())}


@app.get("/api/v1/models")
def models(): return {"models": registry.list_models()}


@app.get("/api/v1/results")
def results():
    path = settings.results_dir / "summary.json"
    if not path.exists(): return {"status": "unavailable", "results": [], "message": "No evaluation summary has been generated."}
    import json
    return {"status": "available", "results": json.loads(path.read_text(encoding="utf-8"))}


@app.post("/api/v1/predict/{model_id}")
def predict(model_id: str, request: PredictRequest):
    return _predict(model_id, request)


@app.post("/api/v1/compare")
def compare(request: CompareRequest):
    if len(request.text) > settings.max_input_chars:
        raise HTTPException(413, "Text exceeds the configured input limit")
    if len(request.text.split()) < settings.min_words:
        raise HTTPException(422, {"code": "insufficient_text", "message": f"Enter at least {settings.min_words} words."})
    if not request.model_ids or len(set(request.model_ids)) != len(request.model_ids):
        raise HTTPException(422, "model_ids must be a non-empty unique list")
    results = []
    for model_id in request.model_ids:
        try: results.append(registry.predict(model_id, request.text, request.explain))
        except KeyError: results.append({"model_id": model_id, "status": "unavailable", "error": "Unknown model id"})
        except FileNotFoundError: results.append({"model_id": model_id, "status": "unavailable", "error": "Checkpoint not found"})
        except Exception: results.append({"model_id": model_id, "status": "error", "error": "Prediction failed"})
    return {"results": results}


def _predict(model_id, request):
    if len(request.text) > settings.max_input_chars:
        raise HTTPException(413, "Text exceeds the configured input limit")
    words = len(request.text.split())
    if words < settings.min_words:
        raise HTTPException(422, {"code": "insufficient_text", "message": f"Enter at least {settings.min_words} words."})
    try: return registry.predict(model_id, request.text, request.explain)
    except KeyError: raise HTTPException(404, "Unknown model id")
    except FileNotFoundError: raise HTTPException(503, "Model checkpoint is unavailable; train/export it first")
    except Exception as exc: raise HTTPException(500, "Prediction failed") from exc
