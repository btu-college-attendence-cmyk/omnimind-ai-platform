import os
from fastapi import FastAPI, Header, HTTPException, Depends
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from dotenv import load_dotenv
from router import MasterAIRouter
from models import GenerationRequest, ModelResponse

load_dotenv()

app = FastAPI(
    title="OmniMind AI API Gateway & Platform",
    version="2.0.0",
    description="Enterprise-grade Multi-Model Free-Tier AI Aggregator & Website"
)

router = MasterAIRouter()

# Serve static web app files
static_dir = os.path.join(os.path.dirname(__file__), "static")
if os.path.exists(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

@app.get("/", response_class=FileResponse)
def serve_website():
    index_path = os.path.join(static_dir, "index.html")
    if os.path.exists(index_path):
        return index_path
    return {"message": "OmniMind AI API active. Visit /docs for OpenAPI documentation."}

@app.get("/api/v1/models")
def list_models():
    """Returns the top 10 free AI models available in the backend pool."""
    return {"models": router.pool.get_available_models()}

@app.post("/api/v1/chat", response_model=ModelResponse)
def chat_completion(request: GenerationRequest):
    """Routes generation request to the best free AI model with automatic failover."""
    try:
        result = router.route_and_execute(
            prompt=request.prompt,
            model_preference=request.model_preference,
            temperature=request.temperature,
            max_tokens=request.max_tokens
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
