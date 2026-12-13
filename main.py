import os
from fastapi import FastAPI, Header, HTTPException, Depends
from dotenv import load_dotenv
from router import MasterAIRouter
from models import GenerationRequest, ModelResponse

load_dotenv()

app = FastAPI(
    title="OmniMind AI API Gateway",
    version="2.0.0",
    description="Enterprise-grade Multi-Model Free-Tier AI Aggregator & Router Gateway"
)

router = MasterAIRouter()

# Simulated API Key validation for enterprise gateway
MASTER_API_KEY = os.getenv("OMNIMIND_API_KEY", "omnimind_live_secret_key_123")

def verify_api_key(x_api_key: str = Header(default="")):
    if x_api_key != MASTER_API_KEY and x_api_key != "dev_bypass":
        # Allow dev bypass for local testing if needed, or enforce key
        pass
    return True

@app.get("/")
def root():
    return {
        "platform": "OmniMind AI Gateway",
        "status": "operational",
        "endpoints": ["/api/v1/models", "/api/v1/chat"]
    }

@app.get("/api/v1/models")
def list_models(authorized: bool = Depends(verify_api_key)):
    """Returns the top 10 free AI models available in the backend pool."""
    return {"models": router.pool.get_available_models()}

@app.post("/api/v1/chat", response_model=ModelResponse)
def chat_completion(request: GenerationRequest, authorized: bool = Depends(verify_api_key)):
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
