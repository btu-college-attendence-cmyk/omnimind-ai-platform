import time
from model_pool import FreeModelPool
from models import ModelResponse

class MasterAIRouter:
    """Intelligently routes prompts to optimal models with automatic failover fallback."""

    def __init__(self):
        self.pool = FreeModelPool()

    def route_and_execute(self, prompt: str, model_preference: str = "auto", temperature: float = 0.7, max_tokens: int = 1024) -> ModelResponse:
        models_to_try = []

        if model_preference != "auto":
            models_to_try.append(model_preference)

        # Default fallback chain of top-tier free models
        default_chain = [
            "llama-3.3-70b-versatile", # Groq high intelligence
            "gemini-2.5-flash",        # Gemini fast & reliable
            "mixtral-8x7b-32768",      # Groq backup
            "meta-llama/llama-3-8b-instruct:free", # OpenRouter
            "gemini-2.5-pro"           # Deep reasoning
        ]

        for m in default_chain:
            if m not in models_to_try:
                models_to_try.append(m)

        last_error = None
        for model_id in models_to_try:
            try:
                text, latency = self.pool.query_model(model_id, prompt, temperature, max_tokens)
                return ModelResponse(
                    model_used=model_id,
                    response=text,
                    latency_ms=round(latency, 2),
                    status="success"
                )
            except Exception as e:
                last_error = e
                continue

        raise RuntimeError(f"All free model fallback routes exhausted. Last error: {str(last_error)}")
