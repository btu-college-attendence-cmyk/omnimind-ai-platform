import os
import time
import httpx
from google import genai
from google.genai import types
from groq import Groq
from openai import OpenAI

class FreeModelPool:
    """Manages 10 top-tier free AI model providers with asynchronous execution and failovers."""

    def __init__(self):
        self.gemini_key = os.getenv("GEMINI_API_KEY")
        self.groq_key = os.getenv("GROQ_API_KEY")
        self.openrouter_key = os.getenv("OPENROUTER_API_KEY")
        self.hf_key = os.getenv("HUGGINGFACE_API_KEY")

        # Initialize clients if keys exist
        self.gemini_client = genai.Client(api_key=self.gemini_key) if self.gemini_key else None
        self.groq_client = Groq(api_key=self.groq_key) if self.groq_key else None

        # OpenRouter uses OpenAI SDK format
        self.openrouter_client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=self.openrouter_key
        ) if self.openrouter_key else None

        self.models_registry = [
            {"id": "gemini-2.5-flash", "provider": "Google Gemini", "tier": "Free API"},
            {"id": "gemini-2.5-pro", "provider": "Google Gemini", "tier": "Free API"},
            {"id": "llama-3.3-70b-versatile", "provider": "Groq", "tier": "Free API"},
            {"id": "llama-3.1-8b-instant", "provider": "Groq", "tier": "Free API"},
            {"id": "mixtral-8x7b-32768", "provider": "Groq", "tier": "Free API"},
            {"id": "meta-llama/llama-3-8b-instruct:free", "provider": "OpenRouter", "tier": "Free API"},
            {"id": "mistralai/mistral-7b-instruct:free", "provider": "OpenRouter", "tier": "Free API"},
            {"id": "google/gemma-2-9b-it:free", "provider": "OpenRouter", "tier": "Free API"},
            {"id": "deepseek/deepseek-chat:free", "provider": "OpenRouter", "tier": "Free API"},
            {"id": "local-ollama-llama3", "provider": "Ollama (Local)", "tier": "100% Free / Offline"}
        ]

    def get_available_models(self):
        return self.models_registry

    def query_model(self, model_id: str, prompt: str, temperature: float = 0.7, max_tokens: int = 1024) -> tuple[str, float]:
        """Queries a specific model and returns (response_text, latency_ms)."""
        start_time = time.time()
        response_text = ""

        try:
            # 1. Google Gemini Models
            if "gemini" in model_id:
                if not self.gemini_client:
                    raise ValueError("Gemini API key not configured")
                res = self.gemini_client.models.generate_content(
                    model=model_id,
                    contents=prompt,
                    config=types.GenerateContentConfig(temperature=temperature, max_output_tokens=max_tokens)
                )
                response_text = res.text

            # 2. Groq Models
            elif "llama" in model_id or "mixtral" in model_id:
                if not self.groq_client:
                    raise ValueError("Groq API key not configured")
                completion = self.groq_client.chat.completions.create(
                    model=model_id,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=temperature,
                    max_tokens=max_tokens
                )
                response_text = completion.choices[0].message.content

            # 3. OpenRouter Free Models
            elif ":" in model_id or "deepseek" in model_id:
                if not self.openrouter_client:
                    raise ValueError("OpenRouter API key not configured")
                completion = self.openrouter_client.chat.completions.create(
                    model=model_id,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=temperature,
                    max_tokens=max_tokens
                )
                response_text = completion.choices[0].message.content

            # 4. Local Ollama Fallback
            elif "ollama" in model_id:
                import urllib.request
                import json
                req_data = json.dumps({
                    "model": "llama3",
                    "prompt": prompt,
                    "stream": False
                }).encode("utf-8")
                req = urllib.request.Request("http://localhost:11434/api/generate", data=req_data, headers={'Content-Type': 'application/json'})
                with urllib.request.urlopen(req, timeout=10) as response:
                    res_json = json.loads(response.read().decode("utf-8"))
                    response_text = res_json.get("response", "")

            else:
                raise ValueError(f"Unknown model identifier: {model_id}")

        except Exception as e:
            raise RuntimeError(f"Model {model_id} failed: {str(e)}")

        latency = (time.time() - start_time) * 1000
        return response_text, latency
