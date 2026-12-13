from pydantic import BaseModel, Field
from typing import List, Optional

class ChatMessage(BaseModel):
    role: str = Field(description="Role: 'user', 'assistant', or 'system'")
    content: str = Field(description="Message content")

class GenerationRequest(BaseModel):
    prompt: str = Field(description="Prompt or user message")
    model_preference: Optional[str] = Field(default="auto", description="Model name or 'auto' for intelligent routing")
    temperature: float = Field(default=0.7, description="Sampling temperature")
    max_tokens: int = Field(default=1024, description="Maximum tokens to generate")

class ModelResponse(BaseModel):
    model_used: str = Field(description="Name of the AI model that fulfilled the request")
    response: str = Field(description="Generated text response")
    latency_ms: float = Field(description="Response time in milliseconds")
    status: str = Field(default="success")

class ModelStatus(BaseModel):
    model_name: str
    provider: str
    is_active: bool
    tier: str = "Free"
