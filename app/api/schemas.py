from pydantic import BaseModel, Field
from app.core.config import settings

class AskRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="Natural-language question about the research document.",
        examples=["What are the main symptoms of fibromyalgia?"],
    )
    chat_history: list[dict[str, str]] = Field(
        default_factory=list,
        description="List of previous conversation messages with 'role' and 'content'."
    )
    k: int = Field(
        default=settings.DEFAULT_K,
        ge=1,
        le=20,
        description="Number of document chunks to retrieve as context.",
    )

class SourceChunk(BaseModel):
    page: int
    chunk_index: int
    text_preview: str   # first 200 chars of the chunk

class AskResponse(BaseModel):
    answer: str
    sources: list[SourceChunk]
    model: str
