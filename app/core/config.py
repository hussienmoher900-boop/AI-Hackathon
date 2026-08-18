from pydantic_settings import BaseSettings, SettingsConfigDict
from pathlib import Path
import os

PROJECT_ROOT = Path(__file__).resolve().parents[2]

class Settings(BaseSettings):
    # App Settings
    PROJECT_NAME: str = "Biomedical RAG API"
    VERSION: str = "1.0.0"
    
    # Path Settings
    PROJECT_ROOT: Path = PROJECT_ROOT
    DATA_DIR: Path = PROJECT_ROOT / "data"
    RAW_DATA_DIR: Path = DATA_DIR / "raw"
    CHROMA_DIR: str = str(DATA_DIR / "chroma_db")
    
    # LLM & Retriever Settings
    GROQ_API_KEY: str = ""
    DEFAULT_MODEL: str = "openai/gpt-oss-120b"
    DEFAULT_TEMPERATURE: float = 0.2
    DEFAULT_K: int = 5
    
    # Ingestion Settings
    DEFAULT_CHUNK_SIZE: int = 800
    DEFAULT_CHUNK_OVERLAP: int = 150
    DEFAULT_EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    DEFAULT_COLLECTION_NAME: str = "biomed_docs"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

settings = Settings()
