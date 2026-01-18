"""Configuration Settings - Centralized config using Pydantic."""

from pathlib import Path
from typing import List, Optional
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field
import os


class Settings(BaseSettings):
    """
    Main settings class. Loads from environment variables or .env file.
    """

    # ============================================================================
    # Basic app info
    # ============================================================================
    APP_NAME: str = Field(
        default="Social Support AI Workflow",
        description="Application name displayed in UI and logs"
    )
    APP_VERSION: str = Field(default="1.0.0", description="Semantic version")
    ENVIRONMENT: str = Field(default="development", description="Deployment environment")

    # ============================================================================
    # PATHS - All directories in the project
    # ============================================================================
    PROJECT_ROOT: Path = Field(default_factory=lambda: Path(__file__).parent.parent)
    
    @property
    def DATA_DIR(self) -> Path:
        """Where we keep data files."""
        path = self.PROJECT_ROOT / "data"
        path.mkdir(parents=True, exist_ok=True)
        return path
    
    @property
    def MODELS_DIR(self) -> Path:
        """Where trained ML models get saved."""
        path = self.PROJECT_ROOT / "models"
        path.mkdir(parents=True, exist_ok=True)
        return path
    
    @property
    def LOGS_DIR(self) -> Path:
        """Where log files go."""
        path = self.PROJECT_ROOT / "logs"
        path.mkdir(parents=True, exist_ok=True)
        return path
    
    @property
    def SYNTHETIC_DATA_DIR(self) -> Path:
        """Generated synthetic data directory."""
        path = self.PROJECT_ROOT / "synthetic_data"
        path.mkdir(parents=True, exist_ok=True)
        return path
    
    @property
    def UPLOADS_DIR(self) -> Path:
        """User uploaded files directory."""
        path = self.PROJECT_ROOT / "uploads"
        path.mkdir(parents=True, exist_ok=True)
        return path

    # ============================================================================
    # LANGCHAIN & LANGSMITH - LLM Observability
    # ============================================================================
    LANGCHAIN_TRACING_V2: str = Field(
        default="true",
        description="Enable LangSmith tracing for debugging agents"
    )
    LANGCHAIN_ENDPOINT: str = Field(
        default="https://api.smith.langchain.com",
        description="LangSmith API endpoint"
    )
    LANGCHAIN_API_KEY: Optional[str] = Field(
        default=None,
        description="Get free API key from smith.langchain.com"
    )
    LANGCHAIN_PROJECT: str = Field(
        default="social-support-workflow",
        description="Project name in LangSmith dashboard"
    )

    # ============================================================================
    # OLLAMA - Local LLM Configuration
    # ============================================================================
    OLLAMA_BASE_URL: str = Field(
        default="http://localhost:11434",
        description="Ollama server URL (runs locally)"
    )
    OLLAMA_MODEL: str = Field(
        default="qwen2:1.5b",
        description="Model name - lightweight for demo (1.5B parameters)"
    )

    # ============================================================================
    # ML CONFIGURATION
    # ============================================================================
    ML_MODEL_TYPE: str = Field(default="random_forest", description="Classifier type")
    ML_MODEL_VERSION: str = Field(default="1.0.0", description="Model version")
    ML_MODEL_PATH: str = Field(
        default="models/eligibility_classifier.pkl",
        description="Path to saved model"
    )

    # ============================================================================
    # PROCESSING THRESHOLDS - Decision boundaries
    # ============================================================================
    APPROVAL_THRESHOLD: float = Field(
        default=0.70,
        description="ML score >= 0.70 = AUTO APPROVE"
    )
    REVIEW_THRESHOLD: float = Field(
        default=0.40,
        description="ML score 0.40-0.70 = MANUAL REVIEW"
    )
    MIN_QUALITY_SCORE: float = Field(
        default=0.60,
        description="Minimum data quality to proceed"
    )

    # ============================================================================
    # DATA CONFIGURATION
    # ============================================================================
    MAX_UPLOAD_SIZE_MB: int = Field(default=10, description="Max file upload size")
    SUPPORTED_LANGUAGES: List[str] = Field(
        default=["en", "ar"],
        description="Supported languages: English, Arabic"
    )

    # ============================================================================
    # LOGGING
    # ============================================================================
    LOG_LEVEL: str = Field(default="INFO", description="DEBUG, INFO, WARNING, ERROR")
    LOG_FILE: str = Field(default="logs/app.log", description="Log file path")

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="allow"
    )


# ============================================================================
# GLOBAL SETTINGS INSTANCE
# ============================================================================
settings = Settings()

# Set environment variables for LangChain if API key is provided
if settings.LANGCHAIN_API_KEY:
    os.environ["LANGCHAIN_TRACING_V2"] = settings.LANGCHAIN_TRACING_V2
    os.environ["LANGCHAIN_ENDPOINT"] = settings.LANGCHAIN_ENDPOINT
    os.environ["LANGCHAIN_API_KEY"] = settings.LANGCHAIN_API_KEY
    os.environ["LANGCHAIN_PROJECT"] = settings.LANGCHAIN_PROJECT
