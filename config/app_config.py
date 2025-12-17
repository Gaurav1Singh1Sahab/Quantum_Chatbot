import os
from pathlib import Path
from dotenv import load_dotenv


class AppConfig:
    """
    Enterprise-grade configuration loader.
    - Loads .env
    - Validates required variables
    - Converts paths safely
    - Fails fast with clear errors
    """

    def __init__(self) -> None:
        load_dotenv()
        self._load_env()
        self._validate_paths()

    # --------------------------------------------------
    # Internal helpers
    # --------------------------------------------------

    def _get_env(self, key: str, required: bool = True) -> str | None:
        value = os.getenv(key)
        if required and not value:
            raise EnvironmentError(
                f"❌ Required environment variable '{key}' is missing"
            )
        return value

    # --------------------------------------------------
    # Load Environment Variables
    # --------------------------------------------------

    def _load_env(self) -> None:
        # PDF ingestion
        self.RAW_PDF_FILE = Path(
            self._get_env("RAW_PDF_FILE")
        )

        # JSON processing
        self.OUTPUT_JSON_DIR = Path(
            self._get_env("OUTPUT_JSON_DIR")
        )

        self.PROCESSED_JSON_DIR = Path(
            self._get_env("PROCESSED_JSON_DIR")
        )

        # Vector store
        self.CHROMA_DB_DIR = Path(
            self._get_env("CHROMA_DB_DIR")
        )

        # Models
        self.EMBED_MODEL = self._get_env(
            "EMBED_MODEL", required=False
        ) or "nomic-embed-text:latest"

        self.LLM_MODEL = self._get_env(
            "LLM_MODEL", required=False
        ) or "gemma3:1b"

        # Ollama
        self.OLLAMA_BASE_URL = self._get_env(
            "OLLAMA_BASE_URL", required=False
        ) or "http://localhost:11434"

    # --------------------------------------------------
    # Validation
    # --------------------------------------------------

    def _validate_paths(self) -> None:
        if not self.RAW_PDF_FILE.exists():
            raise FileNotFoundError(
                f"❌ RAW_PDF_FILE directory not found: {self.RAW_PDF_FILE}"
            )

        if not self.OUTPUT_JSON_DIR.exists():
            raise FileNotFoundError(
                f"❌ OUTPUT_JSON_DIR not found: {self.OUTPUT_JSON_DIR}"
            )

        if not self.PROCESSED_JSON_DIR.exists():
            raise FileNotFoundError(
                f"❌ PROCESSED_JSON_DIR not found: {self.PROCESSED_JSON_DIR}"
            )

        # Create chroma directory if missing
        self.CHROMA_DB_DIR.mkdir(parents=True, exist_ok=True)
