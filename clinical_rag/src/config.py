# clinical_rag/src/config.py
import os
from pathlib import Path
from dotenv import load_dotenv
from pydantic import BaseModel

# Load environment variables
load_dotenv()

# Base paths
ROOT_DIR = Path(__file__).parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"


class Config(BaseModel):
    # LLM Configuration
    ollama_api_url: str = os.getenv("OLLAMA_API_URL", "http://localhost:11434/api")
    model_name: str = os.getenv("MODEL_NAME", "gemma3:1b")  # gemma3:1b deepseek-r1:1.5b

    # Vector DB Configuration
    vector_db_path: str = os.getenv("VECTOR_DB_PATH", str(DATA_DIR / "vector_db"))
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "local:BAAI/bge-small-en-v1.5")

    # Document Processing
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "512"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "50"))

    # Server Configuration
    host: str = os.getenv("HOST", "localhost")
    port: int = int(os.getenv("PORT", "8000"))

    # Gap Analysis
    similarity_threshold: float = float(os.getenv("SIMILARITY_THRESHOLD", "0.85"))

    # Paths
    raw_data_dir: Path = RAW_DATA_DIR
    processed_data_dir: Path = PROCESSED_DATA_DIR

    # Ensure directories exist
    def create_directories(self):
        os.makedirs(self.raw_data_dir, exist_ok=True)
        os.makedirs(self.processed_data_dir, exist_ok=True)
        os.makedirs(self.vector_db_path, exist_ok=True)


# Create singleton config instance
config = Config()
config.create_directories()
