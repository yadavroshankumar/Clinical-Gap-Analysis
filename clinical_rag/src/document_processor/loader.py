# clinical_rag/src/document_processor/loader.py
import logging
import json
from pathlib import Path
from typing import Dict, List, Optional, Union

from ..config import config
from ..document_processor.processor import DocumentProcessor

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DocumentLoader:
    """Load and process clinical guideline documents"""

    def __init__(self):
        self.document_processor = DocumentProcessor()
        self.documents = {}

    def load_document(self, file_path: Union[str, Path]) -> str:
        """Load and process a single document"""
        file_path = Path(file_path)

        # Copy file to raw data directory if it's not already there
        if not str(file_path).startswith(str(config.raw_data_dir)):
            import shutil
            new_path = config.raw_data_dir / file_path.name
            shutil.copy(file_path, new_path)
            file_path = new_path
            logger.info(f"Copied document to {new_path}")

        # Process the document
        doc_info = self.document_processor.process_document(file_path)
        doc_id = doc_info["doc_id"]

        # Store document info
        self.documents[doc_id] = doc_info

        return doc_id

    def load_documents(self, directory: Union[str, Path]) -> List[str]:
        """Load and process all documents in a directory"""
        directory = Path(directory)

        if not directory.exists() or not directory.is_dir():
            raise ValueError(f"Invalid directory: {directory}")

        doc_ids = []

        # Process PDF and HTML files
        for file_path in directory.glob("**/*"):
            if file_path.suffix.lower() in ['.doc', '.docx', '.pdf', '.html', '.htm']:
                try:
                    doc_id = self.load_document(file_path)
                    doc_ids.append(doc_id)
                except Exception as e:
                    logger.error(f"Error processing {file_path}: {e}")

        return doc_ids

    def get_document(self, doc_id: str) -> Optional[Dict]:
        """Get document by ID"""
        if doc_id in self.documents:
            return self.documents[doc_id]

        # Try to load from processed directory
        processed_path = config.processed_data_dir / f"{doc_id}.json"

        if processed_path.exists():
            with open(processed_path, 'r', encoding='utf-8') as f:
                doc_info = json.load(f)
                self.documents[doc_id] = doc_info
                return doc_info

        return None

    def get_all_documents(self) -> List[Dict]:
        """Get all processed documents"""
        # Load any documents in the processed directory that we don't have in memory
        for file_path in config.processed_data_dir.glob("*.json"):
            doc_id = file_path.stem
            if doc_id not in self.documents:
                self.get_document(doc_id)

        return list(self.documents.values())
