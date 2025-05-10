# clinical_rag/src/vector_store/index.py
import logging
import json
from typing import Dict, List, Optional, Any
from pathlib import Path

from llama_index.core import (
    VectorStoreIndex, Document, StorageContext,
    load_index_from_storage
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
import chromadb

from ..config import config
from ..document_processor.loader import DocumentLoader

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VectorStoreManager:
    """Manage vector storage for clinical guidelines"""

    def __init__(self, document_loader: Optional[DocumentLoader] = None):
        self.document_loader = document_loader or DocumentLoader()
        self.indices = {}
        self.collections = {}

        # Initialize embedding model
        self.embed_model = HuggingFaceEmbedding(
            model_name=config.embedding_model.replace("local:", "")
        )

        # Initialize persistent client
        self.chroma_client = chromadb.PersistentClient(path=config.vector_db_path)

        # Node parser for text chunking
        self.node_parser = SentenceSplitter(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            paragraph_separator="\n\n",
            secondary_chunking_regex="(?:\r?\n){1,}",
        )

        # Load existing indices
        self.get_all_indices()

    def add_document(self, doc_id: str) -> str:
        """Add a document to the vector store"""
        doc_info = self.document_loader.get_document(doc_id)

        if not doc_info:
            raise ValueError(f"Document not found: {doc_id}")

        # Create a collection for this document
        collection_name = f"clinical_guidelines_{doc_id}"
        collection = self.chroma_client.get_or_create_collection(
            name=collection_name,
            metadata={"doc_id": doc_id, "filename": doc_info["filename"]}
        )
        self.collections[doc_id] = collection

        # Process document sections into nodes
        documents = self._create_document_nodes(doc_info)

        # Create vector store
        vector_store = ChromaVectorStore(chroma_collection=collection)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)

        # Create and persist index
        persist_dir = Path(config.vector_db_path)/collection_name
        logger.info(f"Creating index for {doc_id} in {persist_dir}")
        persist_dir.mkdir(exist_ok=True)

        index = VectorStoreIndex(
            documents,
            storage_context=storage_context,
            embed_model=self.embed_model,
            show_progress=True,
        )

        # Save index to disk
        index.storage_context.persist(persist_dir=str(persist_dir))

        # Store index in memory
        self.indices[doc_id] = index

        # Save index metadata
        index_metadata = {
            "doc_id": doc_id,
            "collection_name": collection_name,
            "filename": doc_info["filename"],
            "num_nodes": len(documents),
            "persist_dir": str(persist_dir),  # Add persist_dir to metadata
        }

        metadata_path = Path(config.vector_db_path) / f"{collection_name}_metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(index_metadata, f, indent=2)

        logger.info(f"Added document {doc_id} to vector store with {len(documents)} nodes")

        return collection_name

    def get_index(self, doc_id: str):
        """Get index by document ID"""
        if doc_id in self.indices:
            return self.indices[doc_id]

        # Try to load from disk
        collection_name = f"clinical_guidelines_{doc_id}"
        persist_dir = Path(config.vector_db_path) / collection_name
        logger.info(f"Loading index for {doc_id} from disk"'')
        logger.info(f"persist_dir: {persist_dir}")

        try:
            # Check if collection exists
            collection = self.chroma_client.get_collection(collection_name)
            self.collections[doc_id] = collection

            # Create vector store
            vector_store = ChromaVectorStore(chroma_collection=collection)
            storage_context = StorageContext.from_defaults(
                vector_store=vector_store,
                persist_dir=str(Path(config.vector_db_path) / collection_name)
                                                           )

            # Load index with storage context
            index = VectorStoreIndex.from_vector_store(
                vector_store=vector_store,
                storage_context=storage_context,
                embed_model=self.embed_model,
            )

            self.indices[doc_id] = index
            return index

        except Exception as e:
            logger.error(f"Error loading index for {doc_id}: {e}")
            return None

    def get_all_indices(self) -> Dict[str, Any]:
        """Get all indices"""
        # Load all collections from disk
        collections = self.chroma_client.list_collections()
        loaded_indices = {}

        for collection_info in collections:
            collection_name = collection_info.name

            # Extract doc_id from collection name
            if collection_name.startswith("clinical_guidelines_"):
                doc_id = collection_name.replace("clinical_guidelines_", "")

                if doc_id not in self.indices:
                    try:
                        index = self.get_index(doc_id)
                        if index:
                            loaded_indices[doc_id] = index
                    except Exception as e:
                            logger.error(f"Error loading index for {doc_id}: {e}")

        # Update the instance indices with newly loaded ones
        self.indices.update(loaded_indices)
        return self.indices

    def _create_document_nodes(self, doc_info: Dict) -> List[Document]:
        """Create document nodes for indexing"""
        documents = []

        # Process main sections and subsections
        for section_idx, section in enumerate(doc_info["sections"]):
            # Add main section
            section_text = f"# {section['title']}\n\n{section['content']}"
            section_doc = Document(
                text=section_text,
                metadata={
                    "doc_id": doc_info["doc_id"],
                    "filename": doc_info["filename"],
                    "section": section["title"],
                    "section_idx": section_idx,
                    "source_path": doc_info["source_path"],
                    # "source_spans": section["source_spans"],  # Remove source_spans from metadata as it's too large
                    "span_count": len(section["source_spans"]), # Store only the count of spans if needed
                }
            )
            documents.append(section_doc)

            # Add subsections
            for subsec_idx, subsection in enumerate(section["subsections"]):
                subsection_text = f"## {subsection['title']}\n\n{subsection['content']}"
                subsection_doc = Document(
                    text=subsection_text,
                    metadata={
                        "doc_id": doc_info["doc_id"],
                        "filename": doc_info["filename"],
                        "section": section["title"],
                        "section_idx": section_idx,
                        "subsection": subsection["title"],
                        "subsection_idx": subsec_idx,
                        "source_path": doc_info["source_path"],
                        "span_count": len(subsection["source_spans"]),
                        # "source_spans": subsection["source_spans"],
                    }
                )
                documents.append(subsection_doc)

        # Process clinical entities into structured nodes
        entities = doc_info["clinical_entities"]

        # Create special nodes for structured clinical information
        if entities["conditions"]:
            conditions_text = "# Clinical Conditions\n\n"
            for condition in entities["conditions"]:
                conditions_text += f"- {condition['text']}\n"

            conditions_doc = Document(
                text=conditions_text,
                metadata={
                    "doc_id": doc_info["doc_id"],
                    "filename": doc_info["filename"],
                    "content_type": "clinical_entities",
                    "entity_type": "conditions",
                    "source_path": doc_info["source_path"],
                }
            )
            documents.append(conditions_doc)

        if entities["medications"]:
            medications_text = "# Medications\n\n"
            for med in entities["medications"]:
                medications_text += f"- {med['text']}\n"
                if "dosages" in med and med["dosages"]:
                    medications_text += "  - Dosage: "
                    medications_text += ", ".join([d["text"] for d in med["dosages"]])
                    medications_text += "\n"

            medications_doc = Document(
                text=medications_text,
                metadata={
                    "doc_id": doc_info["doc_id"],
                    "filename": doc_info["filename"],
                    "content_type": "clinical_entities",
                    "entity_type": "medications",
                    "source_path": doc_info["source_path"],
                }
            )
            documents.append(medications_doc)

        if entities["lab_tests"]:
            tests_text = "# Laboratory Tests\n\n"
            for test in entities["lab_tests"]:
                tests_text += f"- {test['text']}\n"

            tests_doc = Document(
                text=tests_text,
                metadata={
                    "doc_id": doc_info["doc_id"],
                    "filename": doc_info["filename"],
                    "content_type": "clinical_entities",
                    "entity_type": "lab_tests",
                    "source_path": doc_info["source_path"],
                }
            )
            documents.append(tests_doc)

        # Use the node parser to split into chunks
        all_nodes = []
        for doc in documents:
            nodes = self.node_parser.get_nodes_from_documents([doc])
            all_nodes.extend(nodes)

        return all_nodes

    def delete_document(self, doc_id: str) -> bool:
        """Delete a document from the vector store"""
        collection_name = f"clinical_guidelines_{doc_id}"

        try:
            self.chroma_client.delete_collection(collection_name)

            if doc_id in self.indices:
                del self.indices[doc_id]

            if doc_id in self.collections:
                del self.collections[doc_id]

            # Delete metadata file
            metadata_path = Path(config.vector_db_path) / f"{collection_name}_metadata.json"
            if metadata_path.exists():
                metadata_path.unlink()

            logger.info(f"Deleted document {doc_id} from vector store")
            return True

        except Exception as e:
            logger.error(f"Error deleting document {doc_id}: {e}")
            return False
