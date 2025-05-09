# clinical_rag/src/retrieval_engine/engine.py
import logging
from typing import Dict, List, Optional, Any, Tuple
import json
from pathlib import Path

from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.postprocessor import SimilarityPostprocessor
from llama_index.core.schema import NodeWithScore, QueryBundle

from ..config import config
from ..vector_store.index import VectorStoreManager

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RetrievalEngine:
    """Retrieval engine for clinical guidelines with citation tracking"""

    def __init__(self, vector_store_manager: Optional[VectorStoreManager] = None):
        self.vector_store_manager = vector_store_manager or VectorStoreManager()
        self.query_engines = {}

        # Similarity threshold for relevance filtering
        self.similarity_threshold = config.similarity_threshold

    def get_query_engine(self, doc_id: str) -> Optional[RetrieverQueryEngine]:
        """Get query engine for a specific document"""
        if doc_id in self.query_engines:
            return self.query_engines[doc_id]

        # Get index
        index = self.vector_store_manager.get_index(doc_id)

        if not index:
            logger.error(f"Index not found for document {doc_id}")
            return None

        # Configure retriever with parameters tuned for clinical information
        retriever = VectorIndexRetriever(
            index=index,
            similarity_top_k=10,
            vector_store_query_mode="hybrid",
        )

        # Create query engine with post-processing for better results
        query_engine = RetrieverQueryEngine.from_args(
            retriever=retriever,
            node_postprocessors=[
                SimilarityPostprocessor(similarity_cutoff=self.similarity_threshold)
            ],
        )

        self.query_engines[doc_id] = query_engine
        return query_engine

    def search_document(self, doc_id: str, query: str) -> Tuple[List[Dict], Dict]:
        """Search a specific document and track citations"""
        query_engine = self.get_query_engine(doc_id)

        if not query_engine:
            return [], {"error": f"Document {doc_id} not found"}

        # Execute query
        response = query_engine.query(query)

        # Process nodes and extract citations
        results = []
        citations = self._extract_citations(response, doc_id)

        for node_with_score in response.source_nodes:
            node = node_with_score.node
            metadata = node.metadata

            # Create result with citation information
            result = {
                "text": node.text,
                "score": node_with_score.score,
                "metadata": {
                    "doc_id": metadata.get("doc_id"),
                    "filename": metadata.get("filename"),
                    "section": metadata.get("section"),
                    "subsection": metadata.get("subsection", ""),
                    "citation_id": f"{metadata.get('doc_id')}_{metadata.get('section_idx')}_{metadata.get('subsection_idx', 0)}",
                }
            }
            results.append(result)

        return results, citations

    def search_all_documents(self, query: str) -> Tuple[List[Dict], Dict]:
        """Search across all documents and track citations"""
        all_results = []
        all_citations = {}

        # Get all indices
        indices = self.vector_store_manager.get_all_indices()

        for doc_id in indices:
            try:
                results, citations = self.search_document(doc_id, query)
                all_results.extend(results)
                all_citations.update(citations)
            except Exception as e:
                logger.error(f"Error searching document {doc_id}: {e}")

        # Sort by relevance score
        all_results.sort(key=lambda x: x["score"], reverse=True)

        # Take top results
        return all_results[:15], all_citations

    def _extract_citations(self, response, doc_id: str) -> Dict:
        """Extract citation information from response"""
        citations = {}

        for idx, node_with_score in enumerate(response.source_nodes):
            node = node_with_score.node
            metadata = node.metadata

            # Create unique citation ID
            citation_id = f"{metadata.get('doc_id')}_{metadata.get('section_idx')}_{metadata.get('subsection_idx', 0)}"

            # Get document info
            doc_info = None
            try:
                # Try to load document info from processed directory
                doc_path = config.processed_data_dir / f"{metadata.get('doc_id')}.json"
                if doc_path.exists():
                    with open(doc_path, 'r', encoding='utf-8') as f:
                        doc_info = json.load(f)
            except Exception as e:
                logger.error(f"Error loading document info: {e}")

            # Extract page numbers for PDFs if available
            page_numbers = []
            if doc_info and 'file_type' in doc_info and doc_info['file_type'] == 'pdf':
                # Here you could extract page numbers from metadata if available
                pass

            citations[citation_id] = {
                "doc_id": metadata.get("doc_id"),
                "filename": metadata.get("filename", "Unknown"),
                "section": metadata.get("section", "Unknown"),
                "subsection": metadata.get("subsection", ""),
                "source_path": metadata.get("source_path", ""),
                "relevance_score": node_with_score.score,
                "page_numbers": page_numbers,
                "text_snippet": node.text[:200] + "..." if len(node.text) > 200 else node.text,
            }

        return citations
