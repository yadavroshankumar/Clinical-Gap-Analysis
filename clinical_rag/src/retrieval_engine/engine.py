# clinical_rag/src/retrieval_engine/engine.py
import logging
from typing import Dict, List, Optional, Any, Tuple
import json
from pathlib import Path

from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.postprocessor import SimilarityPostprocessor
from llama_index.core.schema import NodeWithScore, QueryBundle
from llama_index.core.response_synthesizers import ResponseMode, get_response_synthesizer
from llama_index.llms.ollama import Ollama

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

        # Initialize Ollama LLM
        self.ollama_llm = Ollama(
            model=config.model_name,
            base_url=config.ollama_api_url.replace("/api", ""),
            temperature=0.1,
        )

    def get_query_engine(self, doc_id: str) -> Optional[RetrieverQueryEngine]:
        """Get query engine for a specific document"""
        if doc_id in self.query_engines:
            return self.query_engines[doc_id]

        try:
            # Get index
            index = self.vector_store_manager.get_index(doc_id)
            if not index:
                logger.error(f"Index not found for document {doc_id}")
                return None

            # Configure retriever with parameters tuned for clinical information
            retriever = VectorIndexRetriever(
                index=index,
                similarity_top_k=10,
                vector_store_query_mode="hybrid",  # Avoid hybrid search if causing issues
            )

            # Create a response synthesizer with the Ollama LLM
            response_synthesizer = get_response_synthesizer(
                llm=self.ollama_llm,
                response_mode="refine",  # Use refine mode for better comprehensiveness
            )

            # Create query engine with post-processing for better results
            # Use the Ollama LLM explicitly instead of relying on defaults
            query_engine = RetrieverQueryEngine.from_args(
                retriever=retriever,
                node_postprocessors=[
                    SimilarityPostprocessor(similarity_cutoff=self.similarity_threshold)
                ],
                llm=self.ollama_llm,  # Use our Ollama LLM
                response_synthesizer=response_synthesizer,  # Use our custom synthesizer
            )

            self.query_engines[doc_id] = query_engine
            return query_engine

        except Exception as e:
            logger.error(f"Error creating query engine for {doc_id}: {e}")
            return None

    def search_document(self, doc_id: str, query: str) -> Tuple[List[Dict], Dict]:
        """Search a specific document and track citations"""
        try:
            query_engine = self.get_query_engine(doc_id)

            if not query_engine:
                logger.error(f"Document {doc_id} not found")
                return [], {"error": f"Document {doc_id} not found"}

            # First try to use the query engine
            try:
                # Execute query directly on retriever to avoid LLM synthesis
                retriever = query_engine._retriever
                nodes = retriever.retrieve(query)

                # Process nodes and extract citations
                results = []
                citations = {}

                for node_with_score in nodes:
                    node = node_with_score.node
                    metadata = node.metadata

                    # Create unique citation ID
                    citation_id = f"{metadata.get('doc_id')}_{metadata.get('section_idx')}_{metadata.get('subsection_idx', 0)}"

                    # Create result with citation information
                    result = {
                        "text": node.text,
                        "score": node_with_score.score,
                        "metadata": {
                            "doc_id": metadata.get("doc_id"),
                            "filename": metadata.get("filename"),
                            "section": metadata.get("section"),
                            "subsection": metadata.get("subsection", ""),
                            "citation_id": citation_id,
                        }
                    }
                    results.append(result)

                    # Add citation information
                    citations[citation_id] = {
                        "doc_id": metadata.get("doc_id"),
                        "filename": metadata.get("filename", "Unknown"),
                        "section": metadata.get("section", "Unknown"),
                        "subsection": metadata.get("subsection", ""),
                        "source_path": metadata.get("source_path", ""),
                        "relevance_score": node_with_score.score,
                        "text_snippet": node.text[:200] + "..." if len(node.text) > 200 else node.text,
                    }

                return results, citations

            except Exception as e:
                logger.error(f"Error using retriever: {e}")
                # If retriever fails, fall back to simple retrieval
                logger.info(f"No results found for document {doc_id}")
                return [], {}

        except Exception as e:
            logger.error(f"Error searching document {doc_id}: {e}")
            return [], {"error": str(e)}

    def search_all_documents(self, query: str) -> Tuple[List[Dict], Dict]:
        """Search across all documents and track citations"""
        all_results = []
        all_citations = {}

        # Get all indices
        indices = self.vector_store_manager.get_all_indices()

        if not indices:
            logger.warning("No indexed documents found")
            return [], {}

        # Search each document
        for doc_id in indices:
            try:
                results, citations = self.search_document(doc_id, query)
                logger.info(f"Found {len(results)} results for document {doc_id}")
                logger.info(f"Found {len(citations)} citations for document {doc_id}")
                all_results.extend(results)
                all_citations.update(citations)

            except Exception as e:
                logger.error(f"Error searching document {doc_id}: {e}")

        # Sort by relevance score
        all_results.sort(key=lambda x: x["score"], reverse=True)

        # Take top results
        return all_results[:15], all_citations