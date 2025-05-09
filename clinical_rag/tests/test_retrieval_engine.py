# clinical_rag/tests/test_retrieval_engine.py
import os
import sys
import pytest
import tempfile
from pathlib import Path
import json
import shutil

# Ensure the clinical_rag module is in the path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from clinical_rag.src.retrieval_engine.engine import RetrievalEngine
from clinical_rag.src.retrieval_engine.citations import CitationTracker
from clinical_rag.src.vector_store.index import VectorStoreManager
from clinical_rag.src.document_processor.loader import DocumentLoader
from clinical_rag.src.config import config

# Sample HTML content for testing
SAMPLE_HTML = """
<!DOCTYPE html>
<html>
<head>
    <title>Asthma Management Guidelines</title>
</head>
<body>
    <h1>Asthma Management</h1>
    <p>This guideline provides recommendations for managing asthma.</p>

    <h2>1. Diagnosis</h2>
    <p>Diagnosis of asthma is based on symptoms and lung function tests.</p>

    <h2>2. Treatment</h2>
    <p>Stepwise approach to asthma management:</p>

    <h3>2.1 Mild Asthma</h3>
    <p>For mild asthma, use Short-Acting Beta Agonists (SABA) like albuterol as needed.</p>

    <h3>2.2 Moderate Asthma</h3>
    <p>For moderate asthma, add low-dose Inhaled Corticosteroids (ICS) like fluticasone 100-250mcg twice daily.</p>

    <h3>2.3 Severe Asthma</h3>
    <p>For severe asthma, use high-dose ICS plus Long-Acting Beta Agonists (LABA) like salmeterol.</p>

    <h2>3. Monitoring</h2>
    <p>Regular monitoring includes:</p>
    <ul>
        <li>Spirometry every 1-2 years</li>
        <li>Assessment of symptoms using Asthma Control Test (ACT)</li>
        <li>Monitoring of exacerbations and medication use</li>
    </ul>
</body>
</html>
"""


@pytest.fixture
def setup_test_environment():
    """Set up a temporary test environment with a sample HTML file"""
    # Create temp directory
    temp_dir = tempfile.mkdtemp()

    # Create test data directories
    test_raw_dir = Path(temp_dir) / "raw"
    test_processed_dir = Path(temp_dir) / "processed"
    test_vector_db_dir = Path(temp_dir) / "vector_db"

    os.makedirs(test_raw_dir, exist_ok=True)
    os.makedirs(test_processed_dir, exist_ok=True)
    os.makedirs(test_vector_db_dir, exist_ok=True)

    # Save original config paths
    original_raw_dir = config.raw_data_dir
    original_processed_dir = config.processed_data_dir
    original_vector_db_path = config.vector_db_path

    # Update config for testing
    config.raw_data_dir = test_raw_dir
    config.processed_data_dir = test_processed_dir
    config.vector_db_path = str(test_vector_db_dir)

    # Create sample HTML file
    sample_html_path = test_raw_dir / "asthma_guidelines.html"
    with open(sample_html_path, "w", encoding="utf-8") as f:
        f.write(SAMPLE_HTML)

    # Process document
    loader = DocumentLoader()
    doc_id = loader.load_document(sample_html_path)

    # Index document
    vector_store = VectorStoreManager(loader)
    vector_store.add_document(doc_id)

    yield {
        "temp_dir": temp_dir,
        "sample_html_path": sample_html_path,
        "test_raw_dir": test_raw_dir,
        "test_processed_dir": test_processed_dir,
        "test_vector_db_dir": test_vector_db_dir,
        "doc_id": doc_id,
        "vector_store": vector_store
    }

    # Restore original config and clean up
    config.raw_data_dir = original_raw_dir
    config.processed_data_dir = original_processed_dir
    config.vector_db_path = original_vector_db_path
    shutil.rmtree(temp_dir)


def test_retrieval_engine_init(setup_test_environment):
    """Test retrieval engine initialization"""
    vector_store = setup_test_environment["vector_store"]
    retrieval_engine = RetrievalEngine(vector_store)

    assert retrieval_engine.vector_store_manager is vector_store
    assert retrieval_engine.query_engines == {}
    assert retrieval_engine.similarity_threshold == config.similarity_threshold


def test_get_query_engine(setup_test_environment):
    """Test getting a query engine for a document"""
    vector_store = setup_test_environment["vector_store"]
    doc_id = setup_test_environment["doc_id"]

    retrieval_engine = RetrievalEngine(vector_store)
    query_engine = retrieval_engine.get_query_engine(doc_id)

    # Verify query engine was created
    assert query_engine is not None
    assert doc_id in retrieval_engine.query_engines

    # Get the same query engine again (should be cached)
    query_engine2 = retrieval_engine.get_query_engine(doc_id)
    assert query_engine is query_engine2


def test_search_document(setup_test_environment):
    """Test searching a specific document"""
    vector_store = setup_test_environment["vector_store"]
    doc_id = setup_test_environment["doc_id"]

    retrieval_engine = RetrievalEngine(vector_store)

    # Search for asthma treatment
    results, citations = retrieval_engine.search_document(doc_id, "What is the treatment for moderate asthma?")

    # Verify results were returned
    assert len(results) > 0

    # Check result content
    found_moderate_asthma = False
    for result in results:
        # Check for information about moderate asthma
        if "moderate asthma" in result["text"].lower():
            found_moderate_asthma = True
            break

    assert found_moderate_asthma, "Expected to find information about moderate asthma"

    # Check citation information
    assert len(citations) > 0

    # Check citation attributes
    for citation_id, citation in citations.items():
        assert "doc_id" in citation
        assert citation["doc_id"] == doc_id
        assert "section" in citation
        assert "text_snippet" in citation
        assert len(citation["text_snippet"]) > 0


def test_search_all_documents(setup_test_environment):
    """Test searching across all documents"""
    vector_store = setup_test_environment["vector_store"]

    retrieval_engine = RetrievalEngine(vector_store)

    # Search for asthma medication
    results, citations = retrieval_engine.search_all_documents("What medications are used for asthma?")

    # Verify results were returned
    assert len(results) > 0

    # Check result content
    found_medications = False
    for result in results:
        # Check for information about asthma medications
        if any(med in result["text"].lower() for med in ["albuterol", "fluticasone", "salmeterol", "corticosteroids"]):
            found_medications = True
            break

    assert found_medications, "Expected to find information about asthma medications"

    # Check citation information
    assert len(citations) > 0


def test_citation_tracker():
    """Test citation tracker functionality"""
    citation_tracker = CitationTracker()

    # Add a citation
    citation_data = {
        "doc_id": "test_doc",
        "filename": "test_file.html",
        "section": "Test Section",
        "subsection": "Test Subsection",
        "text_snippet": "This is a test snippet",
        "relevance_score": 0.95,
    }

    citation_id = citation_tracker.add_citation(citation_data)

    # Verify citation was added
    assert citation_id in citation_tracker.citations
    assert citation_tracker.get_citation(citation_id) == citation_data

    # Add multiple citations
    citations_dict = {
        "cit1": {"doc_id": "doc1", "section": "Section 1", "text_snippet": "Snippet 1"},
        "cit2": {"doc_id": "doc2", "section": "Section 2", "text_snippet": "Snippet 2"},
    }

    citation_mapping = citation_tracker.add_citations(citations_dict)

    # Verify citations were added
    assert len(citation_tracker.get_all_citations()) == 3

    # Test formatting citations in text
    text_with_citations = "This is from [[cit1]] and this is from [[cit2]]."
    formatted_text = citation_tracker.format_citations(text_with_citations, citation_mapping)

    # Verify citations were formatted
    assert "[Section 1](cit1)" in formatted_text
    assert "[Section 2](cit2)" in formatted_text

    # Test generating citation list
    citation_list = citation_tracker.generate_citation_list()

    # Verify citation list was generated
    assert "## References" in citation_list
    assert "**cit1**: doc1" in citation_list
    assert "**cit2**: doc2" in citation_list

    # Test formatting response with citations
    response_text = "Asthma medications include beta agonists."
    retrieved_results = [
        {
            "text": "For mild asthma, use Short-Acting Beta Agonists (SABA) like albuterol as needed.",
            "metadata": {
                "citation_id": "test_doc_2_1",
                "doc_id": "test_doc",
                "filename": "asthma_guide.html",
                "section": "Treatment",
                "subsection": "Mild Asthma",
            }
        }
    ]

    formatted_response = citation_tracker.format_response_with_citations(response_text, retrieved_results)

    # Verify response was formatted with citations
    assert "## References" in formatted_response

    # Clear citations
    citation_tracker.clear_citations()

    # Verify citations were cleared
    assert len(citation_tracker.get_all_citations()) == 0
