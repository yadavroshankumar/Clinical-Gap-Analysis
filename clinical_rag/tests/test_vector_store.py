# clinical_rag/tests/test_vector_store.py
import os
import sys
import pytest
import tempfile
from pathlib import Path
import json
import shutil

# Ensure the clinical_rag module is in the path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from clinical_rag.src.vector_store.index import VectorStoreManager
from clinical_rag.src.document_processor.loader import DocumentLoader
from clinical_rag.src.config import config

# Sample HTML content for testing
SAMPLE_HTML = """
<!DOCTYPE html>
<html>
<head>
    <title>Hypertension Management Guidelines</title>
</head>
<body>
    <h1>Hypertension Management</h1>
    <p>This guideline provides recommendations for managing hypertension.</p>

    <h2>1. Diagnosis</h2>
    <p>Hypertension is defined as blood pressure ≥ 130/80 mmHg.</p>

    <h2>2. Treatment</h2>
    <p>First-line antihypertensive medications include:</p>
    <ul>
        <li>Thiazide diuretics</li>
        <li>ACE inhibitors</li>
        <li>ARBs</li>
        <li>Calcium channel blockers</li>
    </ul>

    <h3>2.1 Medication Options</h3>
    <p>Common medications include:</p>
    <ul>
        <li>Hydrochlorothiazide 12.5-25mg once daily</li>
        <li>Lisinopril 10-40mg once daily</li>
        <li>Losartan 25-100mg once daily</li>
        <li>Amlodipine 2.5-10mg once daily</li>
    </ul>

    <h2>3. Monitoring</h2>
    <p>Regular monitoring includes:</p>
    <ul>
        <li>Blood pressure checks every 3-6 months</li>
        <li>Annual metabolic panel including electrolytes</li>
        <li>Periodic assessment of end-organ damage</li>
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
    sample_html_path = test_raw_dir / "hypertension_guidelines.html"
    with open(sample_html_path, "w", encoding="utf-8") as f:
        f.write(SAMPLE_HTML)

    # Process document
    loader = DocumentLoader()
    doc_id = loader.load_document(sample_html_path)

    yield {
        "temp_dir": temp_dir,
        "sample_html_path": sample_html_path,
        "test_raw_dir": test_raw_dir,
        "test_processed_dir": test_processed_dir,
        "test_vector_db_dir": test_vector_db_dir,
        "doc_id": doc_id
    }

    # Restore original config and clean up
    config.raw_data_dir = original_raw_dir
    config.processed_data_dir = original_processed_dir
    config.vector_db_path = original_vector_db_path
    shutil.rmtree(temp_dir)


@pytest.mark.asyncio
async def test_vector_store_init():
    """Test vector store initialization"""
    vector_store = VectorStoreManager()
    assert vector_store.indices == {}
    assert vector_store.collections == {}
    assert vector_store.embed_model is not None
    assert vector_store.chroma_client is not None
    assert vector_store.node_parser is not None


@pytest.mark.asyncio
async def test_add_document(setup_test_environment):
    """Test adding a document to the vector store"""
    vector_store = VectorStoreManager()
    doc_id = setup_test_environment["doc_id"]

    # Add document to vector store
    collection_name = vector_store.add_document(doc_id)

    # Verify collection was created
    assert collection_name is not None
    assert collection_name == f"clinical_guidelines_{doc_id}"

    # Verify index was created
    assert doc_id in vector_store.indices

    # Verify metadata file was created
    metadata_path = Path(config.vector_db_path) / f"{collection_name}_metadata.json"
    assert metadata_path.exists()

    # Check metadata content
    with open(metadata_path, "r") as f:
        metadata = json.load(f)
        assert metadata["doc_id"] == doc_id
        assert metadata["collection_name"] == collection_name
        assert metadata["num_nodes"] > 0


@pytest.mark.asyncio
async def test_get_index(setup_test_environment):
    """Test retrieving an index from the vector store"""
    vector_store = VectorStoreManager()
    doc_id = setup_test_environment["doc_id"]

    # Add document to vector store
    vector_store.add_document(doc_id)

    # Clear indices to force loading from disk
    vector_store.indices = {}

    # Get index
    index = vector_store.get_index(doc_id)

    # Verify index was loaded
    assert index is not None
    assert doc_id in vector_store.indices


@pytest.mark.asyncio
async def test_get_all_indices(setup_test_environment):
    """Test retrieving all indices from the vector store"""
    vector_store = VectorStoreManager()
    doc_id = setup_test_environment["doc_id"]

    # Add document to vector store
    vector_store.add_document(doc_id)

    # Clear indices to force loading from disk
    vector_store.indices = {}

    # Get all indices
    indices = vector_store.get_all_indices()

    # Verify indices were loaded
    assert len(indices) >= 1
    assert doc_id in indices


@pytest.mark.asyncio
async def test_delete_document(setup_test_environment):
    """Test deleting a document from the vector store"""
    vector_store = VectorStoreManager()
    doc_id = setup_test_environment["doc_id"]

    # Add document to vector store
    collection_name = vector_store.add_document(doc_id)

    # Delete document
    success = vector_store.delete_document(doc_id)

    # Verify document was deleted
    assert success
    assert doc_id not in vector_store.indices
    assert doc_id not in vector_store.collections

    # Verify metadata file was deleted
    metadata_path = Path(config.vector_db_path) / f"{collection_name}_metadata.json"
    assert not metadata_path.exists()


@pytest.mark.asyncio
async def test_create_document_nodes(setup_test_environment):
    """Test creating document nodes for indexing"""
    vector_store = VectorStoreManager()
    doc_id = setup_test_environment["doc_id"]

    # Get document info
    loader = DocumentLoader()
    doc_info = loader.get_document(doc_id)

    # Create document nodes
    nodes = vector_store._create_document_nodes(doc_info)

    # Verify nodes were created
    assert len(nodes) > 0

    # Check node metadata
    for node in nodes:
        assert "doc_id" in node.metadata
        assert node.metadata["doc_id"] == doc_id
        assert "filename" in node.metadata
        assert "source_path" in node.metadata

        # Check content
        assert node.text is not None
        assert len(node.text) > 0

        # Check if it's a section or clinical entity
        if "section" in node.metadata:
            assert "section_idx" in node.metadata

            # Check for subsection if applicable
            if "subsection" in node.metadata:
                assert "subsection_idx" in node.metadata

        if "content_type" in node.metadata and node.metadata["content_type"] == "clinical_entities":
            assert "entity_type" in node.metadata
