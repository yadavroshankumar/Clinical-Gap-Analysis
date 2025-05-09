# clinical_rag/tests/test_document_processor.py
import os
import sys
import pytest
import tempfile
from pathlib import Path
import json
import shutil

# Ensure the clinical_rag module is in the path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from clinical_rag.src.document_processor.processor import DocumentProcessor
from clinical_rag.src.document_processor.loader import DocumentLoader
from clinical_rag.src.config import config

# Sample HTML content for testing
SAMPLE_HTML = """
<!DOCTYPE html>
<html>
<head>
    <title>Diabetes Management Guidelines</title>
</head>
<body>
    <h1>Diabetes Type 2 Management</h1>
    <p>This guideline provides recommendations for managing type 2 diabetes.</p>

    <h2>1. Diagnosis</h2>
    <p>Diagnosis of type 2 diabetes is confirmed with HbA1c ≥ 6.5% or fasting plasma glucose ≥ 126 mg/dL.</p>

    <h2>2. Treatment</h2>
    <p>First-line treatment typically includes Metformin 500mg twice daily unless contraindicated.</p>

    <h3>2.1 Medication Options</h3>
    <p>Additional medications may include:</p>
    <ul>
        <li>Sulfonylureas</li>
        <li>DPP-4 inhibitors</li>
        <li>SGLT2 inhibitors</li>
        <li>GLP-1 receptor agonists</li>
    </ul>

    <h2>3. Monitoring</h2>
    <p>Regular monitoring includes:</p>
    <ul>
        <li>HbA1c every 3-6 months with a target range of 7.0-7.5%</li>
        <li>Annual lipid profile</li>
        <li>Annual kidney function tests (eGFR and urine albumin)</li>
        <li>Annual comprehensive foot examination</li>
        <li>Annual dilated eye examination</li>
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

    os.makedirs(test_raw_dir, exist_ok=True)
    os.makedirs(test_processed_dir, exist_ok=True)

    # Save original config paths
    original_raw_dir = config.raw_data_dir
    original_processed_dir = config.processed_data_dir

    # Update config for testing
    config.raw_data_dir = test_raw_dir
    config.processed_data_dir = test_processed_dir

    # Create sample HTML file
    sample_html_path = test_raw_dir / "diabetes_guidelines.html"
    with open(sample_html_path, "w", encoding="utf-8") as f:
        f.write(SAMPLE_HTML)

    yield {
        "temp_dir": temp_dir,
        "sample_html_path": sample_html_path,
        "test_raw_dir": test_raw_dir,
        "test_processed_dir": test_processed_dir
    }

    # Restore original config and clean up
    config.raw_data_dir = original_raw_dir
    config.processed_data_dir = original_processed_dir
    shutil.rmtree(temp_dir)


def test_document_processor_init():
    """Test document processor initialization"""
    processor = DocumentProcessor()
    assert processor.processed_documents == {}


def test_process_html_document(setup_test_environment):
    """Test processing an HTML document"""
    processor = DocumentProcessor()
    sample_html_path = setup_test_environment["sample_html_path"]

    # Process the document
    doc_info = processor.process_document(sample_html_path)

    # Verify basic document info
    assert "doc_id" in doc_info
    assert doc_info["filename"] == "diabetes_guidelines.html"
    assert doc_info["file_type"] == "html"

    # Verify sections were extracted
    assert "sections" in doc_info
    assert len(doc_info["sections"]) > 0

    # Verify clinical entities were extracted
    assert "clinical_entities" in doc_info

    # Check for specific entities
    entities = doc_info["clinical_entities"]

    # Should identify Metformin as a medication
    assert any("metformin" in med["text"].lower() for med in entities.get("medications", []))

    # Should identify HbA1c as a lab test
    assert any("hba1c" in test["text"].lower() for test in entities.get("lab_tests", []))


def test_document_loader(setup_test_environment):
    """Test document loader functionality"""
    loader = DocumentLoader()
    sample_html_path = setup_test_environment["sample_html_path"]

    # Load document
    doc_id = loader.load_document(sample_html_path)

    # Verify document was loaded
    assert doc_id is not None

    # Get document
    doc_info = loader.get_document(doc_id)

    # Verify document info
    assert doc_info is not None
    assert doc_info["filename"] == "diabetes_guidelines.html"

    # Get all documents
    all_docs = loader.get_all_documents()

    # Verify all documents includes the loaded document
    assert len(all_docs) >= 1
    assert any(doc["doc_id"] == doc_id for doc in all_docs)


def test_section_extraction(setup_test_environment):
    """Test section extraction from document"""
    processor = DocumentProcessor()
    sample_html_path = setup_test_environment["sample_html_path"]

    # Process the document
    doc_info = processor.process_document(sample_html_path)

    # Check sections
    sections = doc_info["sections"]

    # Verify main sections were extracted
    section_titles = [section["title"] for section in sections]

    # Should have Diagnosis, Treatment, and Monitoring sections
    assert any("Diagnosis" in title for title in section_titles)
    assert any("Treatment" in title for title in section_titles)
    assert any("Monitoring" in title for title in section_titles)

    # Check subsections
    treatment_section = next((s for s in sections if "Treatment" in s["title"]), None)
    assert treatment_section is not None

    # Should have Medication Options subsection
    assert any("Medication" in subsec["title"] for subsec in treatment_section["subsections"])


def test_clinical_entity_extraction(setup_test_environment):
    """Test clinical entity extraction"""
    processor = DocumentProcessor()
    sample_html_path = setup_test_environment["sample_html_path"]

    # Process the document
    doc_info = processor.process_document(sample_html_path)

    # Check clinical entities
    entities = doc_info["clinical_entities"]

    # Verify medications were extracted
    medications = entities.get("medications", [])
    assert len(medications) > 0
    assert any("Metformin" in med["text"] for med in medications)

    # Verify lab tests were extracted
    lab_tests = entities.get("lab_tests", [])
    assert len(lab_tests) > 0
    assert any("HbA1c" in test["text"] for test in lab_tests)

    # Verify values were extracted
    values = entities.get("values", [])
    assert len(values) > 0

    # Should have extracted 500mg dosage
    assert any("500mg" in val["text"] for val in values)
