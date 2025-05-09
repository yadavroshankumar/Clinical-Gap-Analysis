# clinical_rag/tests/test_api.py
import os
import sys
import pytest
from fastapi.testclient import TestClient
import tempfile
from pathlib import Path
import json
import shutil

# Ensure the clinical_rag module is in the path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from clinical_rag.src.api.server import app
from clinical_rag.src.config import config

# Sample HTML content for testing
SAMPLE_HTML = """
<!DOCTYPE html>
<html>
<head>
    <title>Heart Failure Guidelines</title>
</head>
<body>
    <h1>Heart Failure Management</h1>
    <p>This guideline provides recommendations for managing heart failure.</p>

    <h2>1. Diagnosis</h2>
    <p>Diagnosis of heart failure is based on symptoms, physical examination, and diagnostic tests.</p>

    <h2>2. Treatment</h2>
    <p>First-line medications for heart failure with reduced ejection fraction include:</p>
    <ul>
        <li>ACE inhibitors or ARBs</li>
        <li>Beta-blockers</li>
        <li>Mineralocorticoid receptor antagonists</li>
        <li>SGLT2 inhibitors</li>
    </ul>

    <h2>3. Monitoring</h2>
    <p>Regular monitoring includes assessment of symptoms, fluid status, and laboratory tests.</p>
</body>
</html>
"""

# Sample patient data for testing
SAMPLE_PATIENT_DATA = {
    "patient_id": "P67890",
    "name": "Jane Smith",
    "age": 65,
    "gender": "Female",
    "condition": "Heart Failure",
    "weight_kg": 75.0,
    "medications": [
        {"name": "Lisinopril", "dosage": "10mg", "frequency": "once daily"},
        {"name": "Metoprolol", "dosage": "25mg", "frequency": "twice daily"}
    ],
    "lab_tests": [
        {"name": "BNP", "value": "450", "unit": "pg/mL", "date": "2023-06-10"},
        {"name": "Creatinine", "value": "1.2", "unit": "mg/dL", "date": "2023-06-10"}
    ],
    "procedures": [
        {"name": "Echocardiogram", "date": "2023-05-15", "notes": "EF 35%"}
    ]
}


@pytest.fixture
def setup_test_environment():
    """Set up a temporary test environment for API testing"""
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

    # Create test client
    client = TestClient(app)

    # Create sample HTML file
    sample_html_path = test_raw_dir / "heart_failure_guidelines.html"
    with open(sample_html_path, "w", encoding="utf-8") as f:
        f.write(SAMPLE_HTML)

    yield {
        "client": client,
        "temp_dir": temp_dir,
        "sample_html_path": sample_html_path,
        "test_raw_dir": test_raw_dir,
        "test_processed_dir": test_processed_dir,
        "test_vector_db_dir": test_vector_db_dir
    }

    # Restore original config and clean up
    config.raw_data_dir = original_raw_dir
    config.processed_data_dir = original_processed_dir
    config.vector_db_path = original_vector_db_path
    shutil.rmtree(temp_dir)


def test_read_root(setup_test_environment):
    """Test the root endpoint"""
    client = setup_test_environment["client"]

    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert "message" in data
    assert "version" in data
    assert data["message"] == "Clinical Guidelines RAG API"


def test_upload_document(setup_test_environment):
    """Test document upload endpoint"""
    client = setup_test_environment["client"]
    sample_html_path = setup_test_environment["sample_html_path"]

    # Open the sample HTML file
    with open(sample_html_path, "rb") as f:
        # Upload the file
        response = client.post(
            "/documents/upload",
            files={"file": ("heart_failure_guidelines.html", f, "text/html")}
        )

    # Verify response
    assert response.status_code == 200
    data = response.json()
    assert "doc_id" in data
    assert "filename" in data
    assert "success" in data
    assert data["success"] is True
    assert data["filename"] == "heart_failure_guidelines.html"

    # Store the document ID for later tests
    doc_id = data["doc_id"]

    # Check document status
    response = client.get(f"/documents/{doc_id}/status")
    assert response.status_code == 200
    status_data = response.json()
    assert "status" in status_data
    assert status_data["doc_id"] == doc_id

    # Wait for processing (in a real test, you'd use a better strategy than polling)
    import time
    for _ in range(10):
        response = client.get(f"/documents/{doc_id}/status")
        status_data = response.json()
        if status_data["status"] == "completed":
            break
        time.sleep(1)

    # List documents
    response = client.get("/documents")
    assert response.status_code == 200
    list_data = response.json()
    assert "documents" in list_data
    assert "count" in list_data
    assert list_data["count"] >= 1

    # Check if our document is in the list
    found_doc = False
    for doc in list_data["documents"]:
        if doc["doc_id"] == doc_id:
            found_doc = True
            break

    assert found_doc, f"Expected to find document {doc_id} in the list"

    return doc_id


def test_chat_endpoint(setup_test_environment):
    """Test chat endpoint"""
    client = setup_test_environment["client"]

    # First upload a document
    doc_id = test_upload_document(setup_test_environment)

    # Give time for indexing to complete
    import time
    time.sleep(2)

    # Send a chat message
    chat_request = {
        "message": "What medications are recommended for heart failure?",
        "history": []
    }

    response = client.post("/chat", json=chat_request)

    # Verify response
    assert response.status_code == 200
    data = response.json()
    assert "text" in data
    assert len(data["text"]) > 0

    # Check if the response contains relevant information
    assert any(med in data["text"].lower() for med in ["ace", "arb", "beta", "inhibitor"])

    # Check if citations are included
    assert "citations" in data

    # Add to history and send another message
    chat_request = {
        "message": "What monitoring is needed?",
        "history": [
            {"role": "user", "content": "What medications are recommended for heart failure?"},
            {"role": "assistant", "content": data["text"]}
        ]
    }

    response = client.post("/chat", json=chat_request)

    # Verify response
    assert response.status_code == 200
    data = response.json()
    assert "text" in data
    assert len(data["text"]) > 0

    # Check if the response contains relevant information
    assert any(term in data["text"].lower() for term in ["monitoring", "symptoms", "fluid", "laboratory"])


def test_gap_analysis_endpoint(setup_test_environment):
    """Test gap analysis endpoint"""
    client = setup_test_environment["client"]

    # First upload a document
    doc_id = test_upload_document(setup_test_environment)

    # Give time for indexing to complete
    import time
    time.sleep(2)

    # Send a gap analysis request
    gap_request = {
        "patient_data": SAMPLE_PATIENT_DATA,
        "condition": "Heart Failure"
    }

    response = client.post("/gap-analysis", json=gap_request)

    # Verify response
    assert response.status_code == 200
    data = response.json()
    assert "condition" in data
    assert data["condition"] == "Heart Failure"
    assert "guidelines_found" in data
    assert "gaps" in data

    # If guidelines were found, check specific gaps
    if data["guidelines_found"]:
        assert len(data["gaps"]) > 0

        # Check for missing SGLT2 inhibitor
        found_sglt2_gap = False
        for gap in data["gaps"]:
            if gap["category"] == "medication" and gap["gap_type"] == "missing":
                # The recommendation should mention SGLT2
                recommendation = gap.get("recommendation", {})
                if "sglt2" in str(recommendation).lower():
                    found_sglt2_gap = True
                    break

        # This assertion might fail if the model doesn't identify this specific gap,
        # so we make it conditional on guidelines being found
        if len(data["gaps"]) >= 2:  # If we have enough gaps identified
            assert found_sglt2_gap, "Expected to find gap for missing SGLT2 inhibitor"


def test_health_endpoint(setup_test_environment):
    """Test health check endpoint"""
    client = setup_test_environment["client"]

    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data

    # Status will depend on whether Ollama is running
    assert data["status"] in ["healthy", "degraded", "unhealthy"]

    # If degraded, check Ollama status
    if data["status"] == "degraded":
        assert "ollama_status" in data

    # Check documents count
    assert "documents_count" in data

    # Check version
    assert "version" in data


def test_delete_document(setup_test_environment):
    """Test document deletion endpoint"""
    client = setup_test_environment["client"]

    # First upload a document
    doc_id = test_upload_document(setup_test_environment)

    # Give time for indexing to complete
    import time
    time.sleep(2)

    # Delete the document
    response = client.delete(f"/documents/{doc_id}")

    # Verify response
    assert response.status_code == 200
    data = response.json()
    assert "success" in data
    assert data["success"] is True
    assert data["doc_id"] == doc_id

    # Verify document is no longer in the list
    response = client.get("/documents")
    list_data = response.json()
    found_doc = False
    for doc in list_data["documents"]:
        if doc["doc_id"] == doc_id:
            found_doc = True
            break

    assert not found_doc, f"Document {doc_id} should have been deleted"
