# clinical_rag/tests/test_gap_analysis.py
import os
import sys
import pytest
import tempfile
from pathlib import Path
import json
import shutil

# Ensure the clinical_rag module is in the path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from clinical_rag.src.gap_analysis.analyzer import GapAnalyzer
from clinical_rag.src.retrieval_engine.engine import RetrievalEngine
from clinical_rag.src.vector_store.index import VectorStoreManager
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
    <h1>Type 2 Diabetes Management</h1>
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
        <li>HbA1c every 3-6 months with a target range of 6.5-7.0%</li>
        <li>Annual lipid profile</li>
        <li>Annual kidney function tests (eGFR and urine albumin)</li>
        <li>Annual comprehensive foot examination</li>
        <li>Annual dilated eye examination</li>
    </ul>
</body>
</html>
"""

# Sample patient data for testing
SAMPLE_PATIENT_DATA = {
    "patient_id": "P12345",
    "name": "John Doe",
    "age": 55,
    "gender": "Male",
    "condition": "Type 2 Diabetes",
    "medications": [
        {"name": "Metformin", "dosage": "500mg", "frequency": "once daily"},
        {"name": "Lisinopril", "dosage": "10mg", "frequency": "once daily"}
    ],
    "lab_tests": [
        {"name": "HbA1c", "value": "8.2", "unit": "%", "date": "2023-05-15"},
        {"name": "Fasting Glucose", "value": "142", "unit": "mg/dL", "date": "2023-05-15"},
        {"name": "Total Cholesterol", "value": "195", "unit": "mg/dL", "date": "2023-05-15"}
    ],
    "procedures": [
        {"name": "Comprehensive Foot Exam", "date": "2022-11-10", "notes": "Normal"}
    ]
}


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
    sample_html_path = test_raw_dir / "diabetes_guidelines.html"
    with open(sample_html_path, "w", encoding="utf-8") as f:
        f.write(SAMPLE_HTML)

    # Process document
    loader = DocumentLoader()
    doc_id = loader.load_document(sample_html_path)

    # Index document
    vector_store = VectorStoreManager(loader)
    vector_store.add_document(doc_id)

    # Create retrieval engine
    retrieval_engine = RetrievalEngine(vector_store)

    yield {
        "temp_dir": temp_dir,
        "sample_html_path": sample_html_path,
        "test_raw_dir": test_raw_dir,
        "test_processed_dir": test_processed_dir,
        "test_vector_db_dir": test_vector_db_dir,
        "doc_id": doc_id,
        "vector_store": vector_store,
        "retrieval_engine": retrieval_engine,
        "patient_data": SAMPLE_PATIENT_DATA
    }

    # Restore original config and clean up
    config.raw_data_dir = original_raw_dir
    config.processed_data_dir = original_processed_dir
    config.vector_db_path = original_vector_db_path
    shutil.rmtree(temp_dir)


def test_gap_analyzer_init(setup_test_environment):
    """Test gap analyzer initialization"""
    retrieval_engine = setup_test_environment["retrieval_engine"]
    gap_analyzer = GapAnalyzer(retrieval_engine)

    assert gap_analyzer.retrieval_engine is retrieval_engine
    assert gap_analyzer.vector_store_manager is retrieval_engine.vector_store_manager


def test_analyze_patient_data(setup_test_environment):
    """Test patient data analysis against guidelines"""
    retrieval_engine = setup_test_environment["retrieval_engine"]
    patient_data = setup_test_environment["patient_data"]

    gap_analyzer = GapAnalyzer(retrieval_engine)

    # Analyze patient data for diabetes
    analysis_results = gap_analyzer.analyze_patient_data(patient_data, "Type 2 Diabetes")

    # Verify analysis results structure
    assert "condition" in analysis_results
    assert analysis_results["condition"] == "Type 2 Diabetes"
    assert "guidelines_found" in analysis_results
    assert analysis_results["guidelines_found"] is True
    assert "recommendations" in analysis_results
    assert "gaps" in analysis_results
    assert "citations" in analysis_results

    # Check recommendations
    recommendations = analysis_results["recommendations"]
    assert "medications" in recommendations
    assert "lab_tests" in recommendations
    assert "procedures" in recommendations

    # Check for specific recommendations
    found_metformin = False
    for med in recommendations["medications"]:
        if "metformin" in med["name"].lower():
            found_metformin = True
            break

    assert found_metformin, "Expected to find Metformin recommendation"

    found_hba1c = False
    for test in recommendations["lab_tests"]:
        if "hba1c" in test["name"].lower():
            found_hba1c = True
            break

    assert found_hba1c, "Expected to find HbA1c test recommendation"

    # Check gaps
    gaps = analysis_results["gaps"]
    assert len(gaps) > 0

    # Expected gaps:
    # 1. Metformin dosage/frequency mismatch (guideline: twice daily, patient: once daily)
    # 2. HbA1c out of range (guideline: 6.5-7.0%, patient: 8.2%)
    # 3. Missing eye examination

    # Verify these specific gaps
    found_metformin_gap = False
    found_hba1c_gap = False
    found_eye_exam_gap = False

    for gap in gaps:
        if gap["category"] == "medication" and "metformin" in str(gap).lower():
            if gap["gap_type"] in ["dosage_mismatch", "frequency_mismatch"]:
                found_metformin_gap = True

        if gap["category"] == "lab_test" and "hba1c" in str(gap).lower():
            if gap["gap_type"] == "out_of_range":
                found_hba1c_gap = True

        if gap["category"] == "procedure" and "eye" in str(gap).lower():
            if gap["gap_type"] == "missing":
                found_eye_exam_gap = True

    assert found_metformin_gap, "Expected to find gap in Metformin dosage/frequency"
    assert found_hba1c_gap, "Expected to find gap in HbA1c control"
    assert found_eye_exam_gap, "Expected to find gap in eye examination"


def test_extract_recommendations(setup_test_environment):
    """Test extraction of recommendations from guidelines"""
    retrieval_engine = setup_test_environment["retrieval_engine"]

    gap_analyzer = GapAnalyzer(retrieval_engine)

    # Get search results for diabetes
    results, _ = retrieval_engine.search_all_documents("Type 2 Diabetes management guidelines")

    # Extract recommendations
    recommendations = gap_analyzer._extract_recommendations(results, "Type 2 Diabetes")

    # Verify recommendation structure
    assert "medications" in recommendations
    assert "lab_tests" in recommendations
    assert "procedures" in recommendations
    assert "follow_up" in recommendations
    assert "lifestyle" in recommendations

    # Check for specific recommendations
    found_metformin = False
    for med in recommendations["medications"]:
        if "metformin" in med["name"].lower():
            found_metformin = True
            # Check for dosage and frequency
            assert "dosage" in med
            assert "frequency" in med
            break

    assert found_metformin, "Expected to find Metformin recommendation"

    found_hba1c = False
    for test in recommendations["lab_tests"]:
        if "hba1c" in test["name"].lower():
            found_hba1c = True
            # Check for target range
            assert "target_range" in test
            break

    assert found_hba1c, "Expected to find HbA1c test recommendation"


def test_identify_gaps(setup_test_environment):
    """Test identification of gaps between patient data and recommendations"""
    retrieval_engine = setup_test_environment["retrieval_engine"]
    patient_data = setup_test_environment["patient_data"]

    gap_analyzer = GapAnalyzer(retrieval_engine)

    # Mock recommendations
    recommendations = {
        "medications": [
            {"name": "Metformin", "dosage": "500mg", "frequency": "twice daily"},
            {"name": "SGLT2 inhibitor", "dosage": "", "frequency": ""},
        ],
        "lab_tests": [
            {"name": "HbA1c", "frequency": "every 3-6 months", "target_range": "6.5-7.0%"},
            {"name": "Kidney function", "frequency": "annual", "target_range": ""},
        ],
        "procedures": [
            {"name": "Dilated eye examination", "frequency": "annual"},
            {"name": "Foot examination", "frequency": "annual"},
        ],
        "follow_up": [],
        "lifestyle": []
    }

    # Identify gaps
    gaps = gap_analyzer._identify_gaps(patient_data, recommendations)

    # Verify gaps were identified
    assert len(gaps) >= 3

    # Check for specific gaps
    gap_types = [(gap["category"], gap["gap_type"]) for gap in gaps]

    # Metformin frequency mismatch
    assert ("medication", "frequency_mismatch") in gap_types

    # Missing SGLT2 inhibitor
    assert ("medication", "missing") in gap_types

    # HbA1c out of range
    assert ("lab_test", "out_of_range") in gap_types

    # Missing eye examination
    assert ("procedure", "missing") in gap_types


def test_generate_gap_report(setup_test_environment):
    """Test generation of gap analysis report"""
    retrieval_engine = setup_test_environment["retrieval_engine"]
    patient_data = setup_test_environment["patient_data"]

    gap_analyzer = GapAnalyzer(retrieval_engine)

    # Analyze patient data
    analysis_results = gap_analyzer.analyze_patient_data(patient_data, "Type 2 Diabetes")

    # Generate report
    report = gap_analyzer.generate_gap_report(analysis_results)

    # Verify report structure
    assert "Gap Analysis for Type 2 Diabetes" in report

    # Check if report contains information about high, medium, and low priority gaps
    priority_sections = ["High Priority Gaps", "Medium Priority Gaps", "Low Priority Gaps"]
    found_sections = [section for section in priority_sections if section in report]

    assert len(found_sections) > 0, "Expected at least one priority section in the report"

    # Check for specific gap information
    assert "HbA1c" in report, "Expected HbA1c information in the report"
    assert "Metformin" in report, "Expected Metformin information in the report"


def test_missing_guidelines(setup_test_environment):
    """Test analyzing patient data with missing guidelines"""
    retrieval_engine = setup_test_environment["retrieval_engine"]
    patient_data = setup_test_environment["patient_data"]

    gap_analyzer = GapAnalyzer(retrieval_engine)

    # Analyze patient data for a condition without guidelines
    analysis_results = gap_analyzer.analyze_patient_data(patient_data, "Nonexistent Condition")

    # Verify analysis results
    assert "condition" in analysis_results
    assert analysis_results["condition"] == "Nonexistent Condition"
    assert "guidelines_found" in analysis_results
    assert analysis_results["guidelines_found"] is False
    assert "message" in analysis_results
    assert "No guidelines found" in analysis_results["message"]
