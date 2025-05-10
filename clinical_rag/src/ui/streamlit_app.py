# clinical_rag/src/ui/streamlit_app.py
import streamlit as st
import os
import json
import time
import requests
from typing import Dict, List, Optional, Any
import pandas as pd
from pathlib import Path
import io

# Set page configuration
st.set_page_config(
    page_title="Clinical Guidelines RAG System",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# API configuration
API_URL = os.environ.get("CLINICAL_RAG_API_URL", "http://localhost:8000")

# Session state initialization
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "documents" not in st.session_state:
    st.session_state.documents = []

if "patient_data" not in st.session_state:
    st.session_state.patient_data = {}

if "active_tab" not in st.session_state:
    st.session_state.active_tab = "Chat"


# Helper functions
def fetch_documents():
    """Fetch the list of documents from the API"""
    try:
        response = requests.get(f"{API_URL}/documents")
        if response.status_code == 200:
            data = response.json()
            st.session_state.documents = data["documents"]
            return data["documents"]
        else:
            st.error(f"Error fetching documents: {response.text}")
            return []
    except Exception as e:
        st.error(f"Error connecting to API: {e}")
        return []


def send_chat_message(message, patient_data=None):
    """Send a chat message to the API"""
    try:
        payload = {
            "message": message,
            "history": [{"role": msg["role"], "content": msg["content"]} for msg in st.session_state.chat_history],
        }

        if patient_data:
            payload["patient_data"] = patient_data

        response = requests.post(f"{API_URL}/chat", json=payload)

        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"Error from API: {response.text}")
            return {"text": f"Error: {response.text}", "error": True}
    except Exception as e:
        st.error(f"Error connecting to API: {e}")
        return {"text": f"Error connecting to API: {e}", "error": True}


def upload_document(file):
    """Upload a document to the API"""
    try:
        files = {"file": (file.name, file, "application/octet-stream")}
        response = requests.post(f"{API_URL}/documents/upload", files=files)

        if response.status_code == 200:
            data = response.json()
            st.success(f"Document uploaded: {data['filename']}")
            return data
        else:
            st.error(f"Error uploading document: {response.text}")
            return None
    except Exception as e:
        st.error(f"Error connecting to API: {e}")
        return None


def delete_document(doc_id):
    """Delete a document from the API"""
    try:
        response = requests.delete(f"{API_URL}/documents/{doc_id}")

        if response.status_code == 200:
            st.success(f"Document deleted")
            return True
        else:
            st.error(f"Error deleting document: {response.text}")
            return False
    except Exception as e:
        st.error(f"Error connecting to API: {e}")
        return False


def check_document_status(doc_id):
    """Check the processing status of a document"""
    try:
        response = requests.get(f"{API_URL}/documents/{doc_id}/status")

        if response.status_code == 200:
            return response.json()["status"]
        else:
            return "error"
    except Exception as e:
        return "error"


def perform_gap_analysis(patient_data, condition):
    """Perform gap analysis"""
    try:
        payload = {
            "patient_data": patient_data,
            "condition": condition,
        }

        response = requests.post(f"{API_URL}/gap-analysis", json=payload)

        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"Error from API: {response.text}")
            return {"error": response.text}
    except Exception as e:
        st.error(f"Error connecting to API: {e}")
        return {"error": str(e)}


def check_api_health():
    """Check if the API is running"""
    try:
        response = requests.get(f"{API_URL}/health")
        if response.status_code == 200:
            return response.json()
        else:
            return {"status": "unhealthy", "error": f"Status code: {response.status_code}"}
    except Exception as e:
        return {"status": "unhealthy", "error": str(e)}


# UI Components
def render_header():
    """Render the app header"""
    col1, col2 = st.columns([1, 3])

    with col1:
        st.image("https://cdn-icons-png.flaticon.com/512/4320/4320371.png", width=100)

    with col2:
        st.title("Clinical Guidelines RAG System")
        st.markdown("Upload clinical guidelines and chat with them using DeepSeek-r1 LLM")


def render_sidebar():
    """Render the sidebar"""
    st.sidebar.title("Navigation")

    # Navigation
    tabs = ["Chat", "Documents", "Patient Data", "Gap Analysis", "Settings"]
    active_tab = st.sidebar.radio("Select Tab", tabs, index=tabs.index(st.session_state.active_tab))
    st.session_state.active_tab = active_tab

    # API Status
    st.sidebar.markdown("---")
    st.sidebar.subheader("API Status")

    health = check_api_health()
    status = health.get("status", "unknown")

    if status == "healthy":
        st.sidebar.success("API is running")
    elif status == "degraded":
        st.sidebar.warning("API is degraded")
        st.sidebar.write(f"Issue: {health.get('error', 'Unknown issue')}")
    else:
        st.sidebar.error("API is not running")
        st.sidebar.write(f"Error: {health.get('error', 'Unknown error')}")

    ollama_status = health.get("ollama_status", "unknown")
    if ollama_status == "connected":
        st.sidebar.success("Ollama is connected")
    else:
        st.sidebar.error("Ollama is not connected")
        st.sidebar.write("Make sure Ollama is running with 'ollama serve'")
        st.sidebar.write("and DeepSeek-r1 model is pulled with 'ollama pull deepseek-r1'")

    # Document count
    if "documents_count" in health:
        st.sidebar.write(f"Documents: {health['documents_count']}")

    # App version
    st.sidebar.markdown("---")
    st.sidebar.caption(f"Version: {health.get('version', '1.0.0')}")


def render_chat_tab():
    """Render the chat interface"""
    st.header("Chat with Clinical Guidelines")

    # Check if documents have been uploaded
    if not st.session_state.documents:
        documents = fetch_documents()
        if not documents:
            st.warning("No clinical guidelines uploaded. Please upload documents in the Documents tab.")
            return

    # Display chat history
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Input area
    message = st.chat_input("Ask about clinical guidelines...")

    if message:
        # Display user message
        with st.chat_message("user"):
            st.markdown(message)

        # Add to history
        st.session_state.chat_history.append({"role": "user", "content": message})

        # Get assistant response with a spinner
        with st.spinner("Thinking..."):
            response = send_chat_message(message,
                                         st.session_state.patient_data if st.session_state.patient_data else None)

        # Display assistant response
        with st.chat_message("assistant"):
            st.markdown(response["text"])

        # Add to history
        st.session_state.chat_history.append({"role": "assistant", "content": response["text"]})

        # Show citations if available
        if "citations" in response and response["citations"]:
            with st.expander("View Citations", expanded=False):
                for citation_id, citation in response["citations"].items():
                    st.markdown(
                        f"**{citation_id}**: {citation.get('filename', 'Unknown')} - *{citation.get('section', 'Unknown')}*")
                    st.markdown(f"*Snippet*: {citation.get('text_snippet', '')}")

    # Clear chat button
    if st.button("Clear Chat"):
        st.session_state.chat_history = []
        st.rerun()


def render_documents_tab():
    """Render the documents management interface"""
    st.header("Manage Clinical Guidelines")

    # Document upload section
    st.subheader("Upload Clinical Guidelines")

    uploaded_file = st.file_uploader(
        "Upload clinical guidelines (Word, PDF or HTML)",
        type=["pdf", "html", "htm", "docx", "doc"],
        help="Upload clinical guidelines in PDF or HTML format"
    )

    if uploaded_file is not None:
        if st.button("Process Document"):
            with st.spinner("Uploading document..."):
                upload_document(uploaded_file)
                time.sleep(1)  # Give the API time to process
                fetch_documents()  # Refresh the document list

    # Document list section
    st.subheader("Uploaded Documents")

    # Refresh documents
    documents = fetch_documents()

    if not documents:
        st.info("No documents uploaded yet.")
    else:
        # Display documents in a table
        doc_data = []
        for doc in documents:
            doc_data.append({
                "Document ID": doc["doc_id"],
                "Filename": doc["filename"],
                "Status": doc.get("processing_status", "unknown"),
                # Add more fields as needed
            })

        doc_df = pd.DataFrame(doc_data)
        st.dataframe(doc_df, use_container_width=True)

        # Document management
        st.subheader("Document Management")

        # Select document
        selected_doc_id = st.selectbox(
            "Select document",
            options=[doc["doc_id"] for doc in documents],
            format_func=lambda x: next((doc["filename"] for doc in documents if doc["doc_id"] == x), x)
        )

        if selected_doc_id:
            # Get selected document
            selected_doc = next((doc for doc in documents if doc["doc_id"] == selected_doc_id), None)

            if selected_doc:
                # Display document details
                st.json(selected_doc)

                # Delete document button
                if st.button("Delete Document"):
                    with st.spinner("Deleting document..."):
                        if delete_document(selected_doc_id):
                            st.success(f"Document deleted: {selected_doc['filename']}")
                            time.sleep(1)  # Give the API time to process
                            fetch_documents()  # Refresh the document list
                            st.rerun()


def render_patient_data_tab():
    """Render the patient data management interface"""
    st.header("Patient Data Management")

    # Patient data editor
    st.subheader("Edit Patient Data")

    # Patient basic info
    with st.expander("Patient Information", expanded=True):
        col1, col2 = st.columns(2)

        with col1:
            patient_id = st.text_input("Patient ID", value=st.session_state.patient_data.get("patient_id", "P12345"))
            name = st.text_input("Name", value=st.session_state.patient_data.get("name", "Jane Doe"))
            age = st.number_input("Age", min_value=0, max_value=120, value=st.session_state.patient_data.get("age", 45))

        with col2:
            gender = st.selectbox(
                "Gender",
                options=["Male", "Female", "Other"],
                index=1 if st.session_state.patient_data.get("gender") == "Female" else 0
            )
            condition = st.text_input("Primary Condition",
                                      value=st.session_state.patient_data.get("condition", "Type 2 Diabetes"))
            weight_kg = st.number_input("Weight (kg)", min_value=0.0, max_value=300.0,
                                        value=st.session_state.patient_data.get("weight_kg", 70.0))

    # Medications
    with st.expander("Medications", expanded=True):
        st.subheader("Current Medications")

        medications = st.session_state.patient_data.get("medications", [])

        # Display existing medications in a table
        if medications:
            med_df = pd.DataFrame(medications)
            st.dataframe(med_df, use_container_width=True)

        # Add new medication
        st.subheader("Add Medication")

        med_col1, med_col2, med_col3 = st.columns(3)

        with med_col1:
            new_med_name = st.text_input("Medication Name")

        with med_col2:
            new_med_dosage = st.text_input("Dosage (e.g., 500mg)")

        with med_col3:
            new_med_frequency = st.text_input("Frequency (e.g., twice daily)")

        if st.button("Add Medication"):
            if new_med_name:
                medications.append({
                    "name": new_med_name,
                    "dosage": new_med_dosage,
                    "frequency": new_med_frequency,
                })
                st.session_state.patient_data["medications"] = medications
                st.success(f"Added medication: {new_med_name}")
                st.rerun()

    # Lab Tests
    with st.expander("Laboratory Tests", expanded=True):
        st.subheader("Lab Test Results")

        lab_tests = st.session_state.patient_data.get("lab_tests", [])

        # Display existing lab tests in a table
        if lab_tests:
            lab_df = pd.DataFrame(lab_tests)
            st.dataframe(lab_df, use_container_width=True)

        # Add new lab test
        st.subheader("Add Lab Test")

        lab_col1, lab_col2, lab_col3 = st.columns(3)

        with lab_col1:
            new_lab_name = st.text_input("Test Name")

        with lab_col2:
            new_lab_value = st.text_input("Value")

        with lab_col3:
            new_lab_unit = st.text_input("Unit")

        new_lab_date = st.date_input("Test Date")

        if st.button("Add Lab Test"):
            if new_lab_name:
                lab_tests.append({
                    "name": new_lab_name,
                    "value": new_lab_value,
                    "unit": new_lab_unit,
                    "date": new_lab_date.isoformat(),
                })
                st.session_state.patient_data["lab_tests"] = lab_tests
                st.success(f"Added lab test: {new_lab_name}")
                st.rerun()

    # Procedures
    with st.expander("Procedures", expanded=True):
        st.subheader("Procedures & Interventions")

        procedures = st.session_state.patient_data.get("procedures", [])

        # Display existing procedures in a table
        if procedures:
            proc_df = pd.DataFrame(procedures)
            st.dataframe(proc_df, use_container_width=True)

        # Add new procedure
        st.subheader("Add Procedure")

        proc_col1, proc_col2 = st.columns(2)

        with proc_col1:
            new_proc_name = st.text_input("Procedure Name")

        with proc_col2:
            new_proc_date = st.date_input("Procedure Date")

        new_proc_notes = st.text_area("Notes")

        if st.button("Add Procedure"):
            if new_proc_name:
                procedures.append({
                    "name": new_proc_name,
                    "date": new_proc_date.isoformat(),
                    "notes": new_proc_notes,
                })
                st.session_state.patient_data["procedures"] = procedures
                st.success(f"Added procedure: {new_proc_name}")
                st.rerun()

    # Save all patient data
    if st.button("Save Patient Data"):
        # Update patient data
        st.session_state.patient_data.update({
            "patient_id": patient_id,
            "name": name,
            "age": age,
            "gender": gender,
            "condition": condition,
            "weight_kg": weight_kg,
        })

        st.success("Patient data saved")

    # Load/save from file
    st.subheader("Import/Export Patient Data")

    col1, col2 = st.columns(2)

    with col1:
        # Export patient data
        if st.button("Export to JSON"):
            patient_json = json.dumps(st.session_state.patient_data, indent=2)
            st.download_button(
                label="Download JSON",
                data=patient_json,
                file_name="patient_data.json",
                mime="application/json",
            )

    with col2:
        # Import patient data
        uploaded_json = st.file_uploader(
            "Import Patient Data",
            type=["json"],
            help="Upload a JSON file with patient data"
        )

        if uploaded_json is not None:
            if st.button("Load Patient Data"):
                try:
                    content = uploaded_json.getvalue().decode("utf-8")
                    patient_data = json.loads(content)
                    st.session_state.patient_data = patient_data
                    st.success("Patient data loaded successfully")
                    st.rerun()
                except Exception as e:
                    st.error(f"Error loading patient data: {e}")


def render_gap_analysis_tab():
    """Render the gap analysis interface"""
    st.header("Gap Analysis")

    # Check if patient data exists
    if not st.session_state.patient_data:
        st.warning("No patient data available. Please add patient data in the Patient Data tab.")
        return

    # Check if documents have been uploaded
    if not st.session_state.documents:
        documents = fetch_documents()
        if not documents:
            st.warning("No clinical guidelines uploaded. Please upload documents in the Documents tab.")
            return

    # Gap analysis form
    st.subheader("Analyze Gaps in Patient Care")

    # Display current patient
    patient_name = st.session_state.patient_data.get("name", "Unknown Patient")
    patient_condition = st.session_state.patient_data.get("condition", "Unknown Condition")

    st.info(f"Current Patient: {patient_name} | Primary Condition: {patient_condition}")

    # Option to override condition
    condition = st.text_input("Condition to Analyze", value=patient_condition)

    # Run analysis button
    if st.button("Run Gap Analysis"):
        with st.spinner("Analyzing patient data against clinical guidelines..."):
            analysis_results = perform_gap_analysis(st.session_state.patient_data, condition)

        # Display results
        if "error" in analysis_results:
            st.error(f"Error in gap analysis: {analysis_results['error']}")
        else:
            # Show overall status
            if analysis_results["guidelines_found"]:
                if analysis_results["gaps"]:
                    st.warning(
                        f"Found {len(analysis_results['gaps'])} gaps in care for {analysis_results['condition']}")
                else:
                    st.success(f"No gaps found in care for {analysis_results['condition']}")
            else:
                st.error(f"No guidelines found for {analysis_results['condition']}")
                if "message" in analysis_results:
                    st.info(analysis_results["message"])

            # Display gaps by severity
            if "gaps" in analysis_results and analysis_results["gaps"]:
                # Group by severity
                high_gaps = [g for g in analysis_results["gaps"] if g.get("severity") == "high"]
                medium_gaps = [g for g in analysis_results["gaps"] if g.get("severity") == "medium"]
                low_gaps = [g for g in analysis_results["gaps"] if g.get("severity") == "low"]

                # High severity gaps
                if high_gaps:
                    st.subheader("🔴 High Priority Gaps")
                    for gap in high_gaps:
                        gap_category = gap.get("category", "").capitalize()
                        gap_type = gap.get("gap_type", "").replace("_", " ").capitalize()

                        st.markdown(f"**{gap_category}: {gap_type}**")

                        recommendation = gap.get("recommendation", {})
                        current = gap.get("current", {})

                        # Display details based on gap type
                        if gap_type == "Missing":
                            st.markdown(f"- **Recommended {gap_category}**: {recommendation.get('name', '')}")

                            if "dosage" in recommendation and recommendation["dosage"]:
                                st.markdown(f"- **Recommended dosage**: {recommendation['dosage']}")

                            if "frequency" in recommendation and recommendation["frequency"]:
                                st.markdown(f"- **Recommended frequency**: {recommendation['frequency']}")

                        elif gap_type == "Out of range":
                            st.markdown(f"- **Test**: {recommendation.get('name', '')}")
                            st.markdown(f"- **Current value**: {current.get('value', '')} {current.get('unit', '')}")
                            st.markdown(f"- **Target range**: {recommendation.get('target_range', '')}")

                        st.markdown("---")

                # Medium severity gaps
                if medium_gaps:
                    st.subheader("🟠 Medium Priority Gaps")
                    for gap in medium_gaps:
                        gap_category = gap.get("category", "").capitalize()
                        gap_type = gap.get("gap_type", "").replace("_", " ").capitalize()

                        st.markdown(f"**{gap_category}: {gap_type}**")

                        recommendation = gap.get("recommendation", {})
                        current = gap.get("current", {})

                        # Display details based on gap type
                        if gap_type == "Missing":
                            st.markdown(f"- **Recommended {gap_category}**: {recommendation.get('name', '')}")

                        st.markdown("---")

                # Low severity gaps
                if low_gaps:
                    st.subheader("🟡 Low Priority Gaps")
                    for gap in low_gaps:
                        gap_category = gap.get("category", "").capitalize()
                        gap_type = gap.get("gap_type", "").replace("_", " ").capitalize()

                        st.markdown(f"**{gap_category}: {gap_type}**")

                        recommendation = gap.get("recommendation", {})
                        current = gap.get("current", {})

                        # Display details based on gap type
                        if gap_type in ["Dosage mismatch", "Frequency mismatch"]:
                            st.markdown(f"- **Medication**: {recommendation.get('name', '')}")
                            st.markdown(f"- **Current**: {current.get('dosage', '')} {current.get('frequency', '')}")
                            st.markdown(
                                f"- **Recommended**: {recommendation.get('dosage', '')} {recommendation.get('frequency', '')}")

                        st.markdown("---")

            # Display recommendations
            if "recommendations" in analysis_results and analysis_results["recommendations"]:
                with st.expander("View All Recommendations", expanded=False):
                    for category, items in analysis_results["recommendations"].items():
                        if items:
                            st.markdown(f"**{category.capitalize()}**")
                            for item in items:
                                st.markdown(f"- {item.get('name', '')}")

                                if "dosage" in item and item["dosage"]:
                                    st.markdown(f"  - Dosage: {item['dosage']}")

                                if "frequency" in item and item["frequency"]:
                                    st.markdown(f"  - Frequency: {item['frequency']}")

                                if "target_range" in item and item["target_range"]:
                                    st.markdown(f"  - Target range: {item['target_range']}")

            # Display citations
            if "citations" in analysis_results and analysis_results["citations"]:
                with st.expander("View Citations", expanded=False):
                    for citation_id, citation in analysis_results["citations"].items():
                        st.markdown(
                            f"**{citation_id}**: {citation.get('filename', 'Unknown')} - *{citation.get('section', 'Unknown')}*")


def render_settings_tab():
    """Render the settings interface"""
    st.header("Settings")

    # API Configuration
    st.subheader("API Configuration")

    api_url = st.text_input("API URL", value=API_URL)
    if st.button("Save API URL"):
        if api_url != API_URL:
            # Update API URL (this is a simple implementation; in a real app, save to config)
            st.success(f"API URL updated to {api_url}")
            st.info("Please restart the application for changes to take effect")

    # Clear Data
    st.subheader("Reset Application")

    if st.button("Clear Chat History"):
        st.session_state.chat_history = []
        st.success("Chat history cleared")

    if st.button("Clear Patient Data"):
        st.session_state.patient_data = {}
        st.success("Patient data cleared")

    # Sample Data
    st.subheader("Load Sample Data")

    if st.button("Load Sample Patient Data"):
        # Load sample patient data
        sample_data = {
            "patient_id": "P12345",
            "name": "Jane Doe",
            "age": 52,
            "gender": "Female",
            "condition": "Type 2 Diabetes",
            "weight_kg": 78.5,
            "medications": [
                {"name": "Metformin", "dosage": "500mg", "frequency": "twice daily"},
                {"name": "Lisinopril", "dosage": "10mg", "frequency": "once daily"},
                {"name": "Atorvastatin", "dosage": "20mg", "frequency": "once daily at bedtime"}
            ],
            "lab_tests": [
                {"name": "HbA1c", "value": "8.2", "unit": "%", "date": "2023-05-15"},
                {"name": "Fasting Glucose", "value": "142", "unit": "mg/dL", "date": "2023-05-15"},
                {"name": "Total Cholesterol", "value": "195", "unit": "mg/dL", "date": "2023-05-15"},
                {"name": "LDL", "value": "110", "unit": "mg/dL", "date": "2023-05-15"},
                {"name": "HDL", "value": "45", "unit": "mg/dL", "date": "2023-05-15"},
                {"name": "Triglycerides", "value": "180", "unit": "mg/dL", "date": "2023-05-15"},
                {"name": "Creatinine", "value": "0.9", "unit": "mg/dL", "date": "2023-05-15"}
            ],
            "procedures": [
                {"name": "Dilated Eye Exam", "date": "2022-11-10", "notes": "No retinopathy observed"},
                {"name": "Foot Exam", "date": "2023-03-22", "notes": "Normal sensation"}
            ]
        }

        st.session_state.patient_data = sample_data
        st.success("Sample patient data loaded")


# Main app
def main():
    """Main application"""
    render_header()
    render_sidebar()

    # Render the active tab
    if st.session_state.active_tab == "Chat":
        render_chat_tab()
    elif st.session_state.active_tab == "Documents":
        render_documents_tab()
    elif st.session_state.active_tab == "Patient Data":
        render_patient_data_tab()
    elif st.session_state.active_tab == "Gap Analysis":
        render_gap_analysis_tab()
    elif st.session_state.active_tab == "Settings":
        render_settings_tab()


if __name__ == "__main__":
    main()
