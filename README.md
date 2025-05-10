# Clinical Guidelines RAG System

A Retrieval-Augmented Generation (RAG) system for clinical guidelines, allowing healthcare professionals to chat with and analyze medical guidelines using natural language.

## Features

- **Document Processing**: Upload and process clinical guidelines in PDF and HTML formats
- **RAG-based Chat**: Chat with clinical guidelines using natural language
- **Citation Tracking**: All responses include citations to source materials
- **Gap Analysis**: Compare patient data with clinical guidelines to identify gaps in care
- **Structured Data Extraction**: Extract medications, lab tests, procedures, and follow-up recommendations from guidelines
- **Local LLM Integration**: Powered by DeepSeek-r1 model via Ollama for privacy and control

## Architecture

The system consists of several components:

1. **Document Processor**: Extracts structured information from PDFs and HTML files
2. **Vector Store**: Indexes document chunks for semantic retrieval
3. **Retrieval Engine**: Searches and retrieves relevant information with citations
4. **Gap Analysis Module**: Compares patient data with guideline recommendations
5. **LLM Integration**: Integrates with Ollama-deployed DeepSeek-r1 model
6. **FastAPI Backend**: RESTful API for all functionality
7. **Streamlit UI**: User-friendly interface for interaction

## Requirements

- Python 3.8+
- [Ollama](https://ollama.ai/) for running the DeepSeek-r1 model
- [Poppler Utilities](https://poppler.freedesktop.org/) for PDF processing
- 8GB+ RAM recommended

### System Dependencies

You'll need to install the following system packages:

#### For Ubuntu/Debian:
```bash
sudo apt-get update
sudo apt-get install -y poppler-utils tesseract-ocr tesseract-ocr-eng
```

#### For macOS:
```bash
brew install poppler tesseract
```

#### For Windows:
1. Download and install [Poppler for Windows](https://github.com/oschwartz10612/poppler-windows/releases/)
2. Add the Poppler bin directory to your PATH
3. Install [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki)

## Installation

### 1. Install Ollama and DeepSeek-r1 model

First, install Ollama following instructions at [ollama.ai](https://ollama.ai/download).

Then, pull the DeepSeek-r1 model:

```bash
ollama serve  # Start Ollama service
ollama pull deepseek-r1  # Pull the model
```

### 2. Install the Clinical Guidelines RAG system

Clone the repository and install:

```bash
git clone https://github.com/yourusername/clinical_rag.git
cd clinical_rag
pip install -e .
```

Or install directly:

```bash
pip install git+https://github.com/yourusername/clinical_rag.git
```

### 3. Download the required SpaCy model

```bash
python -m spacy download en_core_web_md
```

## Usage

### Starting the application

Run the application with:

```bash
clinical-rag
```

This will start both the API server and the Streamlit UI. The UI will be available at http://localhost:8501.

### Command-line options

```
usage: clinical-rag [-h] [--api-only] [--ui-only] [--api-port API_PORT] [--ui-port UI_PORT] [--skip-checks]

Clinical Guidelines RAG System

options:
  -h, --help            show this help message and exit
  --api-only            Start only the API server
  --ui-only             Start only the UI
  --api-port API_PORT   API server port (default: 8000)
  --ui-port UI_PORT     UI port (default: 8501)
  --skip-checks         Skip initialization checks
```

### Using the system

1. **Upload Guidelines**: Go to the Documents tab and upload clinical guidelines in PDF or HTML format
2. **Add Patient Data**: Enter patient information in the Patient Data tab
3. **Chat with Guidelines**: Ask questions about the guidelines in the Chat tab
4. **Run Gap Analysis**: Analyze gaps between patient data and guidelines in the Gap Analysis tab

## Configuration

The system can be configured using environment variables or a `.env` file:

```
OLLAMA_API_URL=http://localhost:11434/api
MODEL_NAME=deepseek-r1
VECTOR_DB_PATH=./clinical_rag/data/vector_db
HOST=0.0.0.0
PORT=8000
```

## API Documentation

The API documentation is available at http://localhost:8000/docs when the API server is running.

## License

[MIT License](LICENSE)