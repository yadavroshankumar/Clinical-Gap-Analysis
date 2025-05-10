#!/bin/bash

# Create project structure
#mkdir -p clinical_rag/{data,models,src,tests}
#mkdir -p clinical_rag/data/{raw,processed}
#mkdir -p clinical_rag/src/{document_processor,vector_store,retrieval_engine,gap_analysis,llm_integration,api,ui}

# Create virtual environment
#python -m venv venv
#source venv/bin/activate

# Install dependencies (latest versions)
pip install --upgrade pip
pip install llama-index==0.12.35
pip install langchain==0.3.25
pip install langchain-community==0.2.0
pip install fastapi==0.115.12
pip install uvicorn==0.34.2
pip install chromadb==1.0.8
pip install streamlit==1.31.0
pip install unstructured==0.11.8
pip install unstructured[pdf,doc,html]==0.11.8
pip install pdf2image==1.17.0
pip install pymupdf==1.23.21
pip install beautifulsoup4==4.12.2
pip install spacy==3.8.3
pip install pandas==2.2.0
pip install numpy==1.26.3
pip install httpx==0.26.0
pip install pydantic==2.5.3
pip install python-dotenv==1.0.0
pip install pytest==7.4.3
pip install pytest-asyncio==0.23.5
pip install python-multipart==0.0.6
pip install python-docx==1.1.2
pip install llama-index-vector-stores-chroma
pip install llama-index-embeddings-huggingface


# Add system dependency verification
echo "Checking system dependencies..."

# Check for poppler-utils
if command -v pdfinfo >/dev/null 2>&1; then
    echo "✅ Poppler utilities found"
else
    echo "❌ Poppler utilities NOT found"
    echo "Please install poppler-utils:"
    echo "  - Ubuntu/Debian: sudo apt-get install poppler-utils"
    echo "  - macOS: brew install poppler"
    echo "  - Windows: Download from https://github.com/oschwartz10612/poppler-windows/releases/"
fi

# Check for tesseract
if command -v tesseract >/dev/null 2>&1; then
    echo "✅ Tesseract OCR found"
else
    echo "❌ Tesseract OCR NOT found"
    echo "Please install Tesseract OCR:"
    echo "  - Ubuntu/Debian: sudo apt-get install tesseract-ocr tesseract-ocr-eng"
    echo "  - macOS: brew install tesseract"
    echo "  - Windows: Download from https://github.com/UB-Mannheim/tesseract/wiki"
fi

# Download spaCy model for medical entity extraction
python -m spacy download en_core_web_md

# Create requirements.txt
pip freeze > clinical_rag/requirements.txt

# Create .env file
cat > clinical_rag/.env << EOL
OLLAMA_API_URL=http://localhost:11434/api
VECTOR_DB_PATH=./clinical_rag/data/vector_db
LOG_LEVEL=INFO
EOL

echo "Project setup complete. Activate the environment with: source clinical_rag_env/bin/activate"
