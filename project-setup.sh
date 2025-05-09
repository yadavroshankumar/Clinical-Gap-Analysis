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
pip install llama-index==0.10.11
pip install langchain==0.2.0
pip install langchain-community==0.2.0
pip install fastapi==0.110.0
pip install uvicorn==0.27.1
pip install chromadb==0.4.22
pip install streamlit==1.31.0
pip install unstructured==0.11.8
pip install unstructured[pdf,doc,html]==0.11.8
pip install pdf2image==1.17.0
pip install pymupdf==1.23.21
pip install beautifulsoup4==4.12.2
pip install spacy==3.7.2
pip install pandas==2.2.0
pip install numpy==1.26.3
pip install httpx==0.26.0
pip install pydantic==2.5.3
pip install python-dotenv==1.0.0
pip install pytest==7.4.3
pip install llama-index-vector-stores-chroma
pip install llama-index-embeddings-huggingface

# Download spaCy model for medical entity extraction
python -m spacy download en_core_sci_md

# Create requirements.txt
pip freeze > clinical_rag/requirements.txt

# Create .env file
cat > clinical_rag/.env << EOL
OLLAMA_API_URL=http://localhost:11434/api
VECTOR_DB_PATH=./clinical_rag/data/vector_db
LOG_LEVEL=INFO
EOL

echo "Project setup complete. Activate the environment with: source clinical_rag_env/bin/activate"
