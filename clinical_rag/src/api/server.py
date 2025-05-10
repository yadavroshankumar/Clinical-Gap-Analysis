# clinical_rag/src/api/server.py
import logging
import os
from typing import Dict, List, Optional, Any
import json
from pathlib import Path
import time
import asyncio
from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks, Query, Depends
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import uvicorn

from .models import (
    DocumentResponse,
    DocumentListResponse,
    ChatRequest,
    ChatResponse,
    GapAnalysisRequest,
    GapAnalysisResponse,
    ErrorResponse,
)
from ..config import config
from ..document_processor.loader import DocumentLoader
from ..vector_store.index import VectorStoreManager
from ..retrieval_engine.engine import RetrievalEngine
from ..retrieval_engine.citations import CitationTracker
from ..gap_analysis.analyzer import GapAnalyzer
from ..llm_integration.rag_chat import RAGChatEngine
from ..llm_integration.ollama_client import OllamaClient

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Create FastAPI app
app = FastAPI(
    title="Clinical Guidelines RAG API",
    description="API for clinical guidelines retrieval-augmented generation",
    version="1.0.0",
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize components
document_loader = DocumentLoader()
vector_store_manager = VectorStoreManager(document_loader)
retrieval_engine = RetrievalEngine(vector_store_manager)
citation_tracker = CitationTracker()
ollama_client = OllamaClient()
gap_analyzer = GapAnalyzer(retrieval_engine)
rag_chat_engine = RAGChatEngine(
    retrieval_engine=retrieval_engine,
    ollama_client=ollama_client,
    citation_tracker=citation_tracker,
    gap_analyzer=gap_analyzer,
)

# Create upload directories if they don't exist
os.makedirs(config.raw_data_dir, exist_ok=True)
os.makedirs(config.processed_data_dir, exist_ok=True)

# Background processing tasks
processing_tasks = {}


async def process_document_task(file_path: str, doc_id: str):
    """Background task to process a document and add it to the vector store"""
    try:
        # Add document to vector store
        collection_name = vector_store_manager.add_document(doc_id)
        processing_tasks[doc_id] = {"status": "completed", "collection": collection_name}
        logger.info(f"Document {doc_id} processing completed")
    except Exception as e:
        logger.error(f"Error processing document {doc_id}: {e}")
        processing_tasks[doc_id] = {"status": "failed", "error": str(e)}


@app.get("/", response_model=Dict[str, str])
async def read_root():
    """Root endpoint"""
    return {"message": "Clinical Guidelines RAG API", "version": "1.0.0"}


@app.post("/documents/upload", response_model=DocumentResponse)
async def upload_document(
        background_tasks: BackgroundTasks,
        file: UploadFile = File(...),
):
    """Upload a clinical guideline document"""
    if not file.filename:
        raise HTTPException(status_code=400, detail="File must have a filename")

    # Check file extension
    file_extension = Path(file.filename).suffix.lower()
    if file_extension not in ['.doc', '.docx', '.pdf', '.html', '.htm']:
        raise HTTPException(
            status_code=400,
            detail="Only Word, PDF and HTML files are supported"
        )

    # Save file to raw data directory
    file_path = os.path.join(config.raw_data_dir, file.filename)

    try:
        with open(file_path, "wb") as f:
            contents = await file.read()
            f.write(contents)

        # Process document
        doc_id = document_loader.load_document(file_path)

        # Start background processing task
        processing_tasks[doc_id] = {"status": "processing"}
        background_tasks.add_task(process_document_task, file_path, doc_id)

        return DocumentResponse(
            doc_id=doc_id,
            filename=file.filename,
            success=True,
            message="Document uploaded and processing started",
        )

    except Exception as e:
        logger.error(f"Error uploading document: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/documents/{doc_id}/status")
async def get_document_status(doc_id: str):
    """Get document processing status"""
    if doc_id not in processing_tasks:
        # Check if it's already in the vector store
        index = vector_store_manager.get_index(doc_id)
        if index:
            return {"status": "completed", "doc_id": doc_id}

        raise HTTPException(status_code=404, detail=f"Document {doc_id} not found")

    return {"status": processing_tasks[doc_id]["status"], "doc_id": doc_id}


@app.get("/documents", response_model=DocumentListResponse)
async def list_documents():
    """List all processed documents"""
    try:
        documents = document_loader.get_all_documents()

        # Add processing status
        for doc in documents:
            doc_id = doc["doc_id"]
            if doc_id in processing_tasks:
                doc["processing_status"] = processing_tasks[doc_id]["status"]
            else:
                # Check if it's in the vector store
                index = vector_store_manager.get_index(doc_id)
                doc["processing_status"] = "completed" if index else "not_indexed"

        return DocumentListResponse(
            documents=documents,
            count=len(documents),
        )

    except Exception as e:
        logger.error(f"Error listing documents: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/documents/{doc_id}", response_model=DocumentResponse)
async def delete_document(doc_id: str):
    """Delete a document"""
    try:
        # Get document info
        doc_info = document_loader.get_document(doc_id)

        if not doc_info:
            raise HTTPException(status_code=404, detail=f"Document {doc_id} not found")

        filename = doc_info.get("filename", "unknown")

        # Delete from vector store
        success = vector_store_manager.delete_document(doc_id)

        if success:
            # Delete processed file
            processed_path = Path(config.processed_data_dir) / f"{doc_id}.json"
            if processed_path.exists():
                processed_path.unlink()

            # Remove from processing tasks
            if doc_id in processing_tasks:
                del processing_tasks[doc_id]

            return DocumentResponse(
                doc_id=doc_id,
                filename=filename,
                success=True,
                message="Document deleted",
            )
        else:
            raise HTTPException(status_code=500, detail="Failed to delete document from vector store")

    except HTTPException:
        raise

    except Exception as e:
        logger.error(f"Error deleting document: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Chat with the RAG system"""
    try:
        # Convert history to expected format
        history = None
        if request.history:
            history = [{"role": msg.role, "content": msg.content} for msg in request.history]

        # Get response
        response = rag_chat_engine.chat(
            message=request.message,
            history=history,
            patient_data=request.patient_data,
            stream=False,
        )

        return ChatResponse(
            text=response.get("text", ""),
            raw_llm_response=response.get("raw_llm_response", ""),
            retrieved_results=response.get("retrieved_results", []),
            citations=response.get("citations", {}),
            prompt_tokens=response.get("prompt_tokens", 0),
            completion_tokens=response.get("completion_tokens", 0),
            total_tokens=response.get("total_tokens", 0),
        )

    except Exception as e:
        logger.error(f"Error in chat: {e}")
        raise HTTPException(status_code=500, detail=str(e))


async def stream_chat_response(request: ChatRequest):
    """Stream chat response"""
    try:
        # Convert history to expected format
        history = None
        if request.history:
            history = [{"role": msg.role, "content": msg.content} for msg in request.history]

        # Begin streaming response
        chunk_queue = asyncio.Queue()

        async def stream_response():
            try:
                # Get response object with stream=True
                response = rag_chat_engine.chat(
                    message=request.message,
                    history=history,
                    patient_data=request.patient_data,
                    stream=True,
                )

                # Stream the text back
                text = response.get("text", "")
                yield f"data: {json.dumps({'text': text, 'done': True})}\n\n"

            except Exception as e:
                logger.error(f"Error in streaming: {e}")
                yield f"data: {json.dumps({'error': str(e), 'done': True})}\n\n"

        return StreamingResponse(
            stream_response(),
            media_type="text/event-stream",
        )

    except Exception as e:
        logger.error(f"Error setting up streaming: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/chat/stream")
async def stream_chat(request: ChatRequest):
    """Chat with streaming response"""
    return await stream_chat_response(request)


@app.post("/gap-analysis", response_model=GapAnalysisResponse)
async def perform_gap_analysis(request: GapAnalysisRequest):
    """Perform gap analysis between patient data and guidelines"""
    try:
        # Run gap analysis
        analysis_results = gap_analyzer.analyze_patient_data(
            patient_data=request.patient_data,
            condition=request.condition,
        )

        return GapAnalysisResponse(
            condition=analysis_results.get("condition", request.condition),
            guidelines_found=analysis_results.get("guidelines_found", False),
            gaps=analysis_results.get("gaps", []),
            message=analysis_results.get("message", ""),
            recommendations=analysis_results.get("recommendations", {}),
            citations=analysis_results.get("citations", {}),
        )

    except Exception as e:
        logger.error(f"Error in gap analysis: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    try:
        # Check Ollama connection
        ollama_check = ollama_client._verify_connection()

        return {
            "status": "healthy" if ollama_check else "degraded",
            "ollama_status": "connected" if ollama_check else "disconnected",
            "documents_count": len(document_loader.get_all_documents()),
            "version": "1.0.0",
        }

    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return {"status": "unhealthy", "error": str(e)}


# Main entrypoint to run server
def start_server():
    """Start the FastAPI server"""
    uvicorn.run(
        "clinical_rag.src.api.server:app",
        host=config.host,
        port=config.port,
        reload=True,
    )


if __name__ == "__main__":
    start_server()
