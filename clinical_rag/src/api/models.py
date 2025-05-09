# clinical_rag/src/api/models.py
from typing import Dict, List, Optional, Any, Union
from pydantic import BaseModel, Field

class DocumentResponse(BaseModel):
    """Response model for document operations"""
    doc_id: str
    filename: str
    success: bool
    message: Optional[str] = None

class DocumentListResponse(BaseModel):
    """Response model for listing documents"""
    documents: List[Dict[str, Any]]
    count: int

class ChatMessage(BaseModel):
    """Chat message model"""
    role: str
    content: str

class ChatRequest(BaseModel):
    """Request model for chat"""
    message: str
    history: Optional[List[ChatMessage]] = None
    patient_data: Optional[Dict[str, Any]] = None
    stream: Optional[bool] = False

class ChatResponse(BaseModel):
    """Response model for chat"""
    text: str
    raw_llm_response: Optional[str] = None
    retrieved_results: Optional[List[Dict[str, Any]]] = None
    citations: Optional[Dict[str, Any]] = None
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    error: Optional[str] = None

class GapAnalysisRequest(BaseModel):
    """Request model for gap analysis"""
    patient_data: Dict[str, Any]
    condition: str

class GapAnalysisResponse(BaseModel):
    """Response model for gap analysis"""
    condition: str
    guidelines_found: bool
    gaps: List[Dict[str, Any]]
    message: Optional[str] = None
    recommendations: Optional[Dict[str, List[Dict[str, Any]]]] = None
    citations: Optional[Dict[str, Any]] = None

class ErrorResponse(BaseModel):
    """Error response model"""
    error: str
    detail: Optional[str] = None
