# clinical_rag/src/llm_integration/rag_chat.py
import logging
from typing import Dict, List, Optional, Any, Tuple, Union
import json
import time

from ..config import config
from ..retrieval_engine.engine import RetrievalEngine
from ..retrieval_engine.citations import CitationTracker
from ..gap_analysis.analyzer import GapAnalyzer
from .ollama_client import OllamaClient

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RAGChatEngine:
    """RAG-powered chat engine for clinical guidelines"""

    def __init__(
            self,
            retrieval_engine: Optional[RetrievalEngine] = None,
            ollama_client: Optional[OllamaClient] = None,
            citation_tracker: Optional[CitationTracker] = None,
            gap_analyzer: Optional[GapAnalyzer] = None,
    ):
        self.retrieval_engine = retrieval_engine or RetrievalEngine()
        self.ollama_client = ollama_client or OllamaClient()
        self.citation_tracker = citation_tracker or CitationTracker()
        self.gap_analyzer = gap_analyzer or GapAnalyzer(retrieval_engine=self.retrieval_engine)

        # Chat history
        self.chat_history = []

    def chat(
            self,
            message: str,
            history: Optional[List[Dict]] = None,
            patient_data: Optional[Dict] = None,
            stream: bool = False,
    ) -> Dict:
        """
        Process a chat message with RAG

        Args:
            message: User message
            history: Optional chat history
            patient_data: Optional patient data for gap analysis
            stream: Whether to stream the response

        Returns:
            Response dictionary with generated text and metadata
        """
        # Update history
        if history:
            self.chat_history = history

        # Add user message to history
        self.chat_history.append({"role": "user", "content": message})

        # Check for gap analysis request
        gap_analysis_result = None
        if patient_data and self._is_gap_analysis_request(message):
            condition = self._extract_condition_from_message(message, patient_data)

            if condition:
                gap_analysis_result = self.gap_analyzer.analyze_patient_data(patient_data, condition)
                gap_report = self.gap_analyzer.generate_gap_report(gap_analysis_result)

                # Use gap report in response
                response = {
                    "text": gap_report,
                    "gap_analysis": gap_analysis_result,
                    "citations": gap_analysis_result.get("citations", {}),
                }

                # Add response to history
                self.chat_history.append({"role": "assistant", "content": gap_report})

                return response

        # Perform RAG retrieval
        results, citations = self.retrieval_engine.search_all_documents(message)

        if not results:
            # No relevant documents found, fall back to general response
            system_prompt = self._get_system_prompt([])

            response = self.ollama_client.generate(
                prompt=message,
                system_prompt=system_prompt,
                temperature=0.7,
                stream=stream,
            )

            # Add response to history
            self.chat_history.append({"role": "assistant", "content": response.get("text", "")})

            return response

        # Format retrieved results for context
        context = self._format_context(results)

        # Prepare system prompt with context
        system_prompt = self._get_system_prompt(results)

        # Prepare user prompt with history
        user_prompt = self._prepare_user_prompt(message, self.chat_history[:-1])

        # Generate response using LLM
        response = self.ollama_client.generate(
            prompt=user_prompt,
            system_prompt=system_prompt,
            temperature=0.7,
            max_tokens=1500,
            stream=stream,
        )

        # Add citations to response
        response_text = response.get("text", "")
        formatted_text = self.citation_tracker.format_response_with_citations(response_text, results)

        # Add response to history
        self.chat_history.append({"role": "assistant", "content": formatted_text})

        # Prepare final response
        final_response = {
            "text": formatted_text,
            "raw_llm_response": response.get("text", ""),
            "retrieved_results": results[:5],  # Include top 5 results
            "citations": citations,
            "prompt_tokens": response.get("prompt_tokens", 0),
            "completion_tokens": response.get("completion_tokens", 0),
            "total_tokens": response.get("total_tokens", 0),
        }

        return final_response

    def _is_gap_analysis_request(self, message: str) -> bool:
        """Check if message is requesting gap analysis"""
        gap_keywords = [
            "gap analysis", "identify gaps", "compare with guidelines",
            "check patient data", "compliance with guidelines",
            "adherence to guidelines", "missed treatments",
            "what's missing", "what is missing", "missing tests",
        ]

        message_lower = message.lower()

        return any(keyword in message_lower for keyword in gap_keywords)

    def _extract_condition_from_message(self, message: str, patient_data: Dict) -> Optional[str]:
        """Extract condition from message or patient data"""
        # Check if condition is explicitly mentioned in message
        condition_keywords = [
            "for", "condition", "diagnosis", "disease", "treating", "treatment of",
        ]

        message_lower = message.lower()

        # Try to find condition in patient data
        if "condition" in patient_data and patient_data["condition"]:
            return patient_data["condition"]

        if "conditions" in patient_data and patient_data["conditions"]:
            if isinstance(patient_data["conditions"], list) and len(patient_data["conditions"]) > 0:
                # Use first condition
                if isinstance(patient_data["conditions"][0], dict) and "name" in patient_data["conditions"][0]:
                    return patient_data["conditions"][0]["name"]
                else:
                    return patient_data["conditions"][0]

        # Try to extract from message
        import re

        for keyword in condition_keywords:
            pattern = r'(?:' + re.escape(keyword) + r')\s+([a-zA-Z0-9\s\-]+(?:\s+(?:disease|syndrome|disorder))?)'
            match = re.search(pattern, message_lower)

            if match:
                return match.group(1).strip()

        # Default to a general condition if we can't identify one
        return "unspecified condition"

    def _format_context(self, results: List[Dict]) -> str:
        """Format retrieved results as context for the LLM"""
        if not results:
            return ""

        context = "Here is information from clinical guidelines:\n\n"

        for i, result in enumerate(results[:10]):  # Limit to top 10 results
            metadata = result.get("metadata", {})
            section = metadata.get("section", "Unknown section")
            subsection = metadata.get("subsection", "")

            context += f"[DOCUMENT {i + 1}] {section}"
            if subsection:
                context += f" - {subsection}"
            context += "\n"

            # Add text content
            context += result.get("text", "") + "\n\n"

        return context

    def _get_system_prompt(self, results: List[Dict]) -> str:
        """Generate system prompt with context"""
        system_prompt = """You are a medical assistant specializing in clinical guidelines.
Your purpose is to help healthcare professionals understand and apply clinical guidelines to patient care.
Always provide evidence-based information from the guidelines.

When answering questions:
1. Focus on clinical guidelines, evidence-based practices, and medical standards
2. Cite specific recommendations from guidelines when available
3. Acknowledge areas of uncertainty or where guidelines may differ
4. Be clear about the source and strength of recommendations
5. Do not introduce information not present in the provided context unless it's general medical knowledge

If you don't know something or if the information isn't in the provided context, acknowledge that.
"""

        # Add context from retrieved results if available
        if results:
            context = self._format_context(results)
            system_prompt += "\n\nHere is information from relevant clinical guidelines to use in your response:\n\n" + context

        return system_prompt

    def _prepare_user_prompt(self, message: str, history: List[Dict]) -> str:
        """Prepare user prompt with chat history"""
        # For simple implementation, we'll just use the current message
        # In a more sophisticated system, you could incorporate relevant history
        return message

    def clear_history(self) -> None:
        """Clear chat history"""
        self.chat_history = []
