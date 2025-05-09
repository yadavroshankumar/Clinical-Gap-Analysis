# clinical_rag/src/retrieval_engine/citations.py
import logging
from typing import Dict, List, Optional, Any
import json
from pathlib import Path
import re

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CitationTracker:
    """Track citations and manage source references"""

    def __init__(self):
        self.citations = {}
        self.citation_counter = 0

    def add_citation(self, citation_data: Dict) -> str:
        """Add a citation and return a citation key"""
        citation_id = citation_data.get("citation_id", f"cit_{self.citation_counter}")

        if citation_id not in self.citations:
            self.citations[citation_id] = citation_data
            self.citation_counter += 1

        return citation_id

    def add_citations(self, citations_dict: Dict) -> Dict[str, str]:
        """Add multiple citations and return mapping of original IDs to citation keys"""
        citation_mapping = {}

        for original_id, citation_data in citations_dict.items():
            citation_id = self.add_citation(citation_data)
            citation_mapping[original_id] = citation_id

        return citation_mapping

    def get_citation(self, citation_id: str) -> Optional[Dict]:
        """Get citation by ID"""
        return self.citations.get(citation_id)

    def get_all_citations(self) -> Dict[str, Dict]:
        """Get all citations"""
        return self.citations

    def clear_citations(self) -> None:
        """Clear all citations"""
        self.citations = {}
        self.citation_counter = 0

    def format_citations(self, text: str, citation_mapping: Optional[Dict[str, str]] = None) -> str:
        """Replace citation markers in text with formatted citations"""
        if citation_mapping is None:
            citation_mapping = {cid: cid for cid in self.citations}

        # Find citation markers like [[citation_id]]
        citation_pattern = r'\[\[([\w\d_\-.:]+)\]\]'

        def replace_citation(match):
            original_id = match.group(1)
            citation_id = citation_mapping.get(original_id, original_id)
            citation = self.get_citation(citation_id)

            if citation:
                return f"[{citation.get('section', 'Unknown')}]({citation_id})"
            else:
                return f"[Citation: {original_id}]"

        # Replace citation markers
        formatted_text = re.sub(citation_pattern, replace_citation, text)

        return formatted_text

    def generate_citation_list(self) -> str:
        """Generate a formatted list of all citations"""
        if not self.citations:
            return "No citations."

        citation_text = "## References\n\n"

        # Sort citations by document and section
        sorted_citations = sorted(
            self.citations.items(),
            key=lambda x: (x[1].get("doc_id", ""), x[1].get("section", ""), x[1].get("subsection", ""))
        )

        for citation_id, citation in sorted_citations:
            doc_id = citation.get("doc_id", "Unknown")
            filename = citation.get("filename", "Unknown")
            section = citation.get("section", "Unknown")
            subsection = citation.get("subsection", "")

            citation_line = f"**{citation_id}**: {filename}, *{section}"
            if subsection:
                citation_line += f" - {subsection}"
            citation_line += "*\n"

            citation_text += citation_line

        return citation_text

    def format_response_with_citations(self, response_text: str, retrieved_results: List[Dict]) -> str:
        """Format response text with citations from retrieved results"""
        # Reset citations for this response
        self.clear_citations()

        # Create citations from retrieved results
        for result in retrieved_results:
            metadata = result.get("metadata", {})
            citation_id = metadata.get("citation_id")

            if citation_id:
                self.add_citation({
                    "citation_id": citation_id,
                    "doc_id": metadata.get("doc_id", "Unknown"),
                    "filename": metadata.get("filename", "Unknown"),
                    "section": metadata.get("section", "Unknown"),
                    "subsection": metadata.get("subsection", ""),
                    "text_snippet": result.get("text", "")[:200] + "..." if len(
                        result.get("text", "")) > 200 else result.get("text", ""),
                })

        # Add citation markers to appropriate parts of the response
        # This is a simplistic approach - in a real system, you'd need to match
        # response text with retrieved results more intelligently
        for citation_id in self.citations:
            citation = self.get_citation(citation_id)

            # Find key phrases from the citation in the response
            if citation and "text_snippet" in citation:
                # Extract unique phrases (4-5 words) from the citation
                text = citation["text_snippet"]
                words = text.split()

                if len(words) >= 5:
                    # Create 5-word phrases
                    phrases = [" ".join(words[i:i + 5]) for i in range(0, len(words) - 4)]

                    # Check if any phrases are in the response
                    for phrase in phrases:
                        if phrase in response_text and len(phrase) > 15:  # Avoid short, common phrases
                            # Add citation marker after the phrase
                            response_text = response_text.replace(
                                phrase,
                                f"{phrase} [[{citation_id}]]",
                                1  # Replace only first occurrence
                            )
                            break

        # Format citations in the text
        formatted_response = self.format_citations(response_text)

        # Add citation list at the end
        formatted_response += "\n\n" + self.generate_citation_list()

        return formatted_response
