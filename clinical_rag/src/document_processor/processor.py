# clinical_rag/src/document_processor/processor.py
import logging
import fitz  # PyMuPDF
import spacy
import hashlib
import re
from typing import Dict, List, Optional, Tuple, Union
from pathlib import Path
from bs4 import BeautifulSoup
from unstructured.partition.pdf import partition_pdf
from unstructured.partition.html import partition_html
from unstructured.documents.elements import Element, Text, Title

from ..config import config

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load medical NER model
try:
    nlp = spacy.load("en_core_web_md")
    logger.info("Loaded medical NER model")
except OSError:
    logger.warning("Medical NER model not found. Using default English model")
    nlp = spacy.load("en_core_web_sm")


class DocumentProcessor:
    """Process clinical guidelines in PDF and HTML formats"""

    def __init__(self):
        self.processed_documents = {}

    def process_document(self, file_path: Union[str, Path]) -> Dict:
        """Process a document and extract structured information"""
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        # Generate a unique document ID
        doc_id = self._generate_doc_id(file_path)

        logger.info(f"Processing document: {file_path.name}")

        if file_path.suffix.lower() == '.pdf':
            doc_info = self._process_pdf(file_path, doc_id)
        elif file_path.suffix.lower() in ['.html', '.htm']:
            doc_info = self._process_html(file_path, doc_id)
        elif file_path.suffix.lower() in ['.doc', '.docx']:
            doc_info = self._process_word(file_path, doc_id)
        else:
            raise ValueError(f"Unsupported file type: {file_path.suffix}")

        # Store processed document
        self.processed_documents[doc_id] = doc_info

        # Save processed document to disk
        self._save_processed_document(doc_info, doc_id)

        return doc_info

    def _generate_doc_id(self, file_path: Path) -> str:
        """Generate a unique document ID"""
        # Get the filename without extension
        filename = file_path.stem

        # Clean the filename to only include allowed characters
        clean_filename = re.sub(r'[^a-zA-Z0-9._-]', '_', filename)

        # Generate hash
        file_hash = hashlib.md5(open(file_path, 'rb').read()).hexdigest()[:10]

        # Ensure the ID starts with a letter (Chroma requirement)
        doc_id = f"doc_{clean_filename}_{file_hash}"

        # Ensure the length is within limits (3-512 characters)
        if len(doc_id) > 512:
            # If too long, truncate the filename part while keeping the hash
            max_filename_length = 500 - len("doc__") - len(file_hash)
            clean_filename = clean_filename[:max_filename_length]
            doc_id = f"doc_{clean_filename}_{file_hash}"

        return doc_id

    def _process_pdf(self, file_path: Path, doc_id: str) -> Dict:
        """Process PDF document and extract structured information"""
        # Use unstructured to partition the PDF
        elements = partition_pdf(
            filename=str(file_path),
            extract_images=False,
            infer_table_structure=True,
        )

        # Use PyMuPDF to get metadata and additional structure
        pdf_doc = fitz.open(file_path)
        metadata = pdf_doc.metadata

        # Process elements and extract structured data
        sections = self._extract_sections(elements)

        # Extract clinical entities
        clinical_entities = self._extract_clinical_entities(sections)

        return {
            "doc_id": doc_id,
            "filename": file_path.name,
            "file_type": "pdf",
            "metadata": metadata,
            "sections": sections,
            "clinical_entities": clinical_entities,
            "source_path": str(file_path)
        }

    def _process_word(self, file_path: Path, doc_id: str) -> Dict:
        """Process Word document and extract structured information"""
        # Use unstructured to partition the Word document
        from unstructured.partition.doc import partition_doc
        from unstructured.partition.docx import partition_docx

        # Determine if it's .doc or .docx and use appropriate partitioner
        if file_path.suffix.lower() == '.docx':
            elements = partition_docx(
                filename=str(file_path),
                extract_images=False,
            )
        else:  # .doc file
            elements = partition_doc(
                filename=str(file_path),
                extract_images=False,
            )

        # Extract basic metadata
        metadata = {
            "title": file_path.stem,
            "file_type": file_path.suffix.lower()[1:],  # Remove the dot from extension
        }

        # Process elements and extract structured data
        sections = self._extract_sections(elements)

        # Extract clinical entities
        clinical_entities = self._extract_clinical_entities(sections)

        return {
            "doc_id": doc_id,
            "filename": file_path.name,
            "file_type": "word",
            "metadata": metadata,
            "sections": sections,
            "clinical_entities": clinical_entities,
            "source_path": str(file_path)
        }

    def _process_html(self, file_path: Path, doc_id: str) -> Dict:
        """Process HTML document and extract structured information"""
        # Use BeautifulSoup for initial parsing
        with open(file_path, 'r', encoding='utf-8') as f:
            soup = BeautifulSoup(f.read(), 'html.parser')

        # Extract metadata
        metadata = {
            "title": soup.title.string if soup.title else "Untitled",
        }

        # Use unstructured to partition the HTML
        elements = partition_html(
            filename=str(file_path),
            extract_links=True,
        )

        # Process elements and extract structured data
        sections = self._extract_sections(elements)

        # Extract clinical entities
        clinical_entities = self._extract_clinical_entities(sections)

        return {
            "doc_id": doc_id,
            "filename": file_path.name,
            "file_type": "html",
            "metadata": metadata,
            "sections": sections,
            "clinical_entities": clinical_entities,
            "source_path": str(file_path)
        }

    def _extract_sections(self, elements: List[Element]) -> List[Dict]:
        """Extract hierarchical sections from document elements"""
        sections = []
        current_section = {"title": "Introduction", "content": "", "subsections": [], "source_spans": []}

        for i, elem in enumerate(elements):
            if isinstance(elem, Title):
                # Check if this is a main title or subsection
                if self._is_main_section_title(elem.text):
                    # Save previous section if it has content
                    if current_section["content"].strip() or current_section["subsections"]:
                        sections.append(current_section)

                    # Start new section
                    current_section = {
                        "title": elem.text.strip(),
                        "content": "",
                        "subsections": [],
                        "source_spans": []
                    }
                else:
                    # Add as subsection
                    subsection = {
                        "title": elem.text.strip(),
                        "content": "",
                        "source_spans": []
                    }
                    current_section["subsections"].append(subsection)

            elif isinstance(elem, Text):
                # Add content to appropriate section/subsection
                content = elem.text.strip()
                if not content:
                    continue

                source_span = {"text": content, "element_idx": i}

                if current_section["subsections"]:
                    # Add to latest subsection
                    subsection = current_section["subsections"][-1]
                    subsection["content"] += f" {content}"
                    subsection["source_spans"].append(source_span)
                else:
                    # Add to main section
                    current_section["content"] += f" {content}"
                    current_section["source_spans"].append(source_span)

        # Add the final section
        if current_section["content"].strip() or current_section["subsections"]:
            sections.append(current_section)

        return sections

    def _is_main_section_title(self, text: str) -> bool:
        """Determine if a title is a main section or subsection"""
        # Check if it's a numbered section like "1. Introduction"
        if re.match(r'^\d+\.\s+\w+', text):
            return True

        # Check if it's a common main section title in clinical guidelines
        main_sections = [
            "introduction", "background", "methodology", "recommendations",
            "treatment", "diagnosis", "assessment", "management", "follow-up",
            "conclusion", "references", "appendix"
        ]

        return any(section in text.lower() for section in main_sections)

    def _extract_clinical_entities(self, sections: List[Dict]) -> Dict[str, List[Dict]]:
        """Extract structured clinical entities from sections"""
        all_text = ""

        # Concatenate text from all sections
        for section in sections:
            all_text += section["content"] + " "
            for subsection in section["subsections"]:
                all_text += subsection["content"] + " "

        # Process with spaCy
        doc = nlp(all_text)

        # Extract entities by category
        entities = {
            "conditions": [],
            "medications": [],
            "procedures": [],
            "lab_tests": [],
            "values": []
        }

        # Extract entities
        for ent in doc.ents:
            if ent.label_ in ["DISEASE", "CONDITION", "DIAGNOSIS"]:
                entities["conditions"].append({"text": ent.text, "confidence": 0.9})
            elif ent.label_ in ["CHEMICAL", "DRUG", "MEDICATION"]:
                entities["medications"].append({"text": ent.text, "confidence": 0.9})
            elif ent.label_ in ["PROCEDURE"]:
                entities["procedures"].append({"text": ent.text, "confidence": 0.9})

            # Additional processing for lab tests and values
            if re.search(r'test|assay|measurement', ent.text, re.IGNORECASE):
                entities["lab_tests"].append({"text": ent.text, "confidence": 0.8})

        # Extract values with units and ranges
        value_patterns = r'(\d+(?:\.\d+)?(?:\s*-\s*\d+(?:\.\d+)?)?)\s*(mg|g|kg|mmol|ml|units|U)'
        for match in re.finditer(value_patterns, all_text):
            entities["values"].append({
                "text": match.group(0),
                "value": match.group(1),
                "unit": match.group(2),
                "confidence": 0.85
            })

        # Add specific extraction for dosage recommendations
        dosage_pattern = r'(\d+(?:\.\d+)?(?:\s*-\s*\d+(?:\.\d+)?)?)\s*(mg|g|kg|mmol|ml|units|U)(?:\s*per\s*\w+)?'
        for match in re.finditer(dosage_pattern, all_text):
            medication_context = all_text[max(0, match.start() - 100):match.start()]
            # Find the closest medication mention
            medications = entities["medications"]
            if medications:
                # Add dosage information to the closest medication
                closest_med = medications[-1]
                if "dosages" not in closest_med:
                    closest_med["dosages"] = []
                closest_med["dosages"].append({
                    "value": match.group(1),
                    "unit": match.group(2),
                    "text": match.group(0)
                })

        return entities

    def _save_processed_document(self, doc_info: Dict, doc_id: str) -> None:
        """Save processed document to the processed directory"""
        import json

        output_path = config.processed_data_dir / f"{doc_id}.json"

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(doc_info, f, indent=2, ensure_ascii=False)

        logger.info(f"Saved processed document to {output_path}")
