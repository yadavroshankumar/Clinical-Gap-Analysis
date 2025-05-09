# clinical_rag/src/gap_analysis/analyzer.py
import logging
from typing import Dict, List, Optional, Any, Tuple
import json
from pathlib import Path
import re

import pandas as pd
import spacy

from ..config import config
from ..vector_store.index import VectorStoreManager
from ..retrieval_engine.engine import RetrievalEngine

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load medical NER model
try:
    nlp = spacy.load("en_core_sci_md")
    logger.info("Loaded medical NER model for gap analysis")
except OSError:
    logger.warning("Medical NER model not found. Using default English model")
    nlp = spacy.load("en_core_web_sm")


class GapAnalyzer:
    """Analyze gaps between clinical guidelines and patient data"""

    def __init__(
            self,
            retrieval_engine: Optional[RetrievalEngine] = None,
            vector_store_manager: Optional[VectorStoreManager] = None
    ):
        self.retrieval_engine = retrieval_engine or RetrievalEngine(vector_store_manager)
        self.vector_store_manager = vector_store_manager or self.retrieval_engine.vector_store_manager

    def analyze_patient_data(self, patient_data: Dict, condition: str) -> Dict:
        """
        Analyze gaps between patient data and clinical guidelines for a condition

        Args:
            patient_data: Dictionary containing patient information
            condition: Medical condition to analyze

        Returns:
            Dictionary with gap analysis results
        """
        # Step 1: Retrieve relevant guidelines for the condition
        query = f"clinical guidelines recommendations for managing {condition}"
        results, citations = self.retrieval_engine.search_all_documents(query)

        if not results:
            return {
                "condition": condition,
                "guidelines_found": False,
                "message": f"No guidelines found for {condition}",
                "gaps": [],
                "citations": {}
            }

        # Step 2: Extract structured recommendations from guidelines
        recommendations = self._extract_recommendations(results, condition)

        # Step 3: Compare patient data with recommendations
        gaps = self._identify_gaps(patient_data, recommendations)

        # Step 4: Format results
        analysis_results = {
            "condition": condition,
            "guidelines_found": True,
            "recommendations": recommendations,
            "gaps": gaps,
            "citations": citations
        }

        return analysis_results

    def _extract_recommendations(self, results: List[Dict], condition: str) -> Dict:
        """
        Extract structured recommendations from retrieved guidelines

        Args:
            results: List of retrieved document chunks
            condition: Medical condition being analyzed

        Returns:
            Dictionary with structured recommendations
        """
        # Initialize recommendation categories
        recommendations = {
            "medications": [],
            "lab_tests": [],
            "procedures": [],
            "follow_up": [],
            "lifestyle": []
        }

        # Process each retrieved chunk
        for result in results:
            text = result.get("text", "")

            # Extract medication recommendations
            self._extract_medication_recommendations(text, recommendations)

            # Extract lab test recommendations
            self._extract_lab_test_recommendations(text, recommendations)

            # Extract procedure recommendations
            self._extract_procedure_recommendations(text, recommendations)

            # Extract follow-up recommendations
            self._extract_follow_up_recommendations(text, recommendations)

            # Extract lifestyle recommendations
            self._extract_lifestyle_recommendations(text, recommendations)

        # Deduplicate recommendations
        for category in recommendations:
            unique_items = []
            seen = set()

            for item in recommendations[category]:
                item_tuple = tuple(sorted(item.items()))

                if item_tuple not in seen:
                    seen.add(item_tuple)
                    unique_items.append(item)

            recommendations[category] = unique_items

        return recommendations

    def _extract_medication_recommendations(self, text: str, recommendations: Dict) -> None:
        """Extract medication recommendations from text"""
        # Use spaCy for entity recognition
        doc = nlp(text)

        # Look for medication entities
        for ent in doc.ents:
            if ent.label_ in ["CHEMICAL", "DRUG", "MEDICATION"]:
                medication = ent.text

                # Look for dosage patterns near medication
                context = text[max(0, ent.start_char - 50):min(len(text), ent.end_char + 50)]

                # Extract dosage information
                dosage_pattern = r'(\d+(?:\.\d+)?(?:\s*-\s*\d+(?:\.\d+)?)?)\s*(mg|g|kg|mmol|ml|units|U)(?:/\w+)?'
                dosage_matches = list(re.finditer(dosage_pattern, context))

                if dosage_matches:
                    dosage = dosage_matches[0].group(0)
                else:
                    dosage = ""

                # Extract frequency information
                frequency_patterns = [
                    r'(\w+\s+daily)',
                    r'(\d+\s+times\s+(?:a|per)\s+day)',
                    r'(once|twice|three times\s+(?:a|per)\s+day)',
                    r'(every\s+\d+\s+hours)',
                    r'(as\s+needed)',
                    r'(prn)',
                ]

                frequency = ""
                for pattern in frequency_patterns:
                    frequency_match = re.search(pattern, context, re.IGNORECASE)
                    if frequency_match:
                        frequency = frequency_match.group(0)
                        break

                # Add to recommendations
                recommendations["medications"].append({
                    "name": medication,
                    "dosage": dosage,
                    "frequency": frequency,
                    "context": context,
                })

        # Look for specific recommendation patterns
        recommend_patterns = [
            r'recommend(?:ed|s|ing)?\s+(\w+)',
            r'(?:should|must|may)\s+(?:be\s+)?(?:treated|given)\s+(?:with\s+)?(\w+)',
            r'first-line\s+(?:treatment|therapy|medication)\s+(?:is|includes|with)?\s+(\w+)',
            r'(\w+)\s+is\s+(?:the|a)\s+(?:recommended|preferred)',
        ]

        for pattern in recommend_patterns:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                medication = match.group(1)

                # Check if it's already in recommendations
                if not any(rec["name"].lower() == medication.lower() for rec in recommendations["medications"]):
                    recommendations["medications"].append({
                        "name": medication,
                        "dosage": "",
                        "frequency": "",
                        "context": text[max(0, match.start() - 30):min(len(text), match.end() + 30)],
                    })

    def _extract_lab_test_recommendations(self, text: str, recommendations: Dict) -> None:
        """Extract lab test recommendations from text"""
        # Patterns for lab tests
        lab_patterns = [
            r'(monitor|check|measure|assess|evaluate|test)(?:ing)?\s+(?:the\s+)?([A-Za-z0-9\s\-]+(?:levels?|counts?|tests?)?)',
            r'([A-Za-z0-9\s\-]+(?:level|count|test)s?)\s+should\s+be\s+(monitor|check|measure|assess|evaluate|test)(?:ed)?',
            r'obtain\s+(?:a|an)?\s+([A-Za-z0-9\s\-]+(?:level|count|test)s?)',
        ]

        # Look for specific tests
        common_tests = [
            "CBC", "complete blood count", "hemoglobin", "hematocrit", "platelets",
            "white blood cell", "WBC", "red blood cell", "RBC",
            "BMP", "basic metabolic panel", "comprehensive metabolic panel", "CMP",
            "electrolytes", "sodium", "potassium", "chloride", "bicarbonate",
            "BUN", "blood urea nitrogen", "creatinine", "glucose", "calcium",
            "liver function test", "LFT", "ALT", "AST", "alkaline phosphatase",
            "bilirubin", "albumin", "thyroid", "TSH", "T4", "T3",
            "lipid panel", "cholesterol", "HDL", "LDL", "triglycerides",
            "HbA1c", "hemoglobin A1c", "glycated hemoglobin",
            "urinalysis", "urine", "INR", "PT", "PTT", "prothrombin",
            "troponin", "CK-MB", "BNP", "NT-proBNP",
            "ESR", "CRP", "C-reactive protein",
            "PSA", "prostate specific antigen",
        ]

        # Extract from patterns
        for pattern in lab_patterns:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                lab_test = match.group(2) if pattern.startswith('(monitor') else match.group(1)

                # Check if it's a lab test (not a medication or procedure)
                if any(test.lower() in lab_test.lower() for test in common_tests):

                    # Extract frequency/timing
                    context = text[max(0, match.start() - 30):min(len(text), match.end() + 30)]

                    # Look for timing patterns
                    timing_patterns = [
                        r'(?:every|each)\s+(\d+\s+(?:days?|weeks?|months?|years?))',
                        r'(\w+ly)',  # daily, weekly, monthly, yearly
                        r'(once\s+a\s+(?:day|week|month|year))',
                        r'(twice\s+a\s+(?:day|week|month|year))',
                        r'(at\s+baseline)',
                        r'(before\s+(?:starting|beginning))',
                        r'(after\s+\d+\s+(?:days?|weeks?|months?|years?))',
                    ]

                    timing = ""
                    for t_pattern in timing_patterns:
                        t_match = re.search(t_pattern, context, re.IGNORECASE)
                        if t_match:
                            timing = t_match.group(0)
                            break

                    # Extract target ranges if available
                    range_pattern = r'((?:between|range|target|goal)\s+(?:of|is)?\s+)?(\d+(?:\.\d+)?)\s*(?:-|to)\s*(\d+(?:\.\d+)?)\s*([a-zA-Z/%]+)?'
                    range_match = re.search(range_pattern, context)

                    target_range = ""
                    if range_match:
                        lower = range_match.group(2)
                        upper = range_match.group(3)
                        unit = range_match.group(4) or ""
                        target_range = f"{lower}-{upper} {unit}".strip()

                    recommendations["lab_tests"].append({
                        "name": lab_test.strip(),
                        "frequency": timing,
                        "target_range": target_range,
                        "context": context,
                    })

        # Direct search for common tests
        for test in common_tests:
            test_pattern = r'\b' + re.escape(test) + r'\b'
            for match in re.finditer(test_pattern, text, re.IGNORECASE):
                # Check if it's already in recommendations
                if not any(rec["name"].lower() == test.lower() for rec in recommendations["lab_tests"]):
                    context = text[max(0, match.start() - 30):min(len(text), match.end() + 30)]

                    recommendations["lab_tests"].append({
                        "name": test,
                        "frequency": "",
                        "target_range": "",
                        "context": context,
                    })

    def _extract_procedure_recommendations(self, text: str, recommendations: Dict) -> None:
        """Extract procedure recommendations from text"""
        # Common procedures and patterns
        procedure_patterns = [
            r'(perform|conduct|obtain)(?:ing)?\s+(?:a|an)?\s+([A-Za-z0-9\s\-]+(?:procedure|scan|imaging|test|evaluation|assessment))',
            r'([A-Za-z0-9\s\-]+(?:procedure|scan|imaging|test))\s+(?:is|should\s+be)\s+(?:recommended|indicated|suggested)',
            r'recommend(?:ed|s|ing)?\s+(?:a|an)?\s+([A-Za-z0-9\s\-]+(?:procedure|scan|imaging|test))',
        ]

        common_procedures = [
            "echocardiogram", "echo", "ECG", "EKG", "electrocardiogram",
            "X-ray", "CT scan", "MRI", "ultrasound", "endoscopy", "colonoscopy",
            "biopsy", "stress test", "angiography", "PET scan", "bone density",
            "DEXA", "mammogram", "pulmonary function test", "PFT",
            "bronchoscopy", "audiometry", "vision test", "spirometry",
        ]

        # Extract from patterns
        for pattern in procedure_patterns:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                procedure = match.group(2) if pattern.startswith('(perform') else match.group(1)

                context = text[max(0, match.start() - 30):min(len(text), match.end() + 30)]

                # Look for timing/frequency patterns
                timing_patterns = [
                    r'(?:every|each)\s+(\d+\s+(?:days?|weeks?|months?|years?))',
                    r'(\w+ly)',  # daily, weekly, monthly, yearly
                    r'(once\s+a\s+(?:day|week|month|year))',
                    r'(at\s+baseline)',
                    r'(before\s+(?:starting|beginning))',
                    r'(after\s+\d+\s+(?:days?|weeks?|months?|years?))',
                ]

                timing = ""
                for t_pattern in timing_patterns:
                    t_match = re.search(t_pattern, context, re.IGNORECASE)
                    if t_match:
                        timing = t_match.group(0)
                        break

                recommendations["procedures"].append({
                    "name": procedure.strip(),
                    "frequency": timing,
                    "context": context,
                })

        # Direct search for common procedures
        for procedure in common_procedures:
            proc_pattern = r'\b' + re.escape(procedure) + r'\b'
            for match in re.finditer(proc_pattern, text, re.IGNORECASE):
                # Check if it's already in recommendations
                if not any(rec["name"].lower() == procedure.lower() for rec in recommendations["procedures"]):
                    context = text[max(0, match.start() - 30):min(len(text), match.end() + 30)]

                    recommendations["procedures"].append({
                        "name": procedure,
                        "frequency": "",
                        "context": context,
                    })

    def _extract_follow_up_recommendations(self, text: str, recommendations: Dict) -> None:
        """Extract follow-up recommendations from text"""
        # Patterns for follow-up recommendations
        follow_up_patterns = [
            r'(follow(?:-|\s+)up|return)\s+(?:visit|appointment)?\s+(?:in|after|within)\s+(\d+(?:-\d+)?)\s+(days?|weeks?|months?|years?)',
            r'(monitor|evaluate|assess|check)\s+(?:patient|condition|status|progress)\s+(?:in|after|within|every)\s+(\d+(?:-\d+)?)\s+(days?|weeks?|months?|years?)',
            r'(schedule|arrange)\s+(?:a|an)?\s+(?:follow(?:-|\s+)up|return)\s+(?:visit|appointment)',
        ]

        for pattern in follow_up_patterns:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                context = text[max(0, match.start() - 30):min(len(text), match.end() + 30)]

                # Extract timeframe
                timeframe = ""
                if pattern.startswith('(follow') or pattern.startswith('(monitor'):
                    if match.group(2) and match.group(3):
                        timeframe = f"{match.group(2)} {match.group(3)}"

                recommendations["follow_up"].append({
                    "description": match.group(0),
                    "timeframe": timeframe,
                    "context": context,
                })

    def _extract_lifestyle_recommendations(self, text: str, recommendations: Dict) -> None:
        """Extract lifestyle recommendations from text"""
        # Patterns for lifestyle recommendations
        lifestyle_patterns = [
            r'(diet(?:ary)?|nutrition(?:al)?)\s+(?:changes|modifications|recommendations)',
            r'(exercise|physical\s+activity)\s+(?:recommendation|program|regimen)',
            r'(smoking\s+cessation)',
            r'(weight\s+(?:loss|reduction|management))',
            r'(alcohol\s+(?:reduction|limitation|restriction|cessation))',
            r'(stress\s+(?:reduction|management))',
            r'(sleep\s+hygiene)',
        ]

        for pattern in lifestyle_patterns:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                context = text[max(0, match.start() - 50):min(len(text), match.end() + 100)]

                # Extract specific recommendation details
                category = match.group(1)

                recommendations["lifestyle"].append({
                    "category": category,
                    "description": context,
                })

    def _identify_gaps(self, patient_data: Dict, recommendations: Dict) -> List[Dict]:
        """
        Identify gaps between patient data and guideline recommendations

        Args:
            patient_data: Dictionary containing patient information
            recommendations: Dictionary with structured recommendations

        Returns:
            List of identified gaps
        """
        gaps = []

        # Check medication gaps
        patient_medications = patient_data.get("medications", [])
        patient_med_names = [med.get("name", "").lower() for med in patient_medications]

        for rec_med in recommendations["medications"]:
            rec_med_name = rec_med.get("name", "").lower()

            # Check if recommended medication is missing
            if rec_med_name and rec_med_name not in patient_med_names:
                gaps.append({
                    "category": "medication",
                    "gap_type": "missing",
                    "recommendation": rec_med,
                    "severity": "medium",
                })
            else:
                # Check for dose/frequency mismatches
                for patient_med in patient_medications:
                    if patient_med.get("name", "").lower() == rec_med_name:
                        # Check dosage if specified in recommendation
                        if rec_med.get("dosage") and patient_med.get("dosage") != rec_med.get("dosage"):
                            gaps.append({
                                "category": "medication",
                                "gap_type": "dosage_mismatch",
                                "recommendation": rec_med,
                                "current": patient_med,
                                "severity": "low",
                            })

                        # Check frequency if specified in recommendation
                        if rec_med.get("frequency") and patient_med.get("frequency") != rec_med.get("frequency"):
                            gaps.append({
                                "category": "medication",
                                "gap_type": "frequency_mismatch",
                                "recommendation": rec_med,
                                "current": patient_med,
                                "severity": "low",
                            })

        # Check lab test gaps
        patient_labs = patient_data.get("lab_tests", [])
        patient_lab_names = [lab.get("name", "").lower() for lab in patient_labs]

        for rec_lab in recommendations["lab_tests"]:
            rec_lab_name = rec_lab.get("name", "").lower()

            # Check if recommended lab test is missing
            if rec_lab_name and rec_lab_name not in patient_lab_names:
                gaps.append({
                    "category": "lab_test",
                    "gap_type": "missing",
                    "recommendation": rec_lab,
                    "severity": "high" if "glucose" in rec_lab_name or "a1c" in rec_lab_name else "medium",
                })
            else:
                # Check for out-of-range values
                for patient_lab in patient_labs:
                    if patient_lab.get("name", "").lower() == rec_lab_name:
                        # Check if there's a target range and the patient's value is out of range
                        if rec_lab.get("target_range") and patient_lab.get("value"):
                            # Parse target range
                            range_match = re.match(r'(\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)', rec_lab.get("target_range", ""))

                            if range_match:
                                lower = float(range_match.group(1))
                                upper = float(range_match.group(2))

                                try:
                                    patient_value = float(patient_lab.get("value", "0"))

                                    if patient_value < lower or patient_value > upper:
                                        gaps.append({
                                            "category": "lab_test",
                                            "gap_type": "out_of_range",
                                            "recommendation": rec_lab,
                                            "current": patient_lab,
                                            "severity": "high",
                                        })
                                except ValueError:
                                    # Non-numeric value
                                    pass

        # Check procedure gaps
        patient_procedures = patient_data.get("procedures", [])
        patient_proc_names = [proc.get("name", "").lower() for proc in patient_procedures]

        for rec_proc in recommendations["procedures"]:
            rec_proc_name = rec_proc.get("name", "").lower()

            # Check if recommended procedure is missing
            if rec_proc_name and rec_proc_name not in patient_proc_names:
                gaps.append({
                    "category": "procedure",
                    "gap_type": "missing",
                    "recommendation": rec_proc,
                    "severity": "medium",
                })

        # Check follow-up gaps
        patient_followups = patient_data.get("follow_up", [])

        if recommendations["follow_up"] and not patient_followups:
            # Missing follow-up
            gaps.append({
                "category": "follow_up",
                "gap_type": "missing",
                "recommendation": recommendations["follow_up"][0],
                "severity": "medium",
            })

        return gaps

    def generate_gap_report(self, analysis_results: Dict) -> str:
        """
        Generate a human-readable report of the gap analysis

        Args:
            analysis_results: Dictionary with gap analysis results

        Returns:
            Formatted report as a string
        """
        if not analysis_results.get("guidelines_found", False):
            return f"No clinical guidelines found for {analysis_results.get('condition', 'the specified condition')}."

        gaps = analysis_results.get("gaps", [])

        if not gaps:
            return f"No gaps identified between patient data and clinical guidelines for {analysis_results.get('condition', 'the specified condition')}."

        # Group gaps by category and severity
        report = f"# Gap Analysis for {analysis_results.get('condition', 'the specified condition')}\n\n"

        # High severity gaps first
        high_gaps = [gap for gap in gaps if gap.get("severity") == "high"]
        if high_gaps:
            report += "## High Priority Gaps\n\n"
            for gap in high_gaps:
                report += self._format_gap(gap)

        # Medium severity gaps
        medium_gaps = [gap for gap in gaps if gap.get("severity") == "medium"]
        if medium_gaps:
            report += "## Medium Priority Gaps\n\n"
            for gap in medium_gaps:
                report += self._format_gap(gap)

        # Low severity gaps
        low_gaps = [gap for gap in gaps if gap.get("severity") == "low"]
        if low_gaps:
            report += "## Low Priority Gaps\n\n"
            for gap in low_gaps:
                report += self._format_gap(gap)

        # Add citations
        if analysis_results.get("citations"):
            report += "\n## Citations\n\n"
            for citation_id, citation in analysis_results["citations"].items():
                report += f"- **{citation_id}**: {citation.get('filename', 'Unknown')}, *{citation.get('section', 'Unknown')}*\n"

        return report

    def _format_gap(self, gap: Dict) -> str:
        """Format a single gap for the report"""
        category = gap.get("category", "").capitalize()
        gap_type = gap.get("gap_type", "").replace("_", " ").capitalize()

        formatted_gap = f"### {category}: {gap_type}\n\n"

        if gap_type == "Missing":
            recommendation = gap.get("recommendation", {})
            formatted_gap += f"- **Recommended {category}**: {recommendation.get('name', '')}\n"

            if "dosage" in recommendation and recommendation["dosage"]:
                formatted_gap += f"- **Recommended dosage**: {recommendation['dosage']}\n"

            if "frequency" in recommendation and recommendation["frequency"]:
                formatted_gap += f"- **Recommended frequency**: {recommendation['frequency']}\n"

            if "timeframe" in recommendation and recommendation["timeframe"]:
                formatted_gap += f"- **Recommended timeframe**: {recommendation['timeframe']}\n"

        elif gap_type == "Dosage mismatch" or gap_type == "Frequency mismatch":
            recommendation = gap.get("recommendation", {})
            current = gap.get("current", {})

            formatted_gap += f"- **Medication**: {recommendation.get('name', '')}\n"
            formatted_gap += f"- **Current dosage**: {current.get('dosage', 'Not specified')}\n"
            formatted_gap += f"- **Recommended dosage**: {recommendation.get('dosage', 'Not specified')}\n"
            formatted_gap += f"- **Current frequency**: {current.get('frequency', 'Not specified')}\n"
            formatted_gap += f"- **Recommended frequency**: {recommendation.get('frequency', 'Not specified')}\n"

        elif gap_type == "Out of range":
            recommendation = gap.get("recommendation", {})
            current = gap.get("current", {})

            formatted_gap += f"- **Lab test**: {recommendation.get('name', '')}\n"
            formatted_gap += f"- **Current value**: {current.get('value', 'Not specified')} {current.get('unit', '')}\n"
            formatted_gap += f"- **Target range**: {recommendation.get('target_range', 'Not specified')}\n"

        # Add context if available
        if "recommendation" in gap and "context" in gap["recommendation"]:
            context = gap["recommendation"]["context"]
            if context:
                formatted_gap += f"\n**Guideline context**: \"{context}\"\n"

        formatted_gap += "\n"
        return formatted_gap
