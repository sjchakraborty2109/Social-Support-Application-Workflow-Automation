"""Data Extraction from Multiple Sources"""

from typing import Dict, Any, List, Optional
from pathlib import Path
import json
import re
from datetime import datetime
from utils.logging_config import get_logger

logger = get_logger(__name__)


# Base class all extractors inherit from

class BaseExtractor:
    """Base class for all data extractors."""
    
    def __init__(self, language: str = "en"):
        """Setup extractor with language (en or ar for Arabic)"""
        self.language = language
    
    def extract(self, source: Any) -> Dict[str, Any]:
        """
        Main extraction method - override this in child classes.
        
        Returns a dict with data, metadata, confidence score, and any errors.
        """
        raise NotImplementedError


# PDF/TEXT EXTRACTOR - Application Forms, Letters, etc.

class PDFExtractor(BaseExtractor):
    """
    Extracts text and structured data from PDF documents.
    
    REAL IMPLEMENTATION WOULD USE:
    - PyPDF2 or pdfplumber for text extraction
    - pytesseract for OCR on scanned PDFs
    - Regular expressions or NER models to extract entities
    
    DEMO SIMULATION:
    - Returns pre-structured data that mimics real extraction
    """
    
    def extract(self, pdf_path: str) -> Dict[str, Any]:
        """
        Simulate extracting data from application form PDF.
        
        Args:
            pdf_path: Path to PDF file (simulated)
        """
        logger.info(f"📄 Extracting from PDF: {pdf_path}")
        
        # Simulate different document types
        if "application_form" in pdf_path.lower():
            return self._extract_application_form()
        elif "employment_letter" in pdf_path.lower():
            return self._extract_employment_letter()
        elif "bank_statement" in pdf_path.lower():
            return self._extract_bank_statement()
        else:
            return self._extract_generic_document()
    
    def _extract_application_form(self) -> Dict[str, Any]:
        """Simulate extracting structured form data."""
        return {
            "data": {
                "document_type": "application_form",
                "applicant_name": "Ahmed Al-Mansouri",
                "applicant_name_ar": "أحمد المنصوري",
                "date_of_birth": "1979-05-15",
                "age": 45,
                "nationality": "UAE",
                "family_size": 5,
                "dependents": 4,
                "monthly_income": 3200.0,
                "employment_status": "unemployed",
                "housing_status": "rented",
                "education_level": "secondary",
                "contact_phone": "+971-50-123-4567",
                "contact_email": "ahmed.mansouri@example.ae"
            },
            "metadata": {
                "source": "application_form.pdf",
                "extraction_method": "OCR + NER",
                "pages": 3,
                "language": self.language,
                "extracted_at": datetime.now().isoformat()
            },
            "confidence": 0.92,
            "errors": []
        }
    
    def _extract_employment_letter(self) -> Dict[str, Any]:
        """Simulate extracting from employment verification letter."""
        return {
            "data": {
                "document_type": "employment_letter",
                "employer_name": "ABC Trading LLC",
                "job_title": "Sales Associate",
                "employment_start_date": "2018-03-01",
                "employment_years": 6.5,
                "monthly_salary": 4500.0,
                "employment_status": "employed"
            },
            "metadata": {
                "source": "employment_letter.pdf",
                "extraction_method": "Text parsing",
                "extracted_at": datetime.now().isoformat()
            },
            "confidence": 0.95,
            "errors": []
        }
    
    def _extract_bank_statement(self) -> Dict[str, Any]:
        """Simulate extracting from bank statement."""
        return {
            "data": {
                "document_type": "bank_statement",
                "account_holder": "Ahmed Al-Mansouri",
                "account_number": "****5678",
                "bank_name": "Emirates NBD",
                "statement_period": "2024-11-01 to 2024-11-30",
                "average_monthly_balance": 2850.0,
                "total_deposits": 3500.0,
                "total_withdrawals": 3200.0,
                "has_regular_income": True
            },
            "metadata": {
                "source": "bank_statement.pdf",
                "extraction_method": "Tabular extraction",
                "extracted_at": datetime.now().isoformat()
            },
            "confidence": 0.98,
            "errors": []
        }
    
    def _extract_generic_document(self) -> Dict[str, Any]:
        """Generic document extraction."""
        return {
            "data": {
                "document_type": "generic",
                "text_content": "Extracted text content...",
                "entities": []
            },
            "metadata": {
                "source": "document.pdf",
                "extraction_method": "Text extraction",
                "extracted_at": datetime.now().isoformat()
            },
            "confidence": 0.85,
            "errors": []
        }


# IMAGE/OCR EXTRACTOR - Scanned Documents, ID Cards, Photos

class ImageExtractor(BaseExtractor):
    """
    Extracts text and data from images using OCR.
    
    REAL IMPLEMENTATION WOULD USE:
    - pytesseract (Tesseract OCR engine)
    - EasyOCR for multilingual support (Arabic + English)
    - OpenCV for image preprocessing
    
    DEMO SIMULATION:
    - Returns structured data from common ID document types
    """
    
    def extract(self, image_path: str) -> Dict[str, Any]:
        """
        Simulate OCR extraction from image.
        
        Args:
            image_path: Path to image file (simulated)
        """
        logger.info(f"🖼️  Extracting from image: {image_path}")
        
        if "emirates_id" in image_path.lower() or "id_card" in image_path.lower():
            return self._extract_emirates_id()
        elif "passport" in image_path.lower():
            return self._extract_passport()
        else:
            return self._extract_generic_image()
    
    def _extract_emirates_id(self) -> Dict[str, Any]:
        """Simulate extracting data from Emirates ID card.
        
        In production this would use actual OCR like Azure Computer Vision or Tesseract.
        """
        return {
            "data": {
                "document_type": "emirates_id",
                "id_number": "784-1979-1234567-8",
                "name_english": "Ahmed Mohammed Al-Mansouri",
                "name_arabic": "أحمد محمد المنصوري",
                "nationality": "United Arab Emirates",
                "date_of_birth": "1979-05-15",
                "gender": "Male",
                "issue_date": "2020-01-15",
                "expiry_date": "2030-01-15",
                "address": "Building 123, Al Wasl Road, Dubai, UAE"
            },
            "metadata": {
                "source": "emirates_id.jpg",
                "extraction_method": "OCR (Tesseract + EasyOCR)",  # simulated for now
                "image_quality": "high",
                "extracted_at": datetime.now().isoformat()
            },
            "confidence": 0.94,  # usually pretty accurate for Emirates IDs
            "errors": []
        }
    
    def _extract_passport(self) -> Dict[str, Any]:
        """Simulate extracting from passport."""
        return {
            "data": {
                "document_type": "passport",
                "passport_number": "P12345678",
                "name": "Ahmed Al-Mansouri",
                "nationality": "UAE",
                "date_of_birth": "1979-05-15"
            },
            "metadata": {
                "source": "passport.jpg",
                "extraction_method": "OCR",
                "extracted_at": datetime.now().isoformat()
            },
            "confidence": 0.90,
            "errors": []
        }
    
    def _extract_generic_image(self) -> Dict[str, Any]:
        """Generic image OCR."""
        return {
            "data": {
                "document_type": "image",
                "ocr_text": "Extracted text from image..."
            },
            "metadata": {
                "source": "image.jpg",
                "extraction_method": "OCR",
                "extracted_at": datetime.now().isoformat()
            },
            "confidence": 0.80,
            "errors": []
        }


# AUDIO EXTRACTOR - Voice Interviews, Phone Calls

class AudioExtractor(BaseExtractor):
    """
    Transcribes audio to text using Speech-to-Text.
    
    REAL IMPLEMENTATION WOULD USE:
    - OpenAI Whisper (best multilingual STT)
    - Google Speech-to-Text API
    - Azure Speech Services
    
    DEMO SIMULATION:
    - Returns transcribed text with speaker diarization
    """
    
    def extract(self, audio_path: str) -> Dict[str, Any]:
        """
        Simulate audio transcription.
        
        Args:
            audio_path: Path to audio file (simulated)
        """
        logger.info(f"🎤 Transcribing audio: {audio_path}")
        
        if "interview" in audio_path.lower():
            return self._extract_interview()
        else:
            return self._extract_generic_audio()
    
    def _extract_interview(self) -> Dict[str, Any]:
        """Simulate extracting from recorded interview."""
        return {
            "data": {
                "document_type": "audio_interview",
                "transcription": """
                INTERVIEWER: Can you tell me about your current employment situation?
                APPLICANT: I lost my job three months ago due to company restructuring. 
                          I have been actively looking for new opportunities.
                INTERVIEWER: What about your family situation?
                APPLICANT: I have a wife and three children. My eldest is in university.
                          We are currently renting, paying 3000 dirhams per month.
                INTERVIEWER: Thank you for sharing. We will review your application.
                """,
                "language": self.language,
                "duration_seconds": 185,
                "speakers": ["INTERVIEWER", "APPLICANT"],
                "key_points": [
                    "Lost job 3 months ago",
                    "Family of 5 (applicant + spouse + 3 children)",
                    "Paying 3000 AED/month rent",
                    "Eldest child in university"
                ]
            },
            "metadata": {
                "source": "interview.mp3",
                "extraction_method": "Whisper STT",
                "audio_format": "mp3",
                "sample_rate": 44100,
                "extracted_at": datetime.now().isoformat()
            },
            "confidence": 0.88,
            "errors": []
        }
    
    def _extract_generic_audio(self) -> Dict[str, Any]:
        """Generic audio transcription."""
        return {
            "data": {
                "document_type": "audio",
                "transcription": "Transcribed audio content...",
                "language": self.language,
                "duration_seconds": 120
            },
            "metadata": {
                "source": "audio.mp3",
                "extraction_method": "Speech-to-Text",
                "extracted_at": datetime.now().isoformat()
            },
            "confidence": 0.85,
            "errors": []
        }


# TABULAR/STRUCTURED EXTRACTOR - JSON, CSV, Excel

class TabularExtractor(BaseExtractor):
    """
    Extracts data from structured formats.
    
    REAL IMPLEMENTATION WOULD USE:
    - pandas for CSV/Excel
    - json module for JSON
    - sqlalchemy for database queries
    
    DEMO SIMULATION:
    - Returns parsed structured data
    """
    
    def extract(self, data_path: str) -> Dict[str, Any]:
        """
        Simulate extracting from structured data.
        
        Args:
            data_path: Path to data file or data dict (simulated)
        """
        logger.info(f"📊 Extracting tabular data: {data_path}")
        
        if "credit_report" in str(data_path).lower():
            return self._extract_credit_report()
        else:
            return self._extract_generic_tabular()
    
    def _extract_credit_report(self) -> Dict[str, Any]:
        """Simulate extracting from credit bureau report (JSON)."""
        return {
            "data": {
                "document_type": "credit_report",
                "report_id": "CR-2024-123456",
                "applicant_name": "Ahmed Al-Mansouri",
                "credit_score": 650,
                "score_range": "300-850",
                "risk_category": "Medium",
                "total_debt": 45000.0,
                "active_loans": [
                    {
                        "type": "personal_loan",
                        "lender": "Emirates NBD",
                        "amount": 30000.0,
                        "monthly_payment": 1200.0,
                        "status": "current"
                    },
                    {
                        "type": "credit_card",
                        "lender": "ADCB",
                        "limit": 15000.0,
                        "balance": 8500.0,
                        "status": "current"
                    }
                ],
                "payment_history": "Good - No late payments in last 6 months",
                "credit_inquiries_last_6m": 2
            },
            "metadata": {
                "source": "credit_report.json",
                "bureau": "Al Etihad Credit Bureau",
                "report_date": "2024-11-15",
                "extracted_at": datetime.now().isoformat()
            },
            "confidence": 0.99,
            "errors": []
        }
    
    def _extract_generic_tabular(self) -> Dict[str, Any]:
        """Generic structured data extraction."""
        return {
            "data": {
                "document_type": "tabular",
                "records": []
            },
            "metadata": {
                "source": "data.csv",
                "extraction_method": "Pandas",
                "extracted_at": datetime.now().isoformat()
            },
            "confidence": 0.95,
            "errors": []
        }


# UNIFIED MULTIMODAL EXTRACTOR - Orchestrates All Extractors

class MultimodalExtractor:
    """
    Unified interface for all extraction types.
    
    DESIGN PATTERN:
    - Factory pattern: Routes to appropriate extractor based on file type
    - Aggregates data from multiple sources
    - Handles conflicts between sources
    
    This is the main class agents will interact with.
    """
    
    def __init__(self, language: str = "en"):
        """Initialize all sub-extractors."""
        self.language = language
        self.pdf_extractor = PDFExtractor(language)
        self.image_extractor = ImageExtractor(language)
        self.audio_extractor = AudioExtractor(language)
        self.tabular_extractor = TabularExtractor(language)
    
    def extract_from_source(self, source: str, source_type: str = None) -> Dict[str, Any]:
        """
        Extract from any source, auto-detecting type.
        
        Args:
            source: File path or identifier
            source_type: "pdf", "image", "audio", "tabular" (auto-detect if None)
        """
        # Auto-detect type if not provided
        if source_type is None:
            source_type = self._detect_source_type(source)
        
        # Route to appropriate extractor
        if source_type == "pdf":
            return self.pdf_extractor.extract(source)
        elif source_type == "image":
            return self.image_extractor.extract(source)
        elif source_type == "audio":
            return self.audio_extractor.extract(source)
        elif source_type == "tabular":
            return self.tabular_extractor.extract(source)
        else:
            raise ValueError(f"Unknown source type: {source_type}")
    
    def extract_from_multiple_sources(
        self,
        sources: List[str],
        aggregate: bool = True
    ) -> Dict[str, Any]:
        """
        Extract from multiple sources and optionally aggregate.
        
        Args:
            sources: List of source paths
            aggregate: If True, merge data from all sources
        """
        results = []
        for source in sources:
            try:
                result = self.extract_from_source(source)
                results.append(result)
            except Exception as e:
                logger.error(f"Failed to extract from {source}: {e}")
                results.append({
                    "data": {},
                    "metadata": {"source": source, "error": str(e)},
                    "confidence": 0.0,
                    "errors": [str(e)]
                })
        
        if aggregate:
            return self._aggregate_results(results)
        else:
            return {"sources": results}
    
    def _detect_source_type(self, source: str) -> str:
        """Auto-detect source type from path/name."""
        source_lower = str(source).lower()
        
        if any(ext in source_lower for ext in ['.pdf']):
            return "pdf"
        elif any(ext in source_lower for ext in ['.jpg', '.jpeg', '.png', '.tiff']):
            return "image"
        elif any(ext in source_lower for ext in ['.mp3', '.wav', '.m4a', '.ogg']):
            return "audio"
        elif any(ext in source_lower for ext in ['.json', '.csv', '.xlsx']):
            return "tabular"
        else:
            return "pdf"  # Default
    
    def _aggregate_results(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Merge data from multiple sources.
        
        CONFLICT RESOLUTION STRATEGY:
        1. Higher confidence sources override lower confidence
        2. Numerical values are averaged
        3. Conflicts are flagged for manual review
        """
        aggregated_data = {}
        all_metadata = []
        all_errors = []
        confidence_scores = []
        
        for result in results:
            # Collect metadata
            all_metadata.append(result["metadata"])
            all_errors.extend(result.get("errors", []))
            confidence_scores.append(result["confidence"])
            
            # Merge data (simple merge - last wins for now)
            aggregated_data.update(result["data"])
        
        return {
            "data": aggregated_data,
            "metadata": {
                "sources": all_metadata,
                "aggregation_method": "merge",
                "total_sources": len(results)
            },
            "confidence": sum(confidence_scores) / len(confidence_scores) if confidence_scores else 0.0,
            "errors": all_errors
        }

# CONVENIENCE FUNCTIONS

def extract_from_applicant_documents(applicant_id: str) -> Dict[str, Any]:
    """
    Simulate extracting all data for an applicant.
    
    This is what the agent orchestrator would call.
    """
    logger.info(f"📥 Extracting data for applicant: {applicant_id}")
    
    extractor = MultimodalExtractor(language="en")
    
    # Simulate document sources
    sources = [
        f"docs/{applicant_id}_application_form.pdf",
        f"docs/{applicant_id}_emirates_id.jpg",
        f"docs/{applicant_id}_bank_statement.pdf",
        f"docs/{applicant_id}_credit_report.json",
        f"docs/{applicant_id}_interview.mp3"
    ]
    
    return extractor.extract_from_multiple_sources(sources, aggregate=True)


# Global instance for easy import
multimodal_extractor = MultimodalExtractor()


if __name__ == "__main__":
    """Demo: Test all extractors."""
    print("🧪 Testing Multimodal Extraction\n")
    
    # Test each extractor
    result = extract_from_applicant_documents("APP-00001")
    
    print(f"✅ Extracted data:")
    print(f"   Confidence: {result['confidence']:.2%}")
    print(f"   Sources: {result['metadata']['total_sources']}")
    print(f"   Fields extracted: {len(result['data'])}")
    print(f"\nSample data:")
    for key, value in list(result['data'].items())[:5]:
        print(f"   {key}: {value}")

