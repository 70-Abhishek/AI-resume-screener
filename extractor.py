"""
Resume Text Extraction Module
Supports PDF, DOCX, and TXT files
"""

import PyPDF2
import pdfplumber
from docx import Document
import io
import re

class ResumeExtractor:
    def __init__(self):
        pass
    
    def extract_from_pdf(self, file_bytes):
        """Extract text from PDF file"""
        text = ""
        
        # Try pdfplumber first (better for complex PDFs)
        try:
            with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
        except:
            # Fallback to PyPDF2
            try:
                pdf_reader = PyPDF2.PdfReader(io.BytesIO(file_bytes))
                for page in pdf_reader.pages:
                    text += page.extract_text() + "\n"
            except:
                return ""
        
        return self._clean_text(text)
    
    def extract_from_docx(self, file_bytes):
        """Extract text from DOCX file"""
        try:
            doc = Document(io.BytesIO(file_bytes))
            text = "\n".join([paragraph.text for paragraph in doc.paragraphs])
            return self._clean_text(text)
        except:
            return ""
    
    def extract_from_txt(self, file_bytes):
        """Extract text from TXT file"""
        try:
            text = file_bytes.decode('utf-8')
            return self._clean_text(text)
        except:
            return ""
    
    def extract(self, file_bytes, file_type):
        """Main extraction method"""
        if file_type == 'pdf':
            return self.extract_from_pdf(file_bytes)
        elif file_type == 'docx':
            return self.extract_from_docx(file_bytes)
        elif file_type == 'txt':
            return self.extract_from_txt(file_bytes)
        else:
            return ""
    
    def _clean_text(self, text):
        """Basic text cleaning"""
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        # Remove special characters (keep letters, numbers, common punctuation)
        text = re.sub(r'[^\w\s\.,;:!?\-\(\)]', '', text)
        return text.strip()