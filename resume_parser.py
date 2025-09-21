# resume_parser.py
"""
This module is responsible for the initial, low-level parsing of resume files.
It robustly extracts raw text from uploaded documents (.pdf, .docx),
handling various layouts and providing clean, normalized text for downstream analysis.
"""

import pdfplumber
import docx2txt
import tempfile
import os
import PyPDF2
from io import BytesIO
from typing import List, Dict, Any
from collections import defaultdict

def parse_resume(uploaded_file):
    """
    Acts as a dispatcher, selecting the appropriate parsing function based on file extension.

    Args:
        uploaded_file: The file-like object uploaded by the user via Streamlit.

    Returns:
        str or None: The extracted and cleaned text from the resume, or None if parsing fails.
    """
    try:
        # Determine the file type from its name.
        file_extension = uploaded_file.name.lower().split('.')[-1]
        
        if file_extension == "pdf":
            return parse_pdf(uploaded_file)
        elif file_extension == "docx":
            return parse_docx(uploaded_file)
        else:
            # Return None for unsupported file types.
            return None
            
    except Exception as e:
        print(f"Error parsing resume: {str(e)}")
        return None

def parse_pdf(uploaded_file):
    """
    Parses PDF files using a layout-aware method with fallbacks for robustness.

    This function first attempts a sophisticated extraction with pdfplumber that respects
    visual layout by grouping words into lines. If that fails, it falls back to
    the simpler PyPDF2 library.

    Args:
        uploaded_file: The PDF file-like object.

    Returns:
        str or None: The extracted and cleaned text, or None on failure.
    """
    text = ""
    try:
        # pdfplumber is the primary tool due to its ability to access word coordinates.
        with pdfplumber.open(uploaded_file) as pdf:
            for page in pdf.pages:
                # Extract words along with their positioning data.
                words = page.extract_words()
                if words:
                    # If words are found, reconstruct lines based on visual layout.
                    lines = group_words_into_lines(words)
                    for line in lines:
                        text += line + "\n"
                else:
                    # Fallback to simple text extraction for simpler PDFs.
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + '\n'
        
        return clean_text(text) if text.strip() else None
    except Exception as e:
        print(f"pdfplumber failed: {e}")
    
    # Fallback mechanism: If pdfplumber fails, try PyPDF2.
    try:
        uploaded_file.seek(0) # Reset file pointer for the next library.
        pdf_reader = PyPDF2.PdfReader(BytesIO(uploaded_file.read()))
        for page in pdf_reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + '\n'
        return clean_text(text) if text.strip() else None
    except Exception:
        return None

def parse_docx(uploaded_file):
    """
    Parses .docx files using the docx2txt library.

    It safely handles the file by writing it to a temporary location before processing.

    Args:
        uploaded_file: The DOCX file-like object.

    Returns:
        str or None: The extracted and cleaned text, or None on failure.
    """
    try:
        uploaded_file.seek(0)
        # Using a temporary file is a safe way to handle file operations.
        with tempfile.NamedTemporaryFile(delete=False, suffix=".docx") as tmp:
            tmp.write(uploaded_file.read())
            tmp.flush()
            text = docx2txt.process(tmp.name)
        # Ensure the temporary file is deleted after use.
        os.unlink(tmp.name)
        return clean_text(text) if text else None
    except Exception as e:
        print(f"Error parsing DOCX: {str(e)}")
        return None

def clean_text(text: str) -> str:
    """
    Cleans and normalizes the raw extracted text from a resume.

    This function removes excessive whitespace, leading/trailing spaces from lines,
    and multiple blank lines to create a clean, predictable text structure for the analyzer.

    Args:
        text: The raw text string extracted from a file.

    Returns:
        str: The cleaned text string.
    """
    if not text:
        return ""
    
    lines = []
    # Process each line to remove extra spaces and strip whitespace.
    for line in text.split('\n'):
        line = line.strip()
        if line:
            line = ' '.join(line.split())
            lines.append(line)
    
    # Rejoin the cleaned lines with single newlines.
    return '\n'.join(lines)

def group_words_into_lines(words: List[Dict[str, Any]], y_tolerance: int = 5) -> List[str]:
    """
    Groups individual word objects from pdfplumber into coherent lines.

    This is the core of the layout-aware parsing. It works by grouping all words
    that share a similar vertical (y-coordinate) position into a single line,
    then sorting those words horizontally to reconstruct the reading order.

    Args:
        words: A list of word dictionaries from `page.extract_words()`.
        y_tolerance: The vertical pixel tolerance to consider words as being on the same line.

    Returns:
        List[str]: A list of strings, where each string is a reconstructed line of text.
    """
    lines = defaultdict(list)
    # Group words by their rounded 'top' y-coordinate.
    for word in words:
        y_key = round(word['top'] / y_tolerance)
        lines[y_key].append(word)

    # Sort the line groups vertically.
    sorted_lines = sorted(lines.items())
    
    result = []
    # For each line, sort the words horizontally and join them into a string.
    for _, words_on_line in sorted_lines:
        sorted_words = sorted(words_on_line, key=lambda w: w['x0'])
        line = ' '.join(word['text'] for word in sorted_words)
        result.append(line)
    return result