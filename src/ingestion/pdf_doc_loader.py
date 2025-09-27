"""
PDF and DOC Document Loader
Loads and extracts text from PDF and DOC/DOCX files in a directory.
"""

from pathlib import Path
import fitz  # PyMuPDF
from docx import Document

from config.config import DATA_DIR
from src.utils.helpers import logger

class PDFLoader:
    def __init__(self, pdf_dir: Path = None):
        """
        Initialize the PDF loader.
        
        Args:
            pdf_dir: Path to the directory containing PDF files.
                     Defaults to config.DATA_DIR / "docs".
        """
        if pdf_dir is None:
            self.pdf_dir = DATA_DIR / "docs"
        else:
            self.pdf_dir = pdf_dir

    def load_pdfs(self) -> dict[str, str]:
        """
        Load all PDF files from the directory and extract their text.
        
        Returns:
            Dictionary mapping filename to extracted text.
        
        Raises:
            FileNotFoundError: If the PDF directory does not exist.
        """
        if not self.pdf_dir.exists():
            raise FileNotFoundError(f"PDF directory not found: {self.pdf_dir}")

        pdf_files = list(self.pdf_dir.glob("*.pdf"))
        if not pdf_files:
            print(f"No PDF files found in {self.pdf_dir}")
            return {}

        texts = {}
        for pdf_path in pdf_files:
            try:
                doc = fitz.open(pdf_path)
                text = ""
                for page in doc:
                    text += page.get_text()
                texts[pdf_path.name] = text.strip()
                doc.close()
                print(f"Loaded: {pdf_path.name}")
            except Exception as e:
                print(f"Error loading {pdf_path.name}: {e}")

        return texts


class DocLoader:
    def __init__(self, doc_dir: Path = None):
        """
        Initialize the DOC/DOCX loader.

        Args:
            doc_dir: Path to the directory containing DOC/DOCX files.
                     Defaults to config.DATA_DIR / "docs".
        """
        if doc_dir is None:
            self.doc_dir = DATA_DIR / "docs"
        else:
            self.doc_dir = doc_dir

    def load_docs(self) -> dict[str, str]:
        """
        Load all DOC/DOCX files from the directory and extract their text.

        Returns:
            Dictionary mapping filename to extracted text.

        Raises:
            FileNotFoundError: If the DOC directory does not exist.
        """
        if not self.doc_dir.exists():
            raise FileNotFoundError(f"DOC directory not found: {self.doc_dir}")

        doc_files = list(self.doc_dir.glob("*.docx")) + list(self.doc_dir.glob("*.doc"))
        if not doc_files:
            print(f"No DOC/DOCX files found in {self.doc_dir}")
            return {}

        texts = {}
        for doc_path in doc_files:
            try:
                document = Document(doc_path)
                text = ""
                for paragraph in document.paragraphs:
                    text += paragraph.text + "\n"
                texts[doc_path.name] = text.strip()
                print(f"Loaded: {doc_path.name}")
            except Exception as e:
                print(f"Error loading {doc_path.name}: {e}")

        return texts


class TxtLoader:
    def __init__(self, txt_dir: Path = None):
        """
        Initialize the TXT loader.

        Args:
            txt_dir: Path to the directory containing TXT files.
                     Defaults to config.DATA_DIR / "docs".
        """
        if txt_dir is None:
            self.txt_dir = DATA_DIR / "docs"
        else:
            self.txt_dir = txt_dir

    def load_txts(self) -> dict[str, str]:
        """
        Load all TXT files from the directory and extract their text.

        Returns:
            Dictionary mapping filename to extracted text.

        Raises:
            FileNotFoundError: If the TXT directory does not exist.
        """
        if not self.txt_dir.exists():
            raise FileNotFoundError(f"TXT directory not found: {self.txt_dir}")

        txt_files = list(self.txt_dir.glob("*.txt"))
        if not txt_files:
            print(f"No TXT files found in {self.txt_dir}")
            return {}

        texts = {}
        for txt_path in txt_files:
            try:
                with open(txt_path, 'r', encoding='utf-8') as f:
                    text = f.read()
                texts[txt_path.name] = text.strip()
                print(f"Loaded: {txt_path.name}")
            except Exception as e:
                print(f"Error loading {txt_path.name}: {e}")

        return texts
