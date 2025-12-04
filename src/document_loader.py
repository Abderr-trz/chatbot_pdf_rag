"""
Module pour charger différents types de documents (PDF, DOCX, TXT).
"""

from pypdf import PdfReader
from docx import Document as DocxDocument
from typing import List, Dict
import os

class DocumentLoader:
    """Classe pour charger et extraire le texte de différents formats."""
    
    SUPPORTED_FORMATS = {'.pdf', '.docx', '.txt', '.doc'}
    
    def __init__(self, file_path: str):
        """
        Initialise le loader avec le chemin du fichier.
        
        Args:
            file_path: Chemin vers le fichier
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Fichier non trouvé: {file_path}")
        
        self.file_path = file_path
        self.file_ext = os.path.splitext(file_path)[1].lower()
        
        if self.file_ext not in self.SUPPORTED_FORMATS:
            raise ValueError(f"Format non supporté: {self.file_ext}. Formats supportés: {self.SUPPORTED_FORMATS}")
    
    def load(self) -> str:
        """
        Charge le document et extrait tout le texte.
        
        Returns:
            String contenant tout le texte extrait
        """
        try:
            if self.file_ext == '.pdf':
                return self._load_pdf()
            elif self.file_ext in ['.docx', '.doc']:
                return self._load_docx()
            elif self.file_ext == '.txt':
                return self._load_txt()
            else:
                raise ValueError(f"Format non géré: {self.file_ext}")
        except Exception as e:
            print(f"❌ Erreur lors du chargement: {e}")
            return ""
    
    def _load_pdf(self) -> str:
        """Extrait le texte d'un PDF."""
        reader = PdfReader(self.file_path)
        text = ""
        
        for page_num, page in enumerate(reader.pages):
            page_text = page.extract_text()
            text += f"\n--- Page {page_num + 1} ---\n"
            text += page_text + "\n"
        
        return text
    
    def _load_docx(self) -> str:
        """Extrait le texte d'un fichier Word."""
        doc = DocxDocument(self.file_path)
        text = ""
        
        for i, para in enumerate(doc.paragraphs):
            if para.text.strip():
                text += para.text + "\n"
        
        return text
    
    def _load_txt(self) -> str:
        """Extrait le texte d'un fichier TXT."""
        with open(self.file_path, 'r', encoding='utf-8', errors='ignore') as f:
            return f.read()
    
    def load_with_metadata(self) -> List[Dict]:
        """
        Extrait le texte avec métadonnées.
        
        Returns:
            Liste de dictionnaires avec texte et métadonnées
        """
        try:
            if self.file_ext == '.pdf':
                return self._load_pdf_with_metadata()
            elif self.file_ext in ['.docx', '.doc']:
                return self._load_docx_with_metadata()
            elif self.file_ext == '.txt':
                return self._load_txt_with_metadata()
            else:
                raise ValueError(f"Format non géré: {self.file_ext}")
        except Exception as e:
            print(f"❌ Erreur: {e}")
            return []
    
    def _load_pdf_with_metadata(self) -> List[Dict]:
        """Charge PDF avec métadonnées par page."""
        reader = PdfReader(self.file_path)
        pages_data = []
        
        for page_num, page in enumerate(reader.pages):
            page_text = page.extract_text()
            
            page_data = {
                "page_number": page_num + 1,
                "text": page_text,
                "metadata": {
                    "source": os.path.basename(self.file_path),
                    "page": page_num + 1,
                    "total_pages": len(reader.pages),
                    "file_type": "pdf"
                }
            }
            pages_data.append(page_data)
        
        return pages_data
    
    def _load_docx_with_metadata(self) -> List[Dict]:
        """Charge DOCX avec métadonnées."""
        doc = DocxDocument(self.file_path)
        text = "\n".join([para.text for para in doc.paragraphs if para.text.strip()])
        
        return [{
            "page_number": 1,
            "text": text,
            "metadata": {
                "source": os.path.basename(self.file_path),
                "file_type": "docx",
                "paragraphs": len(doc.paragraphs)
            }
        }]
    
    def _load_txt_with_metadata(self) -> List[Dict]:
        """Charge TXT avec métadonnées."""
        with open(self.file_path, 'r', encoding='utf-8', errors='ignore') as f:
            text = f.read()
        
        return [{
            "page_number": 1,
            "text": text,
            "metadata": {
                "source": os.path.basename(self.file_path),
                "file_type": "txt",
                "size": os.path.getsize(self.file_path)
            }
        }]
    
    @staticmethod
    def load_multiple(directory: str) -> List[tuple]:
        """
        Charge plusieurs documents depuis un répertoire.
        
        Args:
            directory: Chemin du répertoire
            
        Returns:
            Liste de tuples (nom_fichier, texte_extrait)
        """
        if not os.path.isdir(directory):
            raise NotADirectoryError(f"Répertoire invalide: {directory}")
        
        documents = []
        
        for filename in os.listdir(directory):
            file_ext = os.path.splitext(filename)[1].lower()
            
            if file_ext in DocumentLoader.SUPPORTED_FORMATS:
                filepath = os.path.join(directory, filename)
                try:
                    loader = DocumentLoader(filepath)
                    text = loader.load()
                    
                    if text:
                        documents.append((filename, text))
                        print(f"✅ Chargé: {filename}")
                except Exception as e:
                    print(f"❌ Erreur {filename}: {e}")
        
        print(f"\n📚 Total: {len(documents)} documents chargés")
        return documents
    
    @staticmethod
    def get_supported_formats() -> List[str]:
        """Retourne la liste des formats supportés."""
        return list(DocumentLoader.SUPPORTED_FORMATS)
