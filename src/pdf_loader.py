"""
Module pour charger et extraire le texte des fichiers PDF.
"""

from pypdf import PdfReader
from typing import List, Tuple
import os

class PDFLoader:
    """Classe pour charger et extraire le texte des PDFs."""
    
    def __init__(self, pdf_path: str):
        """
        Initialise le loader avec le chemin du PDF.
        
        Args:
            pdf_path: Chemin vers le fichier PDF
        """
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF non trouvé: {pdf_path}")
        
        self.pdf_path = pdf_path
        
    def load(self) -> str:
        """
        Charge le PDF et extrait tout le texte.
        
        Returns:
            String contenant tout le texte extrait
        """
        try:
            reader = PdfReader(self.pdf_path)
            text = ""
            
            for page_num, page in enumerate(reader.pages):
                page_text = page.extract_text()
                text += f"\n--- Page {page_num + 1} ---\n"
                text += page_text + "\n"
            
            return text
        
        except Exception as e:
            print(f"❌ Erreur lors du chargement du PDF: {e}")
            return ""
    
    def load_with_metadata(self) -> List[dict]:
        """
        Extrait le texte avec métadonnées par page.
        
        Returns:
            Liste de dictionnaires {page_number, text, metadata}
        """
        try:
            reader = PdfReader(self.pdf_path)
            pages_data = []
            
            for page_num, page in enumerate(reader.pages):
                page_text = page.extract_text()
                
                page_data = {
                    "page_number": page_num + 1,
                    "text": page_text,
                    "metadata": {
                        "source": os.path.basename(self.pdf_path),
                        "page": page_num + 1,
                        "total_pages": len(reader.pages)
                    }
                }
                pages_data.append(page_data)
            
            return pages_data
        
        except Exception as e:
            print(f"❌ Erreur: {e}")
            return []
    
    @staticmethod
    def load_multiple(pdf_directory: str) -> List[Tuple[str, str]]:
        """
        Charge plusieurs PDFs depuis un répertoire.
        
        Args:
            pdf_directory: Chemin du répertoire contenant les PDFs
            
        Returns:
            Liste de tuples (nom_fichier, texte_extrait)
        """
        if not os.path.isdir(pdf_directory):
            raise NotADirectoryError(f"Répertoire invalide: {pdf_directory}")
        
        documents = []
        
        for filename in os.listdir(pdf_directory):
            if filename.lower().endswith('.pdf'):
                filepath = os.path.join(pdf_directory, filename)
                loader = PDFLoader(filepath)
                text = loader.load()
                
                if text:
                    documents.append((filename, text))
                    print(f"✅ Chargé: {filename}")
        
        print(f"\n📚 Total: {len(documents)} documents chargés")
        return documents
