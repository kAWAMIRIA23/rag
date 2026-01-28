"""
chunker.py
Handles document loading and text chunking.
- Load all .txt files from documents folder
- Split each document into fixed-size chunks with overlap
"""

import os
from typing import List, Dict


def load_documents(documents_dir: str) -> List[Dict[str, str]]:
    """
    Load all .txt files from the documents directory.
    
    Args:
        documents_dir: Path to the documents directory
    
    Returns:
        List of dicts with keys: source_file, text
    """
    documents = []
    
    if not os.path.exists(documents_dir):
        print(f"Documents directory {documents_dir} does not exist.")
        return documents
    
    for filename in sorted(os.listdir(documents_dir)):
        if filename.endswith('.txt'):
            filepath = os.path.join(documents_dir, filename)
            try:
                with open(filepath, 'r', encoding='utf-8') as f:
                    content = f.read()
                    documents.append({
                        'source_file': filename,
                        'text': content
                    })
                    print(f"Loaded {filename}: {len(content)} characters")
            except Exception as e:
                print(f"Error loading {filename}: {e}")
    
    return documents


def chunk_text(text: str, source_file: str, chunk_size: int = 400, overlap: int = 50) -> List[Dict]:
    """
    Split text into overlapping chunks.
    
    Args:
        text: The text to chunk
        source_file: Name of the source file
        chunk_size: Size of each chunk in characters (default 400)
        overlap: Number of characters to overlap between chunks (default 50)
    
    Returns:
        List of dicts with keys: chunk_id, source_file, chunk_text
    """
    chunks = []
    chunk_index = 0
    start = 0
    
    # Handle short documents
    if len(text) <= chunk_size:
        chunk_id = f"{source_file}::chunk_{chunk_index}"
        chunks.append({
            'chunk_id': chunk_id,
            'source_file': source_file,
            'chunk_text': text.strip()
        })
        return chunks
    
    # Split into chunks with overlap
    while start < len(text):
        end = start + chunk_size
        
        # Try to break at sentence boundary if not at end
        if end < len(text):
            # Look for a period within the last 100 chars
            search_start = max(start, end - 100)
            period_pos = text.rfind('.', search_start, end)
            if period_pos != -1 and period_pos > start:
                end = period_pos + 1
        
        chunk_text = text[start:end].strip()
        
        if chunk_text:  # Only add non-empty chunks
            chunk_id = f"{source_file}::chunk_{chunk_index}"
            chunks.append({
                'chunk_id': chunk_id,
                'source_file': source_file,
                'chunk_text': chunk_text
            })
            chunk_index += 1
        
        # Move start with overlap
        start = end - overlap
        if start >= len(text):
            break
    
    return chunks
