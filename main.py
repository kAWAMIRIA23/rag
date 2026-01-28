"""
main.py
Lightweight RAG retrieval system using TF-IDF and cosine similarity.
- Load documents from ./documents folder
- Chunk all documents
- Build TF-IDF index
- Provide an interactive CLI for queries
"""

import os
from chunker import load_documents, chunk_text
from vectorstore import VectorStore


def main():
    """
    Main application entry point.
    """
    # Set up paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    documents_dir = os.path.join(script_dir, 'documents')
    
    print("=" * 60)
    print("RAG Light - TF-IDF Retrieval System")
    print("=" * 60)
    
    # 1. Load documents
    print("\n[1] Loading documents...")
    documents = load_documents(documents_dir)
    
    if not documents:
        print("No documents found. Please add .txt files to the documents/ folder.")
        return
    
    print(f"Loaded {len(documents)} documents.\n")
    
    # 2. Chunk documents
    print("[2] Chunking documents...")
    all_chunks = []
    for doc in documents:
        chunks = chunk_text(doc['text'], doc['source_file'])
        all_chunks.extend(chunks)
        print(f"  {doc['source_file']}: {len(chunks)} chunks")
    
    print(f"\nTotal chunks: {len(all_chunks)}\n")
    
    # 3. Build vector store
    print("[3] Building TF-IDF index...")
    vector_store = VectorStore()
    vector_store.add_chunks(all_chunks)
    
    # 4. Query interface
    print("\n" + "=" * 60)
    print("Ready for queries. Enter blank query to exit.")
    print("=" * 60 + "\n")
    
    while True:
        try:
            query = input("Enter query (blank to exit): ").strip()
            
            if not query:
                print("Goodbye!")
                break
            
            # Search
            results = vector_store.search(query, k=3)
            
            # Display results
            print(f"\nQuery: \"{query}\"\n")
            print("Results:")
            
            if not results:
                print("No results found.")
            else:
                for rank, (score, metadata) in enumerate(results, 1):
                    print(f"[{rank}] Score: {score:.2f} | Source: {metadata['source_file']} | Chunk: {metadata['chunk_id']}")
                    
                    # Truncate long chunks for display
                    chunk_preview = metadata['chunk_text']
                    if len(chunk_preview) > 150:
                        chunk_preview = chunk_preview[:150] + "..."
                    
                    print(f"\"{chunk_preview}\"\n")
            
        except KeyboardInterrupt:
            print("\nExiting...")
            break
        except Exception as e:
            print(f"Error processing query: {e}\n")


if __name__ == "__main__":
    main()
