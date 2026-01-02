#!/usr/bin/env python3
"""
Interactive Query Interface for Personal Data RAG System
"""

import os
from pathlib import Path

try:
    from langchain_community.vectorstores import Chroma
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
    print("Installing required packages...")
    os.system("pip install langchain-huggingface")
    from langchain_community.vectorstores import Chroma
    from langchain_huggingface import HuggingFaceEmbeddings

def load_vectorstore():
    """Load the existing vectorstore"""
    try:
        db_path = "chroma_failures_ds"
        embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        vectorstore = Chroma(persist_directory=db_path, embedding_function=embedding_model)
        return vectorstore
    except Exception as e:
        print(f"❌ Error loading vectorstore: {e}")
        return None

def search_documents(vectorstore, query, k=3):
    """Search documents with the given query"""
    try:
        results = vectorstore.similarity_search(query, k=k)
        return results
    except Exception as e:
        print(f"❌ Error searching: {e}")
        return []

def display_results(results, query):
    """Display search results in a nice format"""
    print(f"\n🔍 Results for: '{query}'")
    print("=" * 60)
    
    if not results:
        print("❌ No results found.")
        return
    
    for i, doc in enumerate(results, 1):
        print(f"\n📄 Result {i}")
        print(f"📁 Source: {doc.metadata.get('source', 'Unknown')}")
        print(f"📝 Type: {doc.metadata.get('type', 'Unknown')}")
        print("-" * 40)
        
        # Display content with better formatting
        content = doc.page_content.strip()
        if len(content) > 300:
            content = content[:300] + "..."
        
        # Split content into lines for better readability
        lines = content.split('\n')
        for line in lines[:10]:  # Show first 10 lines
            if line.strip():
                print(f"  {line.strip()}")
        
        if len(lines) > 10:
            print(f"  ... ({len(lines) - 10} more lines)")

def interactive_query():
    """Interactive query interface"""
    print("🚀 Personal Data RAG Query Interface")
    print("=" * 50)
    
    # Load the vectorstore
    print("📂 Loading your personal data...")
    vectorstore = load_vectorstore()
    
    if not vectorstore:
        print("❌ Could not load vectorstore. Please run personal_data_source_fixed.py first.")
        return
    
    print(f"✅ Loaded vectorstore with {vectorstore._collection.count()} documents")
    
    # Show available documents
    print("\n📚 Your available documents:")
    try:
        # Get a sample of documents to show what's available
        sample_results = vectorstore.similarity_search("", k=5)
        sources = set()
        for doc in sample_results:
            source = doc.metadata.get('source', 'Unknown')
            if source not in sources:
                sources.add(source)
                print(f"  • {source}")
    except:
        print("  • Documents loaded successfully")
    
    print("\n💡 Example questions you can ask:")
    print("  • 'How do I create a Django project?'")
    print("  • 'What are the Django commands?'")
    print("  • 'How to run Django server?'")
    print("  • 'What are the virtual environment commands?'")
    print("  • 'How to migrate Django apps?'")
    print("  • 'What are the GitHub recovery codes?'")
    
    print("\n" + "=" * 50)
    
    while True:
        try:
            # Get user query
            query = input("\n❓ Ask a question (or type 'quit' to exit): ").strip()
            
            if query.lower() in ['quit', 'exit', 'q']:
                print("👋 Goodbye!")
                break
            
            if not query:
                print("⚠️  Please enter a question.")
                continue
            
            # Search for results
            print(f"\n🔍 Searching for: '{query}'")
            results = search_documents(vectorstore, query, k=3)
            
            # Display results
            display_results(results, query)
            
            # Ask if user wants to see more results
            if results:
                more = input("\n🤔 Want to see more results? (y/n): ").strip().lower()
                if more in ['y', 'yes']:
                    more_results = search_documents(vectorstore, query, k=5)
                    display_results(more_results, query)
            
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")

def quick_query(query, k=3):
    """Quick query function for single questions"""
    vectorstore = load_vectorstore()
    if not vectorstore:
        print("❌ Could not load vectorstore. Please run personal_data_source_fixed.py first.")
        return
    
    results = search_documents(vectorstore, query, k)
    display_results(results, query)

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        # If query is provided as command line argument
        query = " ".join(sys.argv[1:])
        print(f"🔍 Quick search for: '{query}'")
        quick_query(query)
    else:
        # Interactive mode
        interactive_query() 