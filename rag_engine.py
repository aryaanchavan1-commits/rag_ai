"""
RAG AI Agent - Advanced RAG Engine 2026
Multi-modal RAG with PDF, Image support, Hybrid Search, and Memory
"""

import os
import glob
import hashlib
import threading
import queue
from datetime import datetime
from typing import List, Dict, Optional, Tuple, Any
import json
import io
# PDF & Document Processing
from pypdf import PdfReader
import pymupdf

# Image Processing
from PIL import Image
import pytesseract
# Embeddings & Vector Store
from sentence_transformers import SentenceTransformer
from chromadb import PersistentClient
from chromadb.config import Settings

# LLM & Chat
from groq import Groq

# Hybrid Search
from rank_bm25 import BM25Okapi
import numpy as np

# Text Processing
import re
import tiktoken

# Environment
from dotenv import load_dotenv

load_dotenv()


class AdvancedChunker:
    """2026 Advanced text chunking with overlapping and semantic boundaries"""
    
    def __init__(self, chunk_size: int = 1000, overlap: int = 200):
        self.chunk_size = chunk_size
        self.overlap = overlap
        try:
            self.enc = tiktoken.get_encoding("cl100k_base")
        except:
            self.enc = None
    
    def chunk_text(self, text: str, source: str = "unknown") -> List[Dict]:
        """Split text into overlapping chunks with metadata"""
        chunks = []
        
        # Clean text
        text = self._clean_text(text)
        
        # Split by semantic boundaries
        sections = self._split_by_sections(text)
        
        chunk_id = 0
        for section in sections:
            if len(section) < 100:
                continue
                
            # If section is small, add as is
            if len(section) <= self.chunk_size:
                chunks.append({
                    "id": f"chunk_{source}_{chunk_id}",
                    "text": section,
                    "source": source,
                    "chunk_id": chunk_id,
                    "tokens": len(self.enc.encode(section)) if self.enc else len(section.split())
                })
                chunk_id += 1
            else:
                # Split large sections
                sub_chunks = self._split_large_section(section, source, chunk_id)
                chunks.extend(sub_chunks)
                chunk_id = len(chunks)
        
        return chunks
    
    def _clean_text(self, text: str) -> str:
        """Clean and normalize text"""
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        # Remove special characters but keep punctuation
        text = re.sub(r'[^\w\s.,!?;:\-\'"()]', '', text)
        return text.strip()
    
    def _split_by_sections(self, text: str) -> List[str]:
        """Split text by natural semantic boundaries"""
        # Split by double newlines or numbered sections
        sections = re.split(r'\n\s*\n|(?=\d+\.\s)|(?=\[Article)|(?=\[Section)', text)
        return [s.strip() for s in sections if s.strip()]
    
    def _split_large_section(self, text: str, source: str, start_id: int) -> List[Dict]:
        """Split large sections with overlapping windows"""
        chunks = []
        tokens = text.split()
        
        for i in range(0, len(tokens), self.chunk_size - self.overlap):
            chunk_tokens = tokens[i:i + self.chunk_size]
            chunk_text = ' '.join(chunk_tokens)
            
            chunks.append({
                "id": f"chunk_{source}_{start_id}",
                "text": chunk_text,
                "source": source,
                "chunk_id": start_id,
                "tokens": len(chunk_tokens)
            })
            start_id += 1
            
            if i + self.chunk_size >= len(tokens):
                break
                
        return chunks


class ImageProcessor:
    """Extract text from images using OCR"""
    
    def __init__(self):
        self.ocr_available = self._check_tesseract()
    
    def _check_tesseract(self) -> bool:
        """Check if tesseract is available"""
        try:
            pytesseract.get_tesseract_version()
            return True
        except:
            print("Warning: Tesseract not found. Image OCR disabled.")
            return False
    
    def extract_from_image(self, image_path: str) -> str:
        """Extract text from image file"""
        if not self.ocr_available:
            return ""
        
        try:
            image = Image.open(image_path)
            text = pytesseract.image_to_string(image)
            return text.strip()
        except Exception as e:
            print(f"Error processing image {image_path}: {e}")
            return ""
    
    def extract_from_pdf_images(self, pdf_path: str) -> List[Tuple[int, str]]:
        """Extract images from PDF pages"""
        images_text = []
        try:
            doc = pymupdf.open(pdf_path)
            for page_num, page in enumerate(doc):
                images = page.get_images()
                if images:
                    for img in images:
                        pix = page.get_pixmap(matrix=pymupdf.Matrix(2, 2))
                        img_data = pix.tobytes("png")
                        img = Image.open(io.BytesIO(img_data))
                        text = pytesseract.image_to_string(img)
                        if text.strip():
                            images_text.append((page_num, text))
        except Exception as e:
            print(f"Error extracting PDF images: {e}")
        
        return images_text


class HybridSearch:
    """Hybrid search combining BM25 and vector search"""
    
    def __init__(self):
        self.bm25 = None
        self.corpus = []
        self.corpus_ids = []
    
    def index(self, chunks: List[Dict]):
        """Build BM25 index"""
        self.corpus = [c["text"] for c in chunks]
        self.corpus_ids = [c["id"] for c in chunks]
        
        if self.corpus:
            tokenized = [doc.split() for doc in self.corpus]
            self.bm25 = BM25Okapi(tokenized)
    
    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        """Search using BM25"""
        if not self.bm25 or not self.corpus:
            return []
        
        tokenized_query = query.split()
        scores = self.bm25.get_scores(tokenized_query)
        
        # Get top-k results
        top_indices = np.argsort(scores)[-top_k:][::-1]
        
        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                results.append({
                    "id": self.corpus_ids[idx],
                    "text": self.corpus[idx],
                    "score": scores[idx]
                })
        
        return results


class ConversationMemory:
    """2026 Advanced conversation memory with relevance scoring"""
    
    def __init__(self, max_turns: int = 10):
        self.max_turns = max_turns
        self.history = []
    
    def add_turn(self, query: str, response: str):
        """Add a conversation turn"""
        self.history.append({
            "query": query,
            "response": response,
            "timestamp": datetime.now().isoformat()
        })
        
        # Keep only last max_turns
        if len(self.history) > self.max_turns:
            self.history = self.history[-self.max_turns:]
    
    def get_context(self, current_query: str = "") -> str:
        """Get relevant conversation context"""
        if not self.history:
            return ""
        
        context_parts = ["Previous conversation:"]
        for i, turn in enumerate(self.history[-5:], 1):
            context_parts.append(f"{i}. User: {turn['query']}")
            context_parts.append(f"   Assistant: {turn['response'][:200]}...")
        
        return "\n".join(context_parts)
    
    def clear(self):
        """Clear conversation history"""
        self.history = []


class RAGAIEngine:
    """
    Advanced RAG AI Agent Engine 2026
    
    Features:
    - Multi-PDF support (all PDFs in data folder)
    - Image OCR support
    - Hybrid search (BM25 + Vector)
    - Advanced chunking with overlap
    - Conversation memory
    - Streaming responses
    - Source attribution
    """
    
    def __init__(self, data_folder: str = "data", collection_name: str = "rag_ai_agent"):
        # Initialize Groq client
        self.groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        
        # Initialize embedding model with fallback options
        print("Loading embedding model...")
        self.embed_model, self.embed_model_name = self._load_embedding_model()
        
        # Initialize components
        self.chunker = AdvancedChunker(chunk_size=800, overlap=150)
        self.image_processor = ImageProcessor()
        self.hybrid_search = HybridSearch()
        self.memory = ConversationMemory(max_turns=10)
        
        # Data folder
        self.data_folder = data_folder
        
        # Initialize ChromaDB vector store
        print("Initializing vector database...")
        self.chroma_client = PersistentClient(
            path="./vector_db",
            settings=Settings(anonymized_telemetry=False)
        )
        self.collection = self.chroma_client.get_or_create_collection(
            name=collection_name,
            metadata={"description": "RAG AI Agent Knowledge Base 2026"}
        )
        
        # Check if data needs processing
        self._check_and_process_data()
        
        # Build hybrid search index
        self._build_hybrid_index()
        
        print(f"RAG AI Agent initialized successfully!")
        print(f"  - Collection: {collection_name}")
        print(f"  - Documents indexed: {self.collection.count()}")
    
    def _load_embedding_model(self) -> Tuple[Any, str]:
        """Load embedding model with multiple fallback options - lighter models first"""
        # Lighter models first to avoid memory issues
        models_to_try = [
            'sentence-transformers/all-MiniLM-L6-v2',  # Lightest - 384 dim
            'sentence-transformers/all-mpnet-base-v2',  # Medium - 768 dim
            'intfloat/e5-small-v2',  # Light - 384 dim
            'BAAI/bge-base-en-v1.5',  # Larger - 768 dim
            'intfloat/e5-base-v2',  # Larger - 768 dim
        ]
        
        for model_name in models_to_try:
            try:
                print(f"  Attempting to load: {model_name}")
                model = SentenceTransformer(model_name)
                # Test the model with a simple encoding
                _ = model.encode("test")
                print(f"  Successfully loaded: {model_name}")
                return model, model_name
            except MemoryError:
                print(f"  Memory error with {model_name}, trying lighter model...")
                continue
            except Exception as e:
                error_msg = str(e)
                print(f"  Failed to load {model_name}: {error_msg[:60]}")
                # If it's a download issue, continue to next model
                if "HTTPError" in error_msg or "Connect" in error_msg or "404" in error_msg:
                    continue
                # For other errors, also try next model
                continue
        
        # If all models fail, raise an error with helpful message
        raise RuntimeError(
            "Failed to load any embedding model. Please check your internet connection "
            "and ensure HuggingFace dependencies are properly installed."
        )
    
    def _check_and_process_data(self):
        """Check and process all data in the data folder"""
        # Get all PDFs
        pdf_files = glob.glob(os.path.join(self.data_folder, "*.pdf"))
        
        # Get all images
        image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.gif', '*.bmp', '*.tiff']
        image_files = []
        for ext in image_extensions:
            image_files.extend(glob.glob(os.path.join(self.data_folder, ext)))
        
        total_files = len(pdf_files) + len(image_files)
        
        if total_files == 0:
            print("Warning: No PDF or image files found in data folder!")
            return
        
        print(f"Found {len(pdf_files)} PDFs and {len(image_files)} images to process")
        
        # Process each file
        for pdf_file in pdf_files:
            self._process_file(pdf_file, "pdf")
        
        for image_file in image_files:
            self._process_file(image_file, "image")
        
        print(f"Processing complete! Total documents: {self.collection.count()}")
    
    def _process_file(self, file_path: str, file_type: str):
        """Process a single PDF or image file"""
        filename = os.path.basename(file_path)
        
        # Create a hash of the file to check if already processed
        file_hash = hashlib.md5(f"{filename}_{os.path.getmtime(file_path)}".encode()).hexdigest()
        
        # Check if collection has this file's content
        existing = self.collection.get(where={"source": filename})
        if len(existing.get('ids', [])) > 0:
            print(f"Skipping {filename} - already indexed")
            return
        
        print(f"Processing: {filename}...")
        
        chunks = []
        
        if file_type == "pdf":
            chunks = self._extract_pdf_content(file_path, filename)
        elif file_type == "image":
            chunks = self._extract_image_content(file_path, filename)
        
        if chunks:
            # Add to vector store
            documents = [c["text"] for c in chunks]
            ids = [c["id"] for c in chunks]
            embeddings = self.embed_model.encode(documents).tolist()
            
            # Add metadata
            metadatas = [{"source": c["source"], "chunk_id": c["chunk_id"]} for c in chunks]
            
            self.collection.add(
                documents=documents,
                ids=ids,
                embeddings=embeddings,
                metadatas=metadatas
            )
            
            print(f"Indexed {len(chunks)} chunks from {filename}")
    
    def _extract_pdf_content(self, pdf_path: str, filename: str) -> List[Dict]:
        """Extract and chunk content from PDF"""
        chunks = []
        
        try:
            # Try with pypdf first
            reader = PdfReader(pdf_path)
            full_text = ""
            
            for i, page in enumerate(reader.pages):
                text = page.extract_text()
                if text:
                    full_text += f"\n--- Page {i+1} ---\n"
                    full_text += text
            
            if full_text.strip():
                page_chunks = self.chunker.chunk_text(full_text, source=filename)
                chunks.extend(page_chunks)
            
            # Also try to extract images from PDF
            images_text = self.image_processor.extract_from_pdf_images(pdf_path)
            for page_num, text in images_text:
                if text.strip():
                    img_chunks = self.chunker.chunk_text(
                        f"[Image from Page {page_num+1}]\n{text}",
                        source=f"{filename}_images"
                    )
                    chunks.extend(img_chunks)
                    
        except Exception as e:
            print(f"Error processing PDF {filename}: {e}")
            
            # Try with pymupdf as fallback
            try:
                doc = pymupdf.open(pdf_path)
                full_text = ""
                for page_num, page in enumerate(doc):
                    text = page.get_text()
                    full_text += f"\n--- Page {page_num+1} ---\n"
                    full_text += text
                
                if full_text.strip():
                    page_chunks = self.chunker.chunk_text(full_text, source=filename)
                    chunks.extend(page_chunks)
            except Exception as e2:
                print(f"Fallback also failed: {e2}")
        
        return chunks
    
    def _extract_image_content(self, image_path: str, filename: str) -> List[Dict]:
        """Extract text from image using OCR"""
        chunks = []
        
        text = self.image_processor.extract_from_image(image_path)
        
        if text and len(text) > 10:
            img_chunks = self.chunker.chunk_text(text, source=filename)
            chunks.extend(img_chunks)
            print(f"Extracted {len(img_chunks)} chunks from image {filename}")
        
        return chunks
    
    def _build_hybrid_index(self):
        """Build BM25 index for hybrid search"""
        print("Building hybrid search index...")
        
        # Get all documents from ChromaDB
        all_docs = self.collection.get()
        
        if all_docs.get('documents'):
            chunks = []
            for i, doc in enumerate(all_docs['documents']):
                chunks.append({
                    "id": all_docs['ids'][i],
                    "text": doc
                })
            
            self.hybrid_search.index(chunks)
            print("Hybrid search index built!")
    
    def _retrieve(self, query: str, top_k: int = 5) -> List[Dict]:
        """Hybrid retrieval using vector + BM25 search"""
        results = []
        
        # 1. Vector search
        query_embedding = self.embed_model.encode([query]).tolist()
        vector_results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=top_k * 2
        )
        
        # 2. BM25 search
        bm25_results = self.hybrid_search.search(query, top_k=top_k * 2)
        
        # 3. Combine and rerank results
        combined = {}
        
        # Add vector results
        if vector_results.get('documents'):
            for i, doc in enumerate(vector_results['documents'][0]):
                doc_id = vector_results['ids'][0][i]
                combined[doc_id] = {
                    "text": doc,
                    "source": vector_results['metadatas'][0][i].get('source', 'unknown'),
                    "vector_score": 1 - (i * 0.1),  # Simple score based on rank
                    "bm25_score": 0
                }
        
        # Add BM25 results
        for result in bm25_results:
            doc_id = result["id"]
            if doc_id in combined:
                combined[doc_id]["bm25_score"] = result["score"]
            else:
                # Get full document from ChromaDB
                doc_data = self.collection.get(ids=[doc_id])
                if doc_data.get('documents'):
                    combined[doc_id] = {
                        "text": doc_data['documents'][0],
                        "source": doc_data['metadatas'][0].get('source', 'unknown') if doc_data.get('metadatas') else 'unknown',
                        "vector_score": 0,
                        "bm25_score": result["score"]
                    }
        
        # Rerank by combined score
        reranked = sorted(
            combined.values(),
            key=lambda x: x.get('vector_score', 0) + x.get('bm25_score', 0) * 0.5,
            reverse=True
        )
        
        return reranked[:top_k]
    
    def ask(self, query: str, use_memory: bool = True) -> str:
        """
        Ask a question to the RAG AI Agent
        
        Args:
            query: User question
            use_memory: Whether to use conversation memory
            
        Returns:
            Generated answer with sources
        """
        # Get conversation memory context
        memory_context = ""
        if use_memory:
            memory_context = self.memory.get_context(query)
        
        # Retrieve relevant documents
        retrieved = self._retrieve(query, top_k=5)
        
        if not retrieved:
            return "I don't have enough information to answer that question. Please try rephrasing or adding more context."
        
        # Build context from retrieved documents
        context_parts = []
        sources = set()
        
        for i, doc in enumerate(retrieved, 1):
            context_parts.append(f"[Document {i} from {doc['source']}]:\n{doc['text'][:500]}")
            sources.add(doc['source'])
        
        context = "\n\n".join(context_parts)
        
        # Build system prompt
        system_prompt = f"""You are RAG AI Agent - An advanced AI assistant powered by 2026 RAG technology.

You have access to a comprehensive knowledge base that includes multiple documents (PDFs and images).
Your task is to provide accurate, helpful answers based ONLY on the provided context.

Guidelines:
1. Always base your answers on the provided context
2. If the context doesn't contain enough information, say so honestly
3. Provide clear, well-structured answers
4. Cite sources when possible
5. Be concise but thorough

{memory_context}

Available Context:
{context}

Instructions:
- Answer the user's question based on the context provided
- If you use information from specific documents, mention the source
- If you don't know the answer, say so clearly"""

        # Generate response using Groq
        response = self.groq_client.chat.completions.create(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": query}
            ],
            model="llama-3.3-70b-versatile",
            temperature=0.3,
            max_tokens=2000
        )
        
        answer = response.choices[0].message.content
        
        # Add sources to answer
        if sources:
            source_list = ", ".join(sorted(sources))
            answer += f"\n\n📚 *Sources: {source_list}*"
        
        # Save to memory
        if use_memory:
            self.memory.add_turn(query, answer)
        
        return answer
    
    def ask_streaming(self, query: str):
        """Streaming version of ask - yields chunks"""
        # Get conversation memory context
        memory_context = self.memory.get_context(query)
        
        # Retrieve relevant documents
        retrieved = self._retrieve(query, top_k=5)
        
        if not retrieved:
            yield "I don't have enough information to answer that question."
            return
        
        # Build context
        context_parts = []
        sources = set()
        
        for i, doc in enumerate(retrieved, 1):
            context_parts.append(f"[Document {i}]:\n{doc['text'][:500]}")
            sources.add(doc['source'])
        
        context = "\n\n".join(context_parts)
        
        system_prompt = f"""You are RAG AI Agent - Advanced 2026 AI Assistant.

Context:
{context}

{memory_context}

Answer the user's question based on the context provided."""

        # Stream response
        response = self.groq_client.chat.completions.create(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": query}
            ],
            model="llama-3.3-70b-versatile",
            temperature=0.3,
            stream=True
        )
        
        for chunk in response:
            if chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
    
    def search(self, query: str, top_k: int = 10) -> List[Dict]:
        """Direct search without LLM generation"""
        results = self._retrieve(query, top_k=top_k)
        
        formatted_results = []
        for i, doc in enumerate(results, 1):
            formatted_results.append({
                "rank": i,
                "source": doc['source'],
                "text": doc['text'][:300] + "..." if len(doc['text']) > 300 else doc['text'],
                "score": doc.get('vector_score', 0) + doc.get('bm25_score', 0)
            })
        
        return formatted_results
    
    def add_document(self, file_path: str):
        """Add a new document to the knowledge base"""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        
        file_type = "pdf" if file_path.lower().endswith('.pdf') else "image"
        self._process_file(file_path, file_type)
        
        # Rebuild hybrid index
        self._build_hybrid_index()
        
        return f"Successfully added {os.path.basename(file_path)} to knowledge base"
    
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about the knowledge base"""
        all_docs = self.collection.get()
        
        sources = {}
        for meta in all_docs.get('metadatas', []):
            source = meta.get('source', 'unknown')
            sources[source] = sources.get(source, 0) + 1
        
        return {
            "total_chunks": self.collection.count(),
            "sources": sources,
            "memory_turns": len(self.memory.history),
            "embedding_model": self.embed_model_name
        }
    
    def clear_memory(self):
        """Clear conversation memory"""
        self.memory.clear()
        print("Conversation memory cleared!")
    
    def reset_knowledge_base(self):
        """Reset and rebuild the entire knowledge base"""
        print("Resetting knowledge base...")
        self.chroma_client.delete_collection(name=self.collection.name)
        self.collection = self.chroma_client.get_or_create_collection(
            name="rag_ai_agent",
            metadata={"description": "RAG AI Agent Knowledge Base 2026"}
        )
        self._check_and_process_data()
        self._build_hybrid_index()
        print("Knowledge base reset complete!")


# Backwards compatibility alias
class GroqLegalRAG(RAGAIEngine):
    """Legacy compatibility class"""
    def __init__(self, pdf_path=None):
        super().__init__()
