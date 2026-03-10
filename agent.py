"""
RAG AI Agent - Advanced AI Assistant 2026
Multi-modal RAG with PDF, Image support, and conversation memory
"""

import os
import sys
# Set UTF-8 encoding for Windows
if sys.platform == 'win32':
    import codecs
    sys.stdout = codecs.getwriter('utf-8')(sys.stdout.buffer, 'strict')
    sys.stderr = codecs.getwriter('utf-8')(sys.stderr.buffer, 'strict')

from rag_engine import RAGAIEngine
from voice_engine import VoiceAdvocate


def print_banner():
    """Print RAG AI Agent banner"""
    banner = """
   rag ai agent by aryan chavan
     """
    print(banner)


def print_help():
    """Print available commands"""
    help_text = """
    📋 Available Commands:
    ─────────────────────────────────────────────────────────────────
    • Ask a question     - Type your question directly
    • search:<query>     - Search without generating answer
    • stats              - Show knowledge base statistics
    • memory             - Show conversation history
    • clear memory       - Clear conversation memory
    • reset              - Reset and rebuild knowledge base
    • add <file_path>   - Add new document to knowledge base
    • voice on/off      - Toggle voice output
    • help              - Show this help message
    • exit/quit         - Exit the program
    ─────────────────────────────────────────────────────────────────
    """
    print(help_text)


def main():
    """Main RAG AI Agent interface"""
    print_banner()
    
    # Initialize the RAG AI Engine
    print("\n🚀 Initializing RAG AI Agent...")
    print("   Loading knowledge base from 'data/' folder...")
    
    rag_engine = None
    try:
        # Initialize with data folder (automatically loads all PDFs and images)
        rag_engine = RAGAIEngine(data_folder="data", collection_name="rag_ai_agent")
        
        # Get initial stats
        stats = rag_engine.get_stats()
        print(f"\n✅ Knowledge Base Ready!")
        print(f"   • Documents indexed: {stats['total_chunks']} chunks")
        print(f"   • Sources: {', '.join(stats['sources'].keys())}")
        print(f"   • Embedding model: {stats['embedding_model']}")
        
    except Exception as e:
        print(f"\n❌ Error initializing RAG AI Agent: {e}")
        print("   Please check:")
        print("   1. GROQ_API_KEY is set in .env file")
        print("   2. Data folder exists with PDF/image files")
        print("   3. Dependencies are installed (pip install -r requirements.txt)")
    
    # Initialize voice with error handling
    try:
        voice = VoiceAdvocate()
    except Exception as e:
        print(f"\n⚠️ Warning: Could not initialize voice engine: {e}")
        voice = None
    
    # Voice enabled by default if available
    voice_enabled = True if voice and voice._initialized else False
    
    if voice_enabled:
        print("   🔊 Voice output enabled!")
    else:
        print("   🔇 Voice output disabled (use 'voice on' to enable)")
    
    # Welcome message
    welcome_msg = "RAG AI Agent is ready! I can answer questions based on all documents in your data folder. How can I assist you today?"
    print(f"\n🤖 {welcome_msg}")
    if voice:
        try:
            voice.speak(welcome_msg)
        except Exception as e:
            print(f"   (Voice output unavailable: {e})")
    
    print_help()
    
    # Main interaction loop
    while True:
        try:
            user_input = input("\n👤 You: ").strip()
            
            if not user_input:
                continue
            
            # Handle commands
            if user_input.lower() in ['exit', 'quit', 'bye', 'goodbye']:
                if voice:
                    voice.speak("Thank you for using RAG AI Agent. Goodbye!")
                print("\n👋 Goodbye! RAG AI Agent shutting down...")
                break
            
            elif user_input.lower() == 'help':
                print_help()
                continue
            
            elif user_input.lower() == 'stats':
                if rag_engine is None:
                    print("\n❌ RAG engine not initialized. Please check configuration.")
                    continue
                stats = rag_engine.get_stats()
                print(f"\n📊 Knowledge Base Statistics:")
                print(f"   • Total chunks: {stats['total_chunks']}")
                print(f"   • Sources: {stats['sources']}")
                print(f"   • Memory turns: {stats['memory_turns']}")
                print(f"   • Embedding model: {stats['embedding_model']}")
                continue
            
            elif user_input.lower() == 'memory':
                if rag_engine is None:
                    print("\n❌ RAG engine not initialized. Please check configuration.")
                    continue
                memory = rag_engine.memory.history
                if memory:
                    print(f"\n💬 Conversation History ({len(memory)} turns):")
                    for i, turn in enumerate(memory, 1):
                        print(f"   {i}. Q: {turn['query'][:50]}...")
                        print(f"      A: {turn['response'][:80]}...")
                else:
                    print("\n💬 No conversation history yet.")
                continue
            
            elif user_input.lower() == 'clear memory':
                if rag_engine is None:
                    print("\n❌ RAG engine not initialized. Please check configuration.")
                    continue
                rag_engine.clear_memory()
                print("\n🗑️ Conversation memory cleared!")
                continue
            
            elif user_input.lower() == 'reset':
                if rag_engine is None:
                    print("\n❌ RAG engine not initialized. Please check configuration.")
                    continue
                print("\n⚠️ Resetting knowledge base...")
                rag_engine.reset_knowledge_base()
                print("✅ Knowledge base reset complete!")
                continue
            
            elif user_input.lower() == 'voice on':
                if voice is None:
                    print("\n⚠️ Voice engine not available.")
                else:
                    voice_enabled = True
                    print("\n🔊 Voice enabled!")
                continue
            
            elif user_input.lower() == 'voice off':
                voice_enabled = False
                print("\n🔇 Voice disabled!")
                continue
            
            elif user_input.lower().startswith('add '):
                if rag_engine is None:
                    print("\n❌ RAG engine not initialized. Please check configuration.")
                    continue
                file_path = user_input[4:].strip()
                try:
                    result = rag_engine.add_document(file_path)
                    print(f"\n✅ {result}")
                except Exception as e:
                    print(f"\n❌ Error adding document: {e}")
                continue
            
            elif user_input.lower().startswith('search:'):
                if rag_engine is None:
                    print("\n❌ RAG engine not initialized. Please check configuration.")
                    continue
                query = user_input[7:].strip()
                results = rag_engine.search(query, top_k=5)
                print(f"\n🔍 Search Results for: '{query}'")
                for r in results:
                    print(f"\n   [{r['rank']}] {r['source']}")
                    print(f"   Score: {r['score']:.3f}")
                    print(f"   {r['text']}")
                continue
            
            # Check if RAG engine is initialized
            if rag_engine is None:
                print("\n❌ RAG engine not initialized. Please check configuration.")
                continue
            
            # Normal question - get answer from RAG
            print("\n🔄 Processing...")
            answer = rag_engine.ask(user_input)
            
            # Print answer
            print(f"\n🤖 RAG AI Agent: {answer}")
            
            # Speak if voice is enabled
            if voice_enabled and voice:
                try:
                    voice.speak(answer)
                except Exception as e:
                    print(f"   (Voice output error: {e})")
        
        except KeyboardInterrupt:
            print("\n\n👋 Interrupted by user. Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")
            print("   Please try again or type 'help' for available commands.")


if __name__ == "__main__":
    main()
