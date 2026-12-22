"""
SalesMind AI - Interactive RAG Testing Chat
============================================
Terminal-based chat interface for testing the RAG system.

Features:
- Real-time chat with RAG-powered responses
- Shows retrieved documents with similarity scores
- Displays retrieval and generation timing
- Conversation history support
- Multiple testing commands
- Beautiful terminal UI

Usage:
    python scripts/test_rag_chat.py
    
    Or with team ID:
    python scripts/test_rag_chat.py --team-id test_team_123
"""

import asyncio
import sys
from pathlib import Path
from datetime import datetime
from typing import List, Tuple, Optional
from dotenv import load_dotenv

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Load environment
env_path = PROJECT_ROOT / ".env"
load_dotenv(dotenv_path=env_path)

from app.database import AsyncSessionLocal, init_db
from app.models import Document
from app.services import get_rag_pipeline
from sqlalchemy import select, func


class Colors:
    """ANSI color codes for terminal"""
    HEADER = '\033[95m'
    BLUE = '\033[94m'
    CYAN = '\033[96m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'


class RAGChat:
    """Interactive RAG chat interface"""
    
    def __init__(self, team_id: str = "test_team", dataset_filter: str = None):
        self.team_id = team_id
        self.dataset_filter = dataset_filter
        self.rag_pipeline = get_rag_pipeline()
        self.conversation_id = None
        self.message_count = 0
        
    def print_header(self):
        """Print welcome header"""
        print("\n" + "=" * 70)
        print(f"{Colors.BOLD}{Colors.CYAN}         SalesMind AI - RAG Testing Chat{Colors.ENDC}")
        print("=" * 70)
        print(f"{Colors.YELLOW}Team ID:{Colors.ENDC} {self.team_id}")
        if self.dataset_filter:
            dataset_names = {
                "fashion_boutique_dataset.csv": "Fashion Boutique",
                "products.csv": "Products",
                "nike_data_2022_09.csv": "Nike"
            }
            display_name = dataset_names.get(self.dataset_filter, self.dataset_filter)
            print(f"{Colors.YELLOW}Dataset Filter:{Colors.ENDC} {Colors.GREEN}{display_name}{Colors.ENDC} ({self.dataset_filter})")
        else:
            print(f"{Colors.YELLOW}Dataset Filter:{Colors.ENDC} {Colors.CYAN}All datasets{Colors.ENDC}")
        print(f"{Colors.YELLOW}Time:{Colors.ENDC} {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 70 + "\n")
    
    def print_help(self):
        """Print help information"""
        print(f"\n{Colors.BOLD}Available Commands:{Colors.ENDC}")
        print(f"  {Colors.CYAN}/help{Colors.ENDC}     - Show this help message")
        print(f"  {Colors.CYAN}/stats{Colors.ENDC}    - Show database statistics")
        print(f"  {Colors.CYAN}/clear{Colors.ENDC}    - Clear conversation history")
        print(f"  {Colors.CYAN}/search <query>{Colors.ENDC} - Search documents only (no AI response)")
        print(f"  {Colors.CYAN}/dataset <name>{Colors.ENDC}  - Switch dataset filter (fashion, products, nike, none)")
        print(f"  {Colors.CYAN}/exit{Colors.ENDC}     - Exit the chat")
        print(f"\n{Colors.BOLD}Dataset Filters:{Colors.ENDC}")
        print(f"  {Colors.CYAN}fashion{Colors.ENDC}  - fashion_boutique_dataset.csv")
        print(f"  {Colors.CYAN}products{Colors.ENDC} - products.csv")
        print(f"  {Colors.CYAN}nike{Colors.ENDC}     - nike_data_2022_09.csv")
        print(f"  {Colors.CYAN}none{Colors.ENDC}     - Search all datasets (default)")
        print(f"\n{Colors.BOLD}Tips:{Colors.ENDC}")
        print(f"  - Ask questions about products, pricing, features")
        print(f"  - Try: 'What monitors do you have?'")
        print(f"  - Try: 'Show me products under $500'")
        print(f"  - Try: 'What's the best smartphone?'\n")
    
    async def show_stats(self, db):
        """Show database statistics"""
        print(f"\n{Colors.BOLD}[STATS] Database Statistics:{Colors.ENDC}")
        
        # Total documents
        total_result = await db.execute(select(func.count(Document.id)))
        total = total_result.scalar()
        print(f"   Total documents: {Colors.GREEN}{total}{Colors.ENDC}")
        
        # By source
        source_result = await db.execute(
            select(Document.source, func.count(Document.id))
            .group_by(Document.source)
        )
        sources = source_result.all()
        
        if sources:
            print(f"\n   {Colors.BOLD}By source:{Colors.ENDC}")
            for source, count in sources:
                print(f"      • {source}: {Colors.GREEN}{count}{Colors.ENDC}")
        
        # By type
        type_result = await db.execute(
            select(Document.document_type, func.count(Document.id))
            .group_by(Document.document_type)
        )
        types = type_result.all()
        
        if types:
            print(f"\n   {Colors.BOLD}By type:{Colors.ENDC}")
            for doc_type, count in types:
                print(f"      • {doc_type}: {Colors.GREEN}{count}{Colors.ENDC}")
        
        # With embeddings
        embedding_result = await db.execute(
            select(func.count(Document.id))
            .where(Document.embedding.isnot(None))
        )
        with_embeddings = embedding_result.scalar()
        print(f"\n   With embeddings: {Colors.GREEN}{with_embeddings}{Colors.ENDC}")
        print()
    
    async def search_only(self, db, query: str):
        """Search documents without generating AI response"""
        print(f"\n{Colors.YELLOW}[SEARCH] Searching for:{Colors.ENDC} {query}")
        
        import time
        start_time = time.time()
        
        # Get embedding service from RAG pipeline
        embedding_service = self.rag_pipeline.embedding_service
        query_embedding = embedding_service.encode(query)
        
        # Build where clause with optional dataset filter
        where_conditions = [
            Document.is_active == True,
            Document.embedding.isnot(None)
        ]
        
        if self.dataset_filter:
            where_conditions.append(Document.source == self.dataset_filter)
        
        # Search documents
        stmt = select(
            Document,
            (1 - Document.embedding.cosine_distance(query_embedding)).label("similarity")
        ).where(
            *where_conditions
        ).order_by(
            (1 - Document.embedding.cosine_distance(query_embedding)).desc()
        ).limit(10)
        
        result = await db.execute(stmt)
        documents = result.all()
        
        search_time = time.time() - start_time
        
        if documents:
            print(f"{Colors.GREEN}[OK] Found {len(documents)} documents{Colors.ENDC} ({search_time:.2f}s)\n")
            
            for idx, (doc, similarity) in enumerate(documents, 1):
                # Color code by similarity
                if similarity >= 0.7:
                    sim_color = Colors.GREEN
                elif similarity >= 0.5:
                    sim_color = Colors.YELLOW
                else:
                    sim_color = Colors.RED
                
                print(f"{Colors.BOLD}[{idx}]{Colors.ENDC} {sim_color}[{similarity:.3f}]{Colors.ENDC} {doc.title}")
                print(f"    {Colors.CYAN}Type:{Colors.ENDC} {doc.document_type} | {Colors.CYAN}Source:{Colors.ENDC} {doc.source}")
                
                # Show content preview
                content_preview = doc.content[:150].replace('\n', ' ')
                print(f"    {Colors.CYAN}Content:{Colors.ENDC} {content_preview}...")
                print()
        else:
            print(f"{Colors.RED}[ERR] No documents found{Colors.ENDC}\n")
    
    async def chat(self, db, query: str):
        """Process chat query with RAG"""
        import time
        
        print(f"\n{Colors.YELLOW}[SEARCH] Processing query...{Colors.ENDC}")
        start_time = time.time()
        
        try:
            # Generate response with RAG pipeline
            response = await self.rag_pipeline.generate_answer(
                db=db,
                query=query,
                team_id=self.team_id,
                conversation_history=None,  # Could add history support
                dataset_filter=self.dataset_filter,
            )
            
            total_time = time.time() - start_time
            
            # Display retrieved documents
            if response.get("sources", {}).get("documents"):
                docs = response["sources"]["documents"]
                print(f"\n{Colors.GREEN}[DOCS] Retrieved {len(docs)} relevant documents:{Colors.ENDC}")
                
                for idx, doc in enumerate(docs[:5], 1):  # Show top 5
                    similarity = doc.get("similarity", 0)
                    
                    # Color code by similarity
                    if similarity >= 0.7:
                        sim_color = Colors.GREEN
                    elif similarity >= 0.5:
                        sim_color = Colors.YELLOW
                    else:
                        sim_color = Colors.RED
                    
                    print(f"   {Colors.BOLD}[{idx}]{Colors.ENDC} {sim_color}[{similarity:.3f}]{Colors.ENDC} {doc.get('title', 'Unknown')[:60]}...")
            
            # Display AI response
            print(f"\n{Colors.BOLD}{Colors.CYAN}[AI] SalesMind AI:{Colors.ENDC}\n")
            # Handle Unicode encoding for Windows terminal
            answer = response.get('answer', 'No response generated')
            try:
                print(f"{answer}\n")
            except UnicodeEncodeError:
                # Replace problematic characters
                clean_answer = answer.encode('ascii', 'replace').decode('ascii')
                print(f"{clean_answer}\n")
            
            # Display metadata
            metadata = response.get('metadata', {})
            if metadata:
                print(f"{Colors.YELLOW}[TIME] Timing:{Colors.ENDC}")
                print(f"   Retrieval: {metadata.get('retrieval_time_ms', 0):.0f}ms")
                print(f"   Generation: {metadata.get('generation_time_ms', 0):.0f}ms")
                print(f"   Total: {metadata.get('total_time_ms', 0):.0f}ms")
            else:
                print(f"{Colors.YELLOW}[TIME] Total time: {total_time:.2f}s{Colors.ENDC}")
            
            # Store conversation ID
            self.conversation_id = response.get('conversation_id')
            self.message_count += 1
            
        except Exception as e:
            print(f"\n{Colors.RED}[ERR] Error: {str(e)}{Colors.ENDC}\n")
            import traceback
            print(f"{Colors.RED}{traceback.format_exc()}{Colors.ENDC}")
    
    async def run(self):
        """Run the interactive chat loop"""
        self.print_header()
        
        # Initialize database
        print(f"{Colors.YELLOW}Initializing...{Colors.ENDC}")
        await init_db()
        print(f"{Colors.GREEN}[OK] Database connected{Colors.ENDC}")
        print(f"{Colors.GREEN}[OK] RAG pipeline ready{Colors.ENDC}")
        print(f"{Colors.GREEN}[OK] Groq LLM configured{Colors.ENDC}")
        
        self.print_help()
        
        print("-" * 70)
        print(f"\n{Colors.BOLD}Ready! Ask me anything about products.{Colors.ENDC}\n")
        
        # Main chat loop
        async with AsyncSessionLocal() as db:
            while True:
                try:
                    # Get user input
                    user_input = input(f"{Colors.BOLD}{Colors.GREEN}You:{Colors.ENDC} ").strip()
                    
                    if not user_input:
                        continue
                    
                    # Handle commands
                    if user_input.startswith('/'):
                        command = user_input.lower().split()[0]
                        
                        if command == '/exit' or command == '/quit':
                            print(f"\n{Colors.YELLOW}[BYE] Goodbye!{Colors.ENDC}\n")
                            break
                        
                        elif command == '/help':
                            self.print_help()
                        
                        elif command == '/stats':
                            await self.show_stats(db)
                        
                        elif command == '/clear':
                            self.conversation_id = None
                            self.message_count = 0
                            print(f"\n{Colors.GREEN}[OK] Conversation cleared{Colors.ENDC}\n")
                        
                        elif command == '/search':
                            # Extract query after /search
                            query = user_input[7:].strip()
                            if query:
                                await self.search_only(db, query)
                            else:
                                print(f"{Colors.RED}Usage: /search <query>{Colors.ENDC}\n")
                        
                        elif command == '/dataset':
                            # Handle dataset filter
                            args = user_input.split()
                            if len(args) > 1:
                                dataset_arg = args[1].lower()
                                dataset_map = {
                                    "fashion": "fashion_boutique_dataset.csv",
                                    "products": "products.csv",
                                    "nike": "nike_data_2022_09.csv",
                                    "none": None,
                                }
                                
                                if dataset_arg in dataset_map:
                                    self.dataset_filter = dataset_map[dataset_arg]
                                    if self.dataset_filter:
                                        print(f"\n{Colors.GREEN}[OK] Dataset filter set to: {dataset_arg} ({self.dataset_filter}){Colors.ENDC}\n")
                                    else:
                                        print(f"\n{Colors.GREEN}[OK] Dataset filter cleared - searching all datasets{Colors.ENDC}\n")
                                else:
                                    print(f"{Colors.RED}Unknown dataset: {dataset_arg}. Use: fashion, products, nike, or none{Colors.ENDC}\n")
                            else:
                                print(f"{Colors.RED}Usage: /dataset <fashion|products|nike|none>{Colors.ENDC}\n")
                        
                        else:
                            print(f"{Colors.RED}Unknown command. Type /help for available commands.{Colors.ENDC}\n")
                    
                    else:
                        # Regular chat query
                        await self.chat(db, user_input)
                    
                    print("─" * 70 + "\n")
                
                except KeyboardInterrupt:
                    print(f"\n\n{Colors.YELLOW}[BYE] Interrupted. Goodbye!{Colors.ENDC}\n")
                    break
                
                except EOFError:
                    print(f"\n\n{Colors.YELLOW}[BYE] Goodbye!{Colors.ENDC}\n")
                    break
                
                except Exception as e:
                    print(f"\n{Colors.RED}[ERR] Unexpected error: {str(e)}{Colors.ENDC}\n")
                    import traceback
                    print(f"{Colors.RED}{traceback.format_exc()}{Colors.ENDC}")


async def main():
    """Main entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Interactive RAG testing chat for SalesMind AI"
    )
    parser.add_argument(
        "--team-id",
        type=str,
        default="test_team",
        help="Team ID for the conversation (default: test_team)"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        choices=["fashion", "products", "nike", "none"],
        default=None,
        help="Dataset filter (default: all datasets)"
    )
    
    args = parser.parse_args()
    
    # Map dataset argument to source filename
    dataset_map = {
        "fashion": "fashion_boutique_dataset.csv",
        "products": "products.csv",
        "nike": "nike_data_2022_09.csv",
        "none": None,
    }
    dataset_filter = dataset_map.get(args.dataset) if args.dataset else None
    
    # Create and run chat
    chat = RAGChat(team_id=args.team_id, dataset_filter=dataset_filter)
    await chat.run()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n")
        sys.exit(0)
