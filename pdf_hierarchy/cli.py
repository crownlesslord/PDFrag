import sys
import json
from pathlib import Path
from pypdf import PdfReader

from pdf_hierarchy.extractor import HierarchyExtractor
from pdf_hierarchy.chunker import HierarchyChunker
from pdf_hierarchy.retriever import MultiStageRetriever
from pdf_hierarchy.database import (
    init_db,
    authenticate_user,
    register_user,
    register_document,
    get_allowed_documents,
    get_document_owner_info,
    save_document_tree,
    save_document_chunks,
    load_allowed_data
)
from pdf_hierarchy.query_processor import QueryProcessor
from pdf_hierarchy.pipeline import IngestionPipeline

class HierarchyCLI:
    def __init__(self, args):
        self.args = args
        self.global_trees = []
        self.global_chunks = []
        self.retriever = None
        self.current_user = None
        
        self.pdf_dir = args.pdf_dir
        self.metadata_file = args.metadata_file if args.metadata_file != "pdf_metadata_config.json" else "data/pdf_metadata_config.json"
        self.fields = args.fields
        self.output_dir = args.output_dir
        self.batch_size = args.batch_size
        self.temp_dir = args.temp_dir
        self.gemini_key = args.gemini_key
        self.model = args.model
        self.tree_json = getattr(args, "tree_json", "data/tree.json")
        self.chunks_json = getattr(args, "chunks_json", "data/chunks.json")
        self.embed_model = args.embed_model
        
        self.top_books = getattr(args, "top_books", 5)
        self.top_sections = getattr(args, "top_sections", 100)
        self.top_chunks = getattr(args, "top_chunks", 25)
        
        self.search_scope = "all"
        self.direct_hybrid = False
        self.step_by_step = getattr(args, "step_by_step", True)
        self.use_reranking = True
        self.parent_child_retrieval = True
        self.alpha = 0.5
        
        init_db()
        
        from google import genai
        import os
        gemini_api_key = self.gemini_key or os.environ.get("GEMINI_API_KEY")
        self.gemini_client = genai.Client(api_key=gemini_api_key) if gemini_api_key else None
        self.query_processor = None
        
        self.enable_intent_detection = True
        self.enable_query_rewriting = True
        self.compress_context = True
        self.token_budget = 2000
        self.compression_threshold = 0.35
        self.segmentation_strategy = "semantic"
        self.chat_history = []
        
        self.load_data(silent=True)

    def login_flow(self) -> bool:
        if self.args.no_interactive:
            self.current_user = {"id": 1, "username": "admin", "role": "admin"}
            self.register_preexisting_in_db()
            return True

        while True:
            print("\n" + "=" * 80)
            print("                 PDF SECURE RAG PORTAL: USER ACCESS")
            print("=" * 80)
            print(" 1. User Login")
            print(" 2. Register New Account")
            print(" 3. Exit")
            print("=" * 80)
            choice = input("Select an option (1-3): ").strip()
            
            if choice == "1":
                username = input("Username: ").strip()
                password = input("Password: ").strip()
                user = authenticate_user(username, password)
                if user:
                    self.current_user = user
                    print(f"\n[OK] Welcome, {user['username']}! Logged in as role: '{user['role']}'.")
                    self.register_preexisting_in_db()
                    return True
                else:
                    print("\n[ERROR] Invalid username or password.")
            elif choice == "2":
                username = input("Enter new username: ").strip()
                password = input("Enter new password: ").strip()
                success, msg = register_user(username, password, role="user")
                if success:
                    print(f"\n[OK] {msg} You can now log in.")
                else:
                    print(f"\n[ERROR] {msg}")
            elif choice == "3":
                print("\nExiting portal. Goodbye!")
                sys.exit(0)
            else:
                print("\n[ERROR] Invalid option.")

    def register_preexisting_in_db(self):
        metadata_config = {}
        metadata_file = Path(self.metadata_file)
        if metadata_file.exists():
            try:
                with open(metadata_file, "r", encoding="utf-8") as f:
                    metadata_config = json.load(f)
            except Exception:
                pass
                
        for book in self.global_trees:
            filename = book.get("book_filename")
            title = book.get("book_title")
            meta = book.get("metadata") or {}
            scope = meta.get("scope", "general")
            register_document(filename, title, owner_id=1, scope=scope, metadata=meta)
            
        pdf_dir_path = Path(self.pdf_dir)
        if pdf_dir_path.exists() and pdf_dir_path.is_dir():
            for pdf_path in pdf_dir_path.glob("*.pdf"):
                filename = pdf_path.name
                meta = metadata_config.get(filename, {}).copy()
                scope = meta.get("scope", "general")
                title = meta.get("title") or pdf_path.stem
                register_document(filename, title, owner_id=1, scope=scope, metadata=meta)

    def load_data(self, silent=False):
        user_id = self.current_user["id"] if self.current_user else 1
        role = self.current_user["role"] if self.current_user else "admin"
        
        try:
            self.global_trees, self.global_chunks = load_allowed_data(user_id, role)
            
            self.retriever = MultiStageRetriever(
                books=self.global_trees,
                chunks=self.global_chunks,
                model_name=self.embed_model
            )
            self.query_processor = QueryProcessor(
                gemini_client=self.gemini_client,
                embedding_model=self.retriever.model if self.retriever else None,
                model_name=self.model
            )
            if not silent:
                print(f"\n[OK] Loaded {len(self.global_trees)} book(s) and {len(self.global_chunks)} chunk(s) from SQLite database.")
            return True
        except Exception as e:
            if not silent:
                print(f"\n[ERROR] Failed to load database: {e}")
        return False

    def show_menu(self):
        allowed = get_allowed_documents(self.current_user["id"], self.current_user["role"])
        
        print("\n" + "=" * 80)
        print("                 PDF HIERARCHICAL CHUNKER & RETRIEVER CLI")
        print("=" * 80)
        print(f" User: {self.current_user['username']} ({self.current_user['role'].capitalize()})")
        print(f" Status: Loaded {len(self.global_trees)} Book(s) total. Allowed to search {len(allowed)} Book(s)")
        print(f" Settings: Top Books={self.top_books}, Top Sections={self.top_sections}, Top Chunks={self.top_chunks}")
        print(f" Search: Scope={self.search_scope}, Direct={self.direct_hybrid}, StepByStep={self.step_by_step}, Rerank={self.use_reranking}, ParentChild={self.parent_child_retrieval}, Alpha={self.alpha}")
        print(f" Advanced: Intent={self.enable_intent_detection}, Rewrite={self.enable_query_rewriting}, Compress={self.compress_context} (Budget={self.token_budget} tokens), PDF Segment={self.segmentation_strategy}")
        print("-" * 80)
        print(" 1. [Ingest] Scan and Ingest PDF Books (Run Docling + Gemini Extraction)")
        print(" 2. [Load] Load Pre-existing Trees and Chunks (from SQLite)")
        print(" 3. [Search] Secure Hierarchical Multi-Stage Query Retrieval")
        print(" 4. [Stats] View Authorized Books, Metadata & Chunk Statistics")
        print(" 5. [Settings] Adjust Retrieval & Search Parameters")
        print(" 6. [Logout/Exit] Exit CLI")
        print("=" * 80)

    def run_ingest(self):
        print("\n--- Running PDF Ingestion ---")
        pdf_dir_str = input(f"Enter PDF directory path (default: {self.pdf_dir}): ").strip()
        pdf_dir_path = Path(pdf_dir_str if pdf_dir_str else self.pdf_dir)
        
        if self.current_user["role"] == "admin":
            scope_input = input("Assign metadata scope tag for these books (general / user_specific, default: general): ").strip().lower()
            scope = scope_input if scope_input in ("general", "user_specific") else "general"
        else:
            print("[INFO] Uploaded files will be categorized as 'user_specific' (private to you).")
            scope = "user_specific"
            
        skip_ext_input = input("Skip PDF conversion/Gemini processing and re-chunk existing hierarchies? (y/n, default: n): ").strip().lower()
        skip_extraction = skip_ext_input == 'y'

        pipeline = IngestionPipeline(
            pdf_dir=str(pdf_dir_path),
            output_dir=self.output_dir,
            gemini_client=self.gemini_client,
            embedding_model_name=self.embed_model,
            segmentation_strategy=self.segmentation_strategy
        )

        if pdf_dir_path.exists() and pdf_dir_path.is_dir():
            pdf_files = sorted(list(pdf_dir_path.glob("*.pdf")))
        else:
            pdf_files = []

        if not pdf_files:
            print(f"[ERROR] No PDF files found in '{pdf_dir_path}'")
            return

        print(f"Processing {len(pdf_files)} PDF books via Ingestion Pipeline...")
        for pdf_path in pdf_files:
            filename = pdf_path.name
            try:
                if skip_extraction:
                    # Skip Docling/Gemini optimization, start from Split stage
                    pipeline.checkpoint_manager.set_status(filename, "HIERARCHY_OPTIMIZED")
                pipeline.run_for_file(pdf_path)
            except Exception as e:
                print(f"[ERROR] Failed to ingest {filename}: {e}")

        self.load_data(silent=False)

    def run_search(self):
        if not self.global_chunks or self.retriever is None:
            print("\n[ERROR] No data loaded. Please run Ingestion (1) or Load pre-existing data (2) first.")
            return
            
        allowed = get_allowed_documents(self.current_user["id"], self.current_user["role"])
        if not allowed:
            print("\n[INFO] You do not have permission to access any documents in the database.")
            return
            
        print("\nEntering Hierarchical Search Loop.")
        print(f"Logged in as: '{self.current_user['username']}' (Allowed books: {len(allowed)})")
        print("Type 'exit' or press Enter with an empty query to return to the main menu.")
        
        filters = {}
        if self.search_scope != "all":
            filters["scope"] = self.search_scope
            
        while True:
            try:
                print("\n")
                query = input("Ask a question: ").strip()
            except (KeyboardInterrupt, EOFError):
                print("\nReturning to main menu.")
                break
                
            if not query:
                break
            if query.lower() in ("exit", "quit"):
                break
                
            intent = "RAG_REQUIRED"
            if self.enable_intent_detection and self.query_processor:
                intent = self.query_processor.detect_intent(query, self.chat_history)
                print(f"[Intent] Detected intent: {intent}")

            if intent == "DIRECT_ANSWER" and self.gemini_client:
                print("\n[LLM] Answering directly (No retrieval needed)...")
                try:
                    response = self.gemini_client.models.generate_content(
                        model=self.model,
                        contents=query
                    )
                    answer = response.text
                    print(f"\nAnswer:\n{answer}\n")
                    self.chat_history.append({"role": "user", "content": query})
                    self.chat_history.append({"role": "assistant", "content": answer})
                except Exception as e:
                    print(f"[ERROR] Direct answer failed: {e}")
                continue

            search_query = query
            if self.enable_query_rewriting and self.query_processor:
                search_query = self.query_processor.rewrite_query(query, self.chat_history)
                if search_query != query:
                    print(f"[Query Rewriter] Reformulated search query: '{search_query}'")

            results = self.retriever.retrieve(
                search_query,
                top_books=self.top_books,
                top_sections=self.top_sections,
                top_chunks=self.top_chunks,
                filters=filters,
                alpha=self.alpha,
                use_reranking=self.use_reranking,
                parent_child_retrieval=self.parent_child_retrieval,
                direct_hybrid=self.direct_hybrid,
                step_by_step=self.step_by_step,
                allowed_filenames=allowed,
                compress_context=self.compress_context,
                query_processor=self.query_processor,
                token_budget=self.token_budget,
                similarity_threshold=self.compression_threshold
            )

            if self.query_processor and self.gemini_client:
                sys_instr, user_prompt = self.query_processor.build_rag_prompt(
                    query=query,
                    compressed_chunks=results,
                    chat_history=self.chat_history
                )
                
                comp_stats = getattr(self.retriever, "last_compression_stats", None)
                if results and comp_stats and comp_stats.get("ratio", 0.0) > 0.0:
                    print(f"[Context Compression] Compressed context from {comp_stats['original_chars']} to {comp_stats['compressed_chars']} chars ({comp_stats['ratio']}% reduction).")
                
                if results:
                    print("\n[LLM] Synthesizing answer using retrieved documents...")
                else:
                    print("\n[LLM] Synthesizing answer using general knowledge...")
                    
                try:
                    response = self.gemini_client.models.generate_content(
                        model=self.model,
                        contents=user_prompt,
                        config={"system_instruction": sys_instr}
                    )
                    answer = response.text
                    print(f"\nAnswer:\n{answer}\n")
                    self.chat_history.append({"role": "user", "content": query})
                    self.chat_history.append({"role": "assistant", "content": answer})
                except Exception as e:
                    print(f"[ERROR] LLM generation failed: {e}")

    def show_stats(self):
        if not self.global_trees:
            print("\n[INFO] No books loaded in memory.")
            return
            
        allowed = get_allowed_documents(self.current_user["id"], self.current_user["role"])
        
        print("\n" + "=" * 80)
        print("                     INGESTED BOOKS & STATISTICS")
        print("=" * 80)
        
        visible_books_count = 0
        for book in self.global_trees:
            filename = book.get("book_filename")
            
            if filename not in allowed:
                continue
                
            visible_books_count += 1
            title = book.get("book_title")
            metadata = book.get("metadata") or {}
            
            owner_info = get_document_owner_info(filename)
            db_scope = owner_info["scope"] if owner_info else "general"
            db_owner = owner_info["owner_username"] if owner_info else "System"
            
            chunks_cnt = sum(1 for c in self.global_chunks if c.get("book_filename") == filename)
            
            print(f"\nBook {visible_books_count}: {title}")
            print(f"  Filename   : {filename}")
            print(f"  Total Chunks: {chunks_cnt}")
            print(f"  Access Scope: {db_scope}")
            print(f"  Owner        : {db_owner}")
            if metadata:
                print("  Metadata     :")
                for k, v in metadata.items():
                    if k not in ("title", "scope"):
                        print(f"    - {k}: {v}")
            print("-" * 80)
            
        print(f"Total Visible Books: {visible_books_count} (out of {len(self.global_trees)} total system books)")
        print("=" * 80)

    def change_settings(self):
        print("\n--- Adjust Retrieval & Search Parameters ---")
        try:
            tb = input(f"Enter Stage-1 Top Books count (default {self.top_books}): ").strip()
            if tb:
                self.top_books = int(tb)
                
            ts = input(f"Enter Stage-2 Top Sections count (default {self.top_sections}): ").strip()
            if ts:
                self.top_sections = int(ts)
                
            tc = input(f"Enter Stage-3 Top Chunks count (default {self.top_chunks}): ").strip()
            if tc:
                self.top_chunks = int(tc)
                
            scope = input(f"Search Scope Filter (all / general / user_specific, default '{self.search_scope}'): ").strip().lower()
            if scope in ("all", "general", "user_specific"):
                self.search_scope = scope
                
            flat_h = input(f"Enable Direct Flat Hybrid Search (skips hierarchical books/sections stages) (y/n, default '{'y' if self.direct_hybrid else 'n'}'): ").strip().lower()
            if flat_h in ('y', 'n'):
                self.direct_hybrid = flat_h == 'y'
                
            s_by_s = input(f"Enable Step-by-Step Retrieval (Dense top 25 -> Agglomerative Cluster -> Rerank top 10 -> BM25) (y/n, default '{'y' if self.step_by_step else 'n'}'): ").strip().lower()
            if s_by_s in ('y', 'n'):
                self.step_by_step = s_by_s == 'y'
                
            rerank = input(f"Enable Cross-Encoder Reranking (y/n, default '{'y' if self.use_reranking else 'n'}'): ").strip().lower()
            if rerank in ('y', 'n'):
                self.use_reranking = rerank == 'y'
                
            pc = input(f"Enable Parent-Child Retrieval mapping (y/n, default '{'y' if self.parent_child_retrieval else 'n'}'): ").strip().lower()
            if pc in ('y', 'n'):
                self.parent_child_retrieval = pc == 'y'
                
            alpha_val = input(f"Enter Dense weight alpha [0.0-1.0] (default {self.alpha}): ").strip()
            if alpha_val:
                self.alpha = float(alpha_val)

            intent = input(f"Enable Query Intent Detection (y/n, default '{'y' if self.enable_intent_detection else 'n'}'): ").strip().lower()
            if intent in ('y', 'n'):
                self.enable_intent_detection = intent == 'y'

            rewrite = input(f"Enable Query Rewriting (y/n, default '{'y' if self.enable_query_rewriting else 'n'}'): ").strip().lower()
            if rewrite in ('y', 'n'):
                self.enable_query_rewriting = rewrite == 'y'

            compress = input(f"Enable Context Compression (y/n, default '{'y' if self.compress_context else 'n'}'): ").strip().lower()
            if compress in ('y', 'n'):
                self.compress_context = compress == 'y'

            budget = input(f"Enter Token Budget (default {self.token_budget}): ").strip()
            if budget:
                self.token_budget = int(budget)

            thresh = input(f"Enter Compression Similarity Threshold [0.0-1.0] (default {self.compression_threshold}): ").strip()
            if thresh:
                self.compression_threshold = float(thresh)

            strategy = input(f"Unstructured PDF Segment strategy (semantic / page, default '{self.segmentation_strategy}'): ").strip().lower()
            if strategy in ("semantic", "page"):
                self.segmentation_strategy = strategy
                
            print("\n[OK] Settings updated successfully.")
        except ValueError:
            print("\n[ERROR] Invalid input. Please make sure the values are of correct type.")

    def run_ingest_silent(self):
        pipeline = IngestionPipeline(
            pdf_dir=self.pdf_dir,
            output_dir=self.output_dir,
            gemini_client=self.gemini_client,
            embedding_model_name=self.embed_model,
            segmentation_strategy=self.segmentation_strategy
        )
        pipeline.run_all()
        self.load_data(silent=True)

    def run(self):
        if self.args.no_interactive:
            self.current_user = {"id": 1, "username": "admin", "role": "admin"}
            print("Running in non-interactive mode. Ingesting PDFs silently...")
            self.run_ingest_silent()
            print("Non-interactive ingestion complete.")
            return

        if not self.login_flow():
            return

        while True:
            self.show_menu()
            choice = input("Select an option (1-6): ").strip()
            
            if choice == "1":
                self.run_ingest()
            elif choice == "2":
                self.load_data(silent=False)
            elif choice == "3":
                self.run_search()
            elif choice == choice == "4":
                self.show_stats()
            elif choice == "5":
                self.change_settings()
            elif choice == "6":
                print(f"\nUser '{self.current_user['username']}' logged out.")
                self.current_user = None
                if not self.login_flow():
                    break
            else:
                print("\n[ERROR] Invalid option. Please select 1-6.")
