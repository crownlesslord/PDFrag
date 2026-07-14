import sqlite3
import json
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional

DB_PATH = Path("data/pdfrag.db")

def set_db_path(path: Path):
    global DB_PATH
    DB_PATH = Path(path)

def get_db_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    # Ensure directory exists
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Create users table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE NOT NULL,
        password TEXT NOT NULL,
        role TEXT NOT NULL CHECK(role IN ('admin', 'user'))
    )
    """)
    
    # Check if documents has the new 'author' column. If not, drop tables for recreation.
    try:
        cursor.execute("SELECT author FROM documents LIMIT 1")
    except sqlite3.OperationalError:
        print("[DB] Outdated database schema detected. Re-initializing schema for 3-level hierarchy...")
        cursor.execute("DROP TABLE IF EXISTS chunks;")
        cursor.execute("DROP TABLE IF EXISTS sections;")
        cursor.execute("DROP TABLE IF EXISTS hierarchies;")
        cursor.execute("DROP TABLE IF EXISTS documents;")
    
    # Create documents table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS documents (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        filename TEXT UNIQUE NOT NULL,
        title TEXT,
        author TEXT,
        summary TEXT,
        topics TEXT,
        keywords TEXT,
        embedding_json TEXT,
        owner_id INTEGER,
        scope TEXT NOT NULL CHECK(scope IN ('general', 'user_specific')),
        metadata_json TEXT,
        FOREIGN KEY (owner_id) REFERENCES users (id)
    )
    """)
    
    # Create hierarchies table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS hierarchies (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        document_id INTEGER UNIQUE NOT NULL,
        tree_json TEXT NOT NULL,
        FOREIGN KEY (document_id) REFERENCES documents (id) ON DELETE CASCADE
    )
    """)
    
    # Create sections table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS sections (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        document_id INTEGER NOT NULL,
        heading TEXT NOT NULL,
        summary TEXT,
        keywords TEXT,
        concepts TEXT,
        path_json TEXT,
        embedding_json TEXT,
        page_start INTEGER,
        page_end INTEGER,
        FOREIGN KEY (document_id) REFERENCES documents (id) ON DELETE CASCADE
    )
    """)
    
    # Create chunks table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS chunks (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        document_id INTEGER NOT NULL,
        section_id INTEGER,
        chunk_id TEXT UNIQUE NOT NULL,
        content TEXT NOT NULL,
        enriched_text TEXT NOT NULL,
        summary TEXT,
        embedding_json TEXT,
        page_start INTEGER,
        page_end INTEGER,
        has_image INTEGER DEFAULT 0,
        has_table INTEGER DEFAULT 0,
        images_json TEXT,
        tables_json TEXT,
        FOREIGN KEY (document_id) REFERENCES documents (id) ON DELETE CASCADE,
        FOREIGN KEY (section_id) REFERENCES sections (id) ON DELETE CASCADE
    )
    """)
    
    # Seed default users
    try:
        cursor.execute("INSERT INTO users (username, password, role) VALUES (?, ?, ?)", ("admin", "admin123", "admin"))
    except sqlite3.IntegrityError:
        pass
        
    try:
        cursor.execute("INSERT INTO users (username, password, role) VALUES (?, ?, ?)", ("user1", "user123", "user"))
    except sqlite3.IntegrityError:
        pass

    try:
        cursor.execute("INSERT INTO users (username, password, role) VALUES (?, ?, ?)", ("user2", "user223", "user"))
    except sqlite3.IntegrityError:
        pass
        
    conn.commit()
    conn.close()
    
    # Auto migrate if needed
    migrate_json_to_db()

def authenticate_user(username: str, password: str) -> Optional[Dict[str, Any]]:
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT id, username, password, role FROM users WHERE username = ?", (username,))
    row = cursor.fetchone()
    conn.close()
    
    if row and row["password"] == password:
        return {
            "id": row["id"],
            "username": row["username"],
            "role": row["role"]
        }
    return None

def register_user(username: str, password: str, role: str = "user") -> Tuple[bool, str]:
    if not username or not password:
        return False, "Username and password cannot be empty."
    
    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        cursor.execute("INSERT INTO users (username, password, role) VALUES (?, ?, ?)", (username, password, role))
        conn.commit()
        return True, "User registered successfully."
    except sqlite3.IntegrityError:
        return False, "Username already exists."
    finally:
        conn.close()

def register_document(
    filename: str,
    title: str,
    owner_id: int,
    scope: str,
    metadata: Dict[str, Any] = None,
    author: str = None,
    summary: str = None,
    topics: List[str] = None,
    keywords: List[str] = None,
    embedding: List[float] = None
) -> bool:
    conn = get_db_connection()
    cursor = conn.cursor()
    
    if metadata:
        if not author:
            author = metadata.get("author")
        if not summary:
            summary = metadata.get("summary")
        if not topics:
            topics = metadata.get("topics")
        if not keywords:
            keywords = metadata.get("keywords")
        if not embedding:
            embedding = metadata.get("embedding")
            
    meta_json = json.dumps(metadata or {})
    topics_json = json.dumps(topics or [])
    keywords_json = json.dumps(keywords or [])
    emb_json = json.dumps(embedding) if embedding else None
        
    try:
        cursor.execute("""
        INSERT INTO documents (filename, title, author, summary, topics, keywords, embedding_json, owner_id, scope, metadata_json)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(filename) DO UPDATE SET
            title = excluded.title,
            author = excluded.author,
            summary = excluded.summary,
            topics = excluded.topics,
            keywords = excluded.keywords,
            embedding_json = excluded.embedding_json,
            owner_id = excluded.owner_id,
            scope = excluded.scope,
            metadata_json = excluded.metadata_json
        """, (filename, title, author, summary, topics_json, keywords_json, emb_json, owner_id, scope, meta_json))
        conn.commit()
        return True
    except Exception as e:
        print(f"[ERROR] register_document failed: {e}")
        return False
    finally:
        conn.close()

def get_allowed_documents(user_id: int, role: str) -> List[Dict[str, Any]]:
    conn = get_db_connection()
    cursor = conn.cursor()
    if role == "admin":
        cursor.execute("SELECT id, filename, title, owner_id, scope FROM documents")
    else:
        cursor.execute("SELECT id, filename, title, owner_id, scope FROM documents WHERE scope = 'general' OR owner_id = ?", (user_id,))
    rows = cursor.fetchall()
    conn.close()
    return [dict(r) for r in rows]

def get_document_owner_info(doc_id: int) -> Tuple[str, str]:
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT u.username, d.scope 
        FROM documents d 
        JOIN users u ON d.owner_id = u.id 
        WHERE d.id = ?
    """, (doc_id,))
    row = cursor.fetchone()
    conn.close()
    if row:
        return row["username"], row["scope"]
    return "Unknown", "general"

def save_sections(cursor, doc_id: int, nodes: List[Dict[str, Any]], parent_path: List[str]):
    for node in nodes:
        path = parent_path + [node["title"]]
        path_json = json.dumps(path)
        
        summary = node.get("summary", "")
        keywords_json = json.dumps(node.get("keywords", []))
        concepts_json = json.dumps(node.get("concepts", []))
        emb_json = json.dumps(node.get("embedding", [])) if "embedding" in node else None
        
        cursor.execute("""
        INSERT INTO sections (document_id, heading, summary, keywords, concepts, path_json, embedding_json, page_start, page_end)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            doc_id,
            node["title"],
            summary,
            keywords_json,
            concepts_json,
            path_json,
            emb_json,
            node.get("page_start", 1),
            node.get("page_end", 1)
        ))
        
        save_sections(cursor, doc_id, node.get("children", []), path)

def save_document_tree(filename: str, title: str, owner_id: int, scope: str, metadata: Dict[str, Any], tree: List[Dict[str, Any]]) -> bool:
    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        # Register document metadata first
        register_document(
            filename=filename,
            title=title,
            owner_id=owner_id,
            scope=scope,
            metadata=metadata
        )
        
        cursor.execute("SELECT id FROM documents WHERE filename = ?", (filename,))
        row = cursor.fetchone()
        if not row:
            return False
        doc_id = row["id"]
        
        # Save raw tree structure in hierarchies table
        tree_json = json.dumps(tree)
        
        # Delete old sections (cascades or manual deletion)
        cursor.execute("DELETE FROM sections WHERE document_id = ?", (doc_id,))
            
        cursor.execute("""
        INSERT INTO hierarchies (document_id, tree_json)
        VALUES (?, ?)
        ON CONFLICT(document_id) DO UPDATE SET tree_json = excluded.tree_json
        """, (doc_id, tree_json))
        
        save_sections(cursor, doc_id, tree, [])
        
        conn.commit()
        return True
    except Exception as e:
        print(f"[ERROR] save_document_tree failed: {e}")
        return False
    finally:
        conn.close()

def save_document_chunks(filename: str, chunks: List[Dict[str, Any]]) -> bool:
    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        cursor.execute("SELECT id FROM documents WHERE filename = ?", (filename,))
        row = cursor.fetchone()
        if not row:
            print(f"[ERROR] Document '{filename}' not registered yet.")
            return False
        doc_id = row["id"]
        
        cursor.execute("SELECT id, path_json FROM sections WHERE document_id = ?", (doc_id,))
        sec_rows = cursor.fetchall()
        section_lookup = {}
        for r in sec_rows:
            try:
                pth = tuple(json.loads(r["path_json"]))
                section_lookup[pth] = r["id"]
            except Exception:
                pass
        
        cursor.execute("DELETE FROM chunks WHERE document_id = ?", (doc_id,))
        
        for chunk in chunks:
            path_tuple = tuple(chunk.get("path", []))
            section_id = section_lookup.get(path_tuple)
            
            embedding_json = json.dumps(chunk.get("embedding", [])) if "embedding" in chunk else None
            images_json = json.dumps(chunk.get("images", []))
            tables_json = json.dumps(chunk.get("tables", []))
            
            cursor.execute("""
            INSERT INTO chunks (
                document_id, section_id, chunk_id, content, enriched_text, summary,
                embedding_json, page_start, page_end, has_image, has_table,
                images_json, tables_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                doc_id,
                section_id,
                chunk["chunk_id"],
                chunk["content"],
                chunk.get("enriched_text", chunk["content"]),
                chunk.get("summary", ""),
                embedding_json,
                chunk.get("page_start", 1),
                chunk.get("page_end", 1),
                1 if chunk.get("has_image") else 0,
                1 if chunk.get("has_table") else 0,
                images_json,
                tables_json
            ))
        conn.commit()
        return True
    except Exception as e:
        print(f"[ERROR] save_document_chunks failed: {e}")
        return False
    finally:
        conn.close()

def load_allowed_data(user_id: int, role: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    conn = get_db_connection()
    cursor = conn.cursor()
    
    if role == "admin":
        cursor.execute("""
        SELECT d.id, d.filename, d.title, d.author, d.summary, d.topics, d.keywords, d.embedding_json, d.owner_id, d.scope, d.metadata_json, h.tree_json 
        FROM documents d
        LEFT JOIN hierarchies h ON d.id = h.document_id
        """)
    else:
        cursor.execute("""
        SELECT d.id, d.filename, d.title, d.author, d.summary, d.topics, d.keywords, d.embedding_json, d.owner_id, d.scope, d.metadata_json, h.tree_json 
        FROM documents d
        LEFT JOIN hierarchies h ON d.id = h.document_id
        WHERE d.scope = 'general' OR d.owner_id = ?
        """, (user_id,))
        
    doc_rows = cursor.fetchall()
    allowed_doc_ids = [row["id"] for row in doc_rows]
    
    books = []
    doc_map = {}
    for row in doc_rows:
        try:
            metadata = json.loads(row["metadata_json"]) if row["metadata_json"] else {}
        except Exception:
            metadata = {}
        try:
            tree = json.loads(row["tree_json"]) if row["tree_json"] else []
        except Exception:
            tree = []
            
        topics = []
        try:
            if row["topics"]:
                topics = json.loads(row["topics"])
        except Exception:
            pass
            
        keywords = []
        try:
            if row["keywords"]:
                keywords = json.loads(row["keywords"])
        except Exception:
            pass
            
        emb = None
        try:
            if row["embedding_json"]:
                emb = json.loads(row["embedding_json"])
        except Exception:
            pass

        books.append({
            "book_filename": row["filename"],
            "book_title": row["title"],
            "author": row["author"] or "Unknown",
            "summary": row["summary"] or "",
            "topics": topics,
            "keywords": keywords,
            "embedding": emb,
            "metadata": metadata,
            "tree": tree
        })
        doc_map[row["id"]] = (row["filename"], row["title"], metadata)
        
    if not allowed_doc_ids:
        conn.close()
        return books, []
        
    placeholders = ",".join("?" for _ in allowed_doc_ids)
    query = f"""
    SELECT document_id, section_id, chunk_id, content, enriched_text, summary,
           embedding_json, page_start, page_end, has_image, has_table,
           images_json, tables_json
    FROM chunks
    WHERE document_id IN ({placeholders})
    """
    cursor.execute(query, allowed_doc_ids)
    chunk_rows = cursor.fetchall()
    
    cursor.execute(f"SELECT id, path_json FROM sections WHERE document_id IN ({placeholders})", allowed_doc_ids)
    sec_rows = cursor.fetchall()
    section_paths = {}
    for sr in sec_rows:
        try:
            section_paths[sr["id"]] = json.loads(sr["path_json"])
        except Exception:
            section_paths[sr["id"]] = []
            
    chunks = []
    for row in chunk_rows:
        doc_info = doc_map.get(row["document_id"])
        if doc_info:
            doc_filename, doc_title, metadata = doc_info
        else:
            doc_filename, doc_title, metadata = "Unknown", "Unknown", {}
            
        path = section_paths.get(row["section_id"], [])
        path_string = " > ".join(path)
        
        try:
            embedding = json.loads(row["embedding_json"]) if row["embedding_json"] else None
        except Exception:
            embedding = None
        try:
            images = json.loads(row["images_json"]) if row["images_json"] else []
        except Exception:
            images = []
        try:
            tables = json.loads(row["tables_json"]) if row["tables_json"] else []
        except Exception:
            tables = []
            
        chunk_dict = {
            "book_filename": doc_filename,
            "book_title": doc_title,
            "chunk_id": row["chunk_id"],
            "content": row["content"],
            "enriched_text": row["enriched_text"],
            "summary": row["summary"] or "",
            "text": row["enriched_text"],
            "parent_id": row["chunk_id"],
            "parent_content": row["content"],
            "parent_text": row["enriched_text"],
            "path": path,
            "path_string": path_string,
            "metadata": metadata,
            "has_image": bool(row["has_image"]),
            "has_table": bool(row["has_table"]),
            "images": images,
            "tables": tables,
            "page_start": row["page_start"],
            "page_end": row["page_end"]
        }
        if embedding:
            chunk_dict["embedding"] = embedding
            
        chunks.append(chunk_dict)
        
    conn.close()
    return books, chunks

def migrate_json_to_db():
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Check if hierarchies table has any rows
    cursor.execute("SELECT COUNT(*) FROM hierarchies")
    count = cursor.fetchone()[0]
    if count > 0:
        conn.close()
        return
        
    # Read tree.json and chunks.json
    tree_path = Path("data/tree.json")
    chunks_path = Path("data/chunks.json")
    
    if not tree_path.exists() or not chunks_path.exists():
        conn.close()
        return
        
    print("[Migration] Migrating tree.json and chunks.json data to SQLite database with 3-level schema...")
    try:
        with open(tree_path, "r", encoding="utf-8") as f:
            books = json.load(f)
        with open(chunks_path, "r", encoding="utf-8") as f:
            chunks = json.load(f)
            
        # Register books
        for book in books:
            filename = book.get("book_filename")
            title = book.get("book_title")
            metadata = book.get("metadata") or {}
            scope = metadata.get("scope", "general")
            tree = book.get("tree", [])
            
            author = metadata.get("author") or book.get("author") or "Unknown"
            summary = metadata.get("summary") or book.get("summary") or "Migrated document."
            topics = metadata.get("topics") or book.get("topics") or []
            keywords = metadata.get("keywords") or book.get("keywords") or []
            
            meta_json = json.dumps(metadata)
            topics_json = json.dumps(topics)
            keywords_json = json.dumps(keywords)
            
            cursor.execute("""
            INSERT INTO documents (filename, title, author, summary, topics, keywords, owner_id, scope, metadata_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(filename) DO UPDATE SET
                title = excluded.title,
                author = excluded.author,
                summary = excluded.summary,
                topics = excluded.topics,
                keywords = excluded.keywords,
                owner_id = excluded.owner_id,
                scope = excluded.scope,
                metadata_json = excluded.metadata_json
            """, (filename, title, author, summary, topics_json, keywords_json, 1, scope, meta_json))
            
            cursor.execute("SELECT id FROM documents WHERE filename = ?", (filename,))
            doc_id = cursor.fetchone()["id"]
            
            cursor.execute("INSERT OR REPLACE INTO hierarchies (document_id, tree_json) VALUES (?, ?)", (doc_id, json.dumps(tree)))
            
            # Save sections
            save_sections(cursor, doc_id, tree, [])
            
        # Group chunks by book filename
        from collections import defaultdict
        chunks_by_book = defaultdict(list)
        for chunk in chunks:
            fn = chunk.get("book_filename")
            if fn:
                if "enriched_text" not in chunk:
                    book_t = chunk.get("book_title", "Book")
                    path_str = chunk.get("path_string", "Section")
                    c_text = chunk.get("content", "")
                    chunk["enriched_text"] = f"Book: {book_t}\nSection: {path_str}\nSummary: \nChunk: {c_text}"
                if "summary" not in chunk:
                    chunk["summary"] = ""
                chunks_by_book[fn].append(chunk)
                
        conn.commit()
        conn.close()
        
        # Save chunks
        for fn, book_chunks in chunks_by_book.items():
            save_document_chunks(fn, book_chunks)
            
        print("[Migration] Migration completed successfully.")
    except Exception as e:
        print(f"[Migration ERROR] Failed to migrate JSON data: {e}")
