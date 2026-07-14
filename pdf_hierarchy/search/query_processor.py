import re
import json
from typing import List, Dict, Any, Tuple, Optional
import numpy as np

from pdf_hierarchy.embeddings.generator import EmbeddingGenerator

class QueryProcessor:
    def __init__(
        self,
        gemini_client: Any,
        embedding_generator: Optional[EmbeddingGenerator] = None,
        model_name: str = "gemini-2.5-flash"
    ):
        self.client = gemini_client
        self.embedding_generator = embedding_generator
        self.model_name = model_name

    def detect_intent(self, query: str, chat_history: List[Dict[str, str]] = None) -> str:
        """
        Classifies the query intent:
        - DIRECT_ANSWER: Greetings, conversational chat, system commands, or meta-questions.
        - RAG_REQUIRED: Factual, technical, informational, or content-related questions (since we do not know what documents are stored).
        """
        if not self.client:
            return "RAG_REQUIRED"
            
        history_context = ""
        if chat_history:
            history_context = "Chat History:\n" + "\n".join(
                f"{m['role'].upper()}: {m['content']}" for m in chat_history[-3:]
            ) + "\n\n"

        prompt = f"""You are a routing agent for a document retrieval system.
Determine if the user's query is a simple greeting, social chit-chat, meta-question about you (e.g., "who are you", "what can you do"), or conversational commands, which can be answered directly.
If the query is asking for any factual information, explanation, analysis, or specific data, classify it as 'RAG_REQUIRED' because we do not know what documents are stored in the system, and those documents might contain specific answers or context.

{history_context}User Query: {query}

Respond in JSON format with a single key 'intent' whose value is either 'RAG_REQUIRED' or 'DIRECT_ANSWER'.

Example responses:
{{"intent": "DIRECT_ANSWER"}}
{{"intent": "RAG_REQUIRED"}}
"""
        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config={"response_mime_type": "application/json"}
            )
            data = json.loads(response.text.strip())
            return data.get("intent", "RAG_REQUIRED")
        except Exception as e:
            print(f"[QueryProcessor] Intent detection failed: {e}. Falling back to RAG_REQUIRED.")
            return "RAG_REQUIRED"

    def rewrite_query(self, query: str, chat_history: List[Dict[str, str]] = None) -> str:
        """
        Reformulates the user query to isolate exact values (numbers, codes, entities)
        and resolves pronouns from chat history to optimize for Okapi BM25 & Hybrid Search.
        """
        if not self.client:
            return query

        history_text = ""
        if chat_history:
            history_text = "\nConversation History:\n" + "\n".join(
                f"{m['role'].upper()}: {m['content']}" for m in chat_history[-5:]
            )

        prompt = f"""You are a highly advanced search query optimizer.
Your goal is to restructure the user's query into a keyword-rich search string optimized for exact-match retrieval engines (like Okapi BM25) and semantic vector search.

Instructions:
1. Extract and prioritize EXACT values (e.g., numbers, specific codes, dates, dosages, proper nouns, names, SKUs).
2. Resolve any pronouns (he, she, it, they) using the conversation history.
3. Remove conversational filler words (e.g., "Can you tell me about", "What is", "I want to know").
4. If the query asks for numerical data, ensure the exact numbers or metric names are preserved.
{history_text}

Latest Query: {query}

Respond in JSON format with a single key 'rewritten_query'.
Example: {{"rewritten_query": "Gopal Goyal work experience skills Python"}}
"""
        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config={"response_mime_type": "application/json"}
            )
            data = json.loads(response.text.strip())
            return data.get("rewritten_query", query)
        except Exception as e:
            print(f"[QueryProcessor] Query rewriting failed: {e}. Falling back to original query.")
            return query

    def split_into_sentences(self, text: str) -> List[str]:
        """
        Splits text into sentences using basic regular expressions,
        avoiding splits on common abbreviations like e.g., i.e., Dr., etc.
        """
        sentence_end = re.compile(r'(?<!\w\.\w.)(?<![A-Z][a-z]\.)(?<=\.|\?)\s')
        sentences = sentence_end.split(text)
        return [s.strip() for s in sentences if s.strip()]

    def compress_context(
        self,
        retrieved_chunks: List[Dict[str, Any]],
        query: str,
        similarity_threshold: float = 0.35,
        token_budget: int = 2000
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """
        Compresses retrieved context chunks locally using sentence similarity.
        Returns:
        - List of compressed chunks.
        - Dict of compression stats (original length, compressed length, percentage reduction).
        """
        if not self.embedding_generator or not retrieved_chunks:
            return retrieved_chunks, {"original_chars": 0, "compressed_chars": 0, "ratio": 0.0}

        original_chars = sum(len(c.get("content", "")) for c in retrieved_chunks)
        query_embedding = np.array(self.embedding_generator.encode([query])[0])

        compressed_chunks = []
        all_candidate_sentences = [] # list of (similarity, sentence, chunk_idx)

        # 1. Split each chunk into sentences and embed them
        for chunk_idx, chunk in enumerate(retrieved_chunks):
            content = chunk.get("content", "")
            sentences = self.split_into_sentences(content)
            if not sentences:
                continue

            # Embed sentences in batch
            sentence_embeddings = np.array(self.embedding_generator.encode(sentences))
            similarities = list(sentence_embeddings @ query_embedding)

            for sentence, similarity in zip(sentences, similarities):
                if similarity >= similarity_threshold:
                    all_candidate_sentences.append({
                        "similarity": float(similarity),
                        "sentence": sentence,
                        "chunk_idx": chunk_idx
                    })

        # If no sentences pass the threshold, fallback to keeping original chunks as is (or top sentences)
        if not all_candidate_sentences:
            # Fallback: take top sentence from each chunk
            for chunk_idx, chunk in enumerate(retrieved_chunks):
                content = chunk.get("content", "")
                sentences = self.split_into_sentences(content)
                if sentences:
                    sentence_embeddings = np.array(self.embedding_generator.encode(sentences))
                    similarities = list(sentence_embeddings @ query_embedding)
                    best_idx = int(np.argmax(similarities))
                    all_candidate_sentences.append({
                        "similarity": float(similarities[best_idx]),
                        "sentence": sentences[best_idx],
                        "chunk_idx": chunk_idx
                    })

        # Sort candidate sentences globally by similarity score
        all_candidate_sentences.sort(key=lambda x: x["similarity"], reverse=True)

        # 2. Re-assemble chunks honoring the token budget (approx: 1 token = 4 characters)
        char_budget = token_budget * 4
        current_chars = 0
        selected_sentences_by_chunk = {idx: [] for idx in range(len(retrieved_chunks))}

        for cand in all_candidate_sentences:
            sentence_len = len(cand["sentence"])
            if current_chars + sentence_len > char_budget:
                # Stop if budget exceeded, but make sure we have at least something
                if current_chars > 0:
                    break
            
            selected_sentences_by_chunk[cand["chunk_idx"]].append(cand["sentence"])
            current_chars += sentence_len

        # Reconstruct the chunks with compressed content
        for chunk_idx, chunk in enumerate(retrieved_chunks):
            sentences = selected_sentences_by_chunk[chunk_idx]
            if not sentences:
                continue
                
            compressed_chunk = chunk.copy()
            # Join keeping original reading order if possible
            compressed_content = " ".join(sentences)
            compressed_chunk["content"] = compressed_content
            compressed_chunk["text"] = f"{chunk.get('path_string', '')}\n\n{compressed_content}"
            compressed_chunks.append(compressed_chunk)

        compressed_chars = sum(len(c.get("content", "")) for c in compressed_chunks)
        reduction = 100.0 * (1.0 - (compressed_chars / max(1, original_chars)))

        stats = {
            "original_chars": original_chars,
            "compressed_chars": compressed_chars,
            "ratio": round(reduction, 1)
        }

        return compressed_chunks, stats

    def build_rag_prompt(
        self,
        query: str,
        compressed_chunks: List[Dict[str, Any]],
        chat_history: List[Dict[str, str]] = None
    ) -> Tuple[str, str]:
        """
        Builds the system instruction and user prompt containing the compressed context.
        """
        system_instruction = (
            "You are a highly precise security RAG assistant. "
            "Your task is to answer the user's question using the provided context blocks if they are relevant.\n"
            "If the context blocks contain relevant information, prioritize using them and explicitly cite the document index numbers (e.g. [1], [2]) at the end of statements containing facts derived from them.\n"
            "If the context blocks are empty, not relevant, or do not contain the answer, you MUST still answer the user's question to the best of your ability using your general knowledge.\n"
            "When answering using general knowledge because the context is missing or irrelevant, please briefly mention at the beginning of your response that you are answering using general knowledge as no specific matching documents were found in the database. "
            "Do not make up citations for facts not present in the context blocks."
        )

        context_blocks = []
        for idx, chunk in enumerate(compressed_chunks, 1):
            title = chunk.get("book_title") or chunk.get("book_filename", "Document")
            path = chunk.get("path_string", "")
            page_start = chunk.get("page_start", 1)
            page_end = chunk.get("page_end", page_start)
            content = chunk.get("content", "")
            
            context_blocks.append(
                f"[Document {idx} - Book: {title}, Pages: {page_start}-{page_end}, Path: {path}]\n{content}"
            )
            
        if context_blocks:
            context_text = "\n\n".join(context_blocks)
        else:
            context_text = "No matching document context found in the database."

        prompt = f"Context:\n{context_text}\n\n"
        
        if chat_history:
            prompt += "Conversation History:\n"
            for msg in chat_history[-4:]:
                prompt += f"{msg['role'].upper()}: {msg['content']}\n"
            prompt += "\n"
            
        prompt += f"Question: {query}"

        return system_instruction, prompt
