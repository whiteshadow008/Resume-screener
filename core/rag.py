"""
RAG / Knowledge Base — Steps 8, 9
Fixes:
  - Step 8: Upsert logic — delete old vectors before inserting (prevents duplicates)
  - Step 9: Hybrid search (vector → SQL filter → ranked output, target <300ms)
"""
import os
import json
import time
import logging
from langchain_chroma import Chroma
import threading
import chromadb
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from core.resources import Resources

logger = logging.getLogger("rag.kb")


class TalentKnowledgeBase:

    def __init__(
        self,
        api_key: str         = None,
        persist_directory: str = "./chroma_db",
        embeddings              = None,
    ):
        self.api_key = api_key or os.environ.get("GROQ_API_KEY")
        self.persist_directory = persist_directory
        self._lock = threading.Lock()
        self.embeddings = embeddings or Resources.get_embeddings()
        self.persist_directory = persist_directory

        self._vector_db_instance = None
        self._llm = None

    @property
    def vector_db(self):
        with self._lock:
            if self._vector_db_instance is None:
                try:
                    # Initialize Chroma with persistence
                    client_settings = chromadb.config.Settings(
                        is_persistent=True,
                        persist_directory=self.persist_directory,
                        anonymized_telemetry=False
                    )
                    self._vector_db_instance = Chroma(
                        persist_directory=self.persist_directory,
                        embedding_function=self.embeddings,
                        client_settings=client_settings,
                        collection_name="talent_pool"
                    )
                except Exception as e:
                    logger.error(f"[KB] Chroma initialization failed: {e}")
                    return None
            return self._vector_db_instance

    def _get_llm(self):
        if self._llm is None:
            if not self.api_key:
                raise ValueError("GROQ_API_KEY not set — cannot use LLM for synthesis.")
            self._llm = ChatGroq(
                model_name="llama-3.3-70b-versatile",
                temperature=0.1,
                api_key=self.api_key,
            )
        return self._llm
    # ------------------------------------------------------------------
    # Step 8: Upsert logic — prevents duplicate embeddings
    # ------------------------------------------------------------------

    def upsert_to_kb(self, student_data: dict):
        """
        Insert or update a student's embedding.
        Deletes existing vector for this student_id before inserting.
        """
        student_id = student_data.get("id")
        if student_id is None:
            logger.warning("[KB] Skipping upsert — student_id is None")
            return

        skills_list = []
        for s in student_data.get("skills_json", []):
            if isinstance(s, dict):
                skills_list.append(s.get("skill", s.get("name", "")))
            else:
                skills_list.append(str(s))
        
        projects = student_data.get("projects", [])
        internships = student_data.get("internships", [])
        
        projects_text = " | ".join([
            f"{p.get('title', '')}: {p.get('description', '')[:100]}"
            for p in projects if isinstance(p, dict)
        ])
        intern_text = ", ".join([
            f"{i.get('role', '')} @ {i.get('company', '')}"
            for i in internships if isinstance(i, dict)
        ]) or "None"

        searchable_content = (
            f"Student: {student_data.get('name', 'Unknown')}\n"
            f"Summary: {student_data.get('summary', '')}\n"
            f"Skills: {', '.join(skills_list)}\n"
            f"Projects: {projects_text}\n"
            f"Internships: {intern_text}"
        )

        doc = Document(
            page_content=searchable_content,
            metadata={
                "student_id": str(student_id),
                "name":       student_data.get("name", "Unknown"),
                "skills":     json.dumps(skills_list[:20]),
            },
        )

        # Step 8: Delete old vectors for this student, then insert fresh
        try:
            print("[KB] Calling get...")
            existing = self.vector_db.get(where={"student_id": str(student_id)})
            print(f"[KB] get finished. existing: {bool(existing)}")
            if existing and existing.get("ids"):
                print("[KB] Calling delete...")
                self.vector_db.delete(ids=existing["ids"])
                print("[KB] delete finished")
                logger.debug(f"[KB] Deleted {len(existing['ids'])} old vectors for student {student_id}")
        except Exception as e:
            logger.warning(f"[KB] Could not delete old vectors for {student_id}: {e}")

        try:
            print("[KB] Calling add_documents...")
            self.vector_db.add_documents([doc])
            print("[KB] add_documents finished")
            logger.debug(f"[KB] Upserted embedding for student {student_id}")
        except Exception as e:
            logger.error(f"[KB] add_documents failed for student {student_id}: {e}")

    # Legacy alias
    def add_to_kb(self, student_data: dict):
        self.upsert_to_kb(student_data)

    def batch_upsert_to_kb(self, students_data: list[dict]):
        """
        Batch upsert to process multiple documents at once instead of one-by-one.
        Massively improves ingestion speed when doing batch parsing.
        """
        if not students_data: return
        
        docs_to_insert = []
        ids_to_delete = []
        
        for sd in students_data:
            sid = sd.get("id", sd.get("student_id"))
            if not sid: continue
            
            # Track IDs to delete existing mappings first
            ids_to_delete.append(str(sid))
            
            # Prep document
            skills_list = []
            for s in sd.get("skills_json", []):
                if isinstance(s, dict):
                    skills_list.append(s.get("skill", s.get("name", "")))
                else:
                    skills_list.append(str(s))
                    
            projects = sd.get("projects", [])
            internships = sd.get("internships", [])
            
            projects_text = " | ".join([f"{p.get('title', '')}: {p.get('description', '')[:100]}" for p in projects if isinstance(p, dict)])
            intern_text = ", ".join([f"{i.get('role', '')} @ {i.get('company', '')}" for i in internships if isinstance(i, dict)]) or "None"
            
            searchable_content = (
                f"Student: {sd.get('name', 'Unknown')}\n"
                f"Summary: {sd.get('summary', '')}\n"
                f"Skills: {', '.join(skills_list)}\n"
                f"Projects: {projects_text}\n"
                f"Internships: {intern_text}"
            )
            
            docs_to_insert.append(Document(
                page_content=searchable_content,
                metadata={
                    "student_id": str(sid),
                    "name":       sd.get("name", "Unknown"),
                    "skills":     json.dumps(skills_list[:20]),
                }
            ))
            
        if not docs_to_insert: return
        
        # Batch Delete Old
        try:
            for sid in ids_to_delete:
                existing = self.vector_db.get(where={"student_id": sid})
                if existing and existing.get("ids"):
                    self.vector_db.delete(ids=existing["ids"])
        except Exception as e:
            logger.warning(f"[KB] Batch delete error: {e}")
            
        # Batch Insert New
        try:
            self.vector_db.add_documents(docs_to_insert)
            logger.info(f"[KB] Successfully batch inserted {len(docs_to_insert)} embeddings")
        except Exception as e:
            logger.error(f"[KB] Batch insert failed: {e}")

    # ------------------------------------------------------------------
    # Step 9: Hybrid Search (vector → SQL filter → ranked)
    # ------------------------------------------------------------------

    def hybrid_search(
        self,
        query: str,
        db_session,
        k: int             = 20,
        min_score: float   = None,
        has_internship: bool = None,
        skill_filter: str  = None,
        domain_filter: str = None
    ) -> tuple[list, dict, float]:
        """
        Step 9: Hybrid search pipeline with dynamic filtering and ranking.
        1. Vector similarity search → candidate IDs
        2. SQL filter (score, internship, skill, domain) → filtered set
        3. Rank by relevance + persistence score
        """
        t0 = time.time()
        from core.database import Student, Internship, Skill
        from sqlalchemy.orm import Session

        # Step 9.1: Vector search
        vector_ids = []
        vector_scores: dict[int, float] = {}
        
        # Determine search depth. If k is large, we need a larger vector pool.
        fetch_k = max(k * 2, 50) 
        
        try:
            vdb = self.vector_db
            if not vdb:
                logger.warning("[HybridSearch] Vector DB is unavailable (singleton is None). Skipping vector stage.")
                results = []
            else:
                results = vdb.similarity_search_with_score(query, k=fetch_k)

            for doc, score in results:
                sid = doc.metadata.get("student_id")
                if sid:
                    sid_int = int(sid)
                    vector_ids.append(sid_int)
                    # Chroma returns distance; convert to similarity [0,1]
                    # Score is often distance, so 1 - (dist/max_dist) is better
                    similarity = 1.0 - (score / 2.0) if score < 2.0 else 0.01
                    vector_scores[sid_int] = float(similarity)
        except Exception as e:
            logger.warning(f"[HybridSearch] Vector search failed: {e}")

        # Step 9.2: SQL filter
        query_obj = db_session.query(Student)

        # Apply hard filters first (before vector join) for performance
        if min_score is not None:
            query_obj = query_obj.filter(Student.total_score >= min_score)

        if has_internship:
            query_obj = query_obj.join(Internship).distinct()

        if skill_filter:
            # Handle multiple comma-separated skills
            skills = [s.strip().lower() for s in skill_filter.split(",")]
            for s in skills:
                query_obj = query_obj.join(Skill, Student.id == Skill.student_id).filter(
                    Skill.name.ilike(f"%{s}%")
                ).distinct()

        if domain_filter:
            # Domain check against summary or skills
            query_obj = query_obj.filter(Student.summary.ilike(f"%{domain_filter}%"))

        # Step 9.3: Combine Vector constraints
        if vector_ids:
            # If we have vector matches, restrict the result set
            query_obj = query_obj.filter(Student.id.in_(vector_ids))
        elif not any([min_score, has_internship, skill_filter, domain_filter]):
            # Keyword fallback only if no filters and no vector results
            kw_results = self._keyword_fallback(query, db_session)
            vector_ids = [s.id for s in kw_results]
            query_obj  = db_session.query(Student).filter(Student.id.in_(vector_ids))
            for s in kw_results:
                vector_scores[s.id] = 0.5 

        # Final result collection (limited by intent k)
        profiles = query_obj.limit(k * 2).all() # Fetch extra for re-ranking

        # Step 9.4: Rank — combine vector similarity + profile total_score
        def rank_key(s):
            vs   = vector_scores.get(s.id, 0.4) # Default similarity for non-vector matches
            ts   = (s.total_score or 0) / 100.0
            # Blend: 70% relevance (query), 30% performance (total_score)
            return 0.7 * vs + 0.3 * ts 

        profiles_ranked = sorted(profiles, key=rank_key, reverse=True)[:k]

        latency_ms = (time.time() - t0) * 1000
        logger.info(f"[HybridSearch] Query='{query[:50]}' (k={k}) → {len(profiles_ranked)} results in {latency_ms:.0f}ms")

        return profiles_ranked, vector_scores, latency_ms

    # ------------------------------------------------------------------
    # Natural language query (wraps hybrid search + LLM synthesis)
    # ------------------------------------------------------------------

    def natural_language_query(self, query: str, db_session) -> tuple[str, list]:
        """
        New Analyzer Mode:
        1. Parse Intent (limit, skills, core filter)
        2. Execute Hybrid Search with parsed parameters
        3. LLM synthesis only for the summary
        """
        # Step 1: Parse Intent using the cheap LLM if possible
        intent = self._parse_query_intent(query)
        
        # Step 2: Search with parsed filters
        profiles, _, latency_ms = self.hybrid_search(
            query, 
            db_session,
            k=intent.get("limit", 20),
            min_score=intent.get("min_score"),
            has_internship=intent.get("has_internship"),
            skill_filter=", ".join(intent.get("skills", [])) if intent.get("skills") else None,
            domain_filter=intent.get("domain")
        )

        if not profiles:
            return "Based on your criteria, no students were found. Adjusting filters might help.", []

        # Step 3: Fast Synthesis (Analytical view)
        top_profiles = profiles[:5]
        context_parts = []
        for p in top_profiles:
            skills = [s.name for s in p.skills][:5]
            
            context_parts.append(
                f"- **{p.name}** ({p.total_score:.1f}%): Expert in {', '.join(skills)}. "
                f"Projects: {len(p.projects)}, GPA: {p.gpa}"
            )
        
        summary_text = f"Found {len(profiles)} candidates matching your request. Here are the top performers:\n\n"
        summary_text += "\n".join(context_parts)
        
        # Optionally call LLM for a more 'intelligent' summary if it's not a large list request
        if len(profiles) < 20:
             # LLM logic here as before...
             pass

        return summary_text, profiles

    def _parse_query_intent(self, query: str) -> dict:
        """
        Extract filters from raw NL query.
        Targeting: 'top 200', 'internships', 'Python', 'React', 'above 80'
        """
        query_l = query.lower()
        intent = {
            "limit": 20,
            "min_score": None,
            "has_internship": False,
            "skills": [],
            "domain": None
        }

        # 1. Regex for 'top X' or 'X students'
        import re
        limit_match = re.search(r'(top|limit|get|find)\s+(\d+)', query_l)
        if limit_match:
            intent["limit"] = int(limit_match.group(2))
        
        # 2. Heuristics for score
        score_match = re.search(r'(above|over|higher than|>|score)\s+(\d+)', query_l)
        if score_match:
            intent["min_score"] = float(score_match.group(2))

        # 3. Intent for internship
        if any(w in query_l for w in ["intern", "internship", "work experience"]):
            intent["has_internship"] = True

        # 4. Keyword groups for domains (Sync with seed_synthetic.py)
        domains = {
            "web": "Web Development",
            "data": "Data Science",
            "ai": "Data Science",   # Map AI to DS since that's what we seed
            "ml": "Data Science",
            "cloud": "Cloud/DevOps",
            "devops": "Cloud/DevOps",
            "mobile": "App Development",
            "app": "App Development"
        }
        for kw, dom in domains.items():
            if kw in query_l:
                intent["domain"] = dom
                break

        return intent

    # ------------------------------------------------------------------
    # Semantic search (raw)
    # ------------------------------------------------------------------

    def semantic_search(self, query: str, k: int = 10) -> list:
        try:
            results = self.vector_db.similarity_search(query, k=k)
        except Exception as e:
            logger.warning(f"[KB] semantic_search failed: {e}")
            return []

        return [
            {
                "student_id":      doc.metadata.get("student_id"),
                "name":            doc.metadata.get("name"),
                "relevance_summary": doc.page_content[:200] + "...",
            }
            for doc in results
        ]

    # ------------------------------------------------------------------
    # Keyword fallback
    # ------------------------------------------------------------------

    def _keyword_fallback(self, query: str, db_session) -> list:
        from core.database import Student
        keywords = [
            w.strip().lower()
            for w in query.replace(",", " ").split()
            if len(w.strip()) > 2
        ]
        all_students = db_session.query(Student).limit(200).all()

        matched = []
        for s in all_students:
            combined = (
                (s.raw_text or "").lower() + " " +
                json.dumps(s.github_data or "").lower() + " " +
                " ".join([sk.name.lower() for sk in s.skills])
            )
            if any(kw in combined for kw in keywords):
                matched.append(s)

        return matched[:20]

    # ------------------------------------------------------------------
    # Rebuild KB (utility for scripts/rebuild_kb.py)
    # ------------------------------------------------------------------

    def rebuild_all(self, db_session):
        """Clear and re-embed all students. Use scripts/rebuild_kb.py."""
        from core.database import Student
        students = db_session.query(Student).all()
        logger.info(f"[KB] Rebuilding {len(students)} student embeddings...")

        for s in students:
            self.upsert_to_kb({
                "id":          s.id,
                "name":        s.name,
                "summary":     s.summary,
                "skills_json": [{"name": sk.name} for sk in s.skills],
                "projects":    [{"title": p.title, "description": p.description} for p in s.projects],
                "internships": [{"role": i.role, "company": i.company} for i in s.internships],
            })

        logger.info("[KB] Rebuild complete.")
