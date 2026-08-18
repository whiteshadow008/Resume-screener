import asyncio
import os
import shutil
import time
import logging
import threading
import multiprocessing
from typing import List, Dict, Any
from core.database import SessionLocal, Student, Project, Internship, Skill, RawResume, PipelineMetric, PipelineLog
from sqlalchemy import update

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("AsyncOrchestrator")


class PipelineOrchestrator:
    """
    High-Performance Async Orchestrator.
    Handles massive parallelism (1000s of resumes) using asyncio and batching.
    Optimized for throughput and reliability.
    """

    def __init__(self, parser, enricher, analyzer, kb, matcher):
        self.parser = parser
        self.enricher = enricher
        self.analyzer = analyzer
        self.kb = kb
        self.matcher = matcher
        self.max_retries = 2
        self.concurrency_limit = 50 
        self._db_semaphore = None

    @property
    def db_semaphore(self):
        if self._db_semaphore is None:
            self._db_semaphore = asyncio.Semaphore(10)
        return self._db_semaphore

    async def process_resumes_batch(self, ingested_records: List[Dict]):
        """
        Processes a large batch of resumes using massive parallelism.
        Target: 1000 resumes in seconds.
        """
        start_batch = time.time()
        total = len(ingested_records)
        logger.info(f"🚀 Starting Massive Parallel Processing for {total} resumes.")

        # 1. Group into chunks for Phase 2 (Batch Parsing)
        BATCH_SIZE = 10
        chunks = [ingested_records[i:i + BATCH_SIZE] for i in range(0, total, BATCH_SIZE)]
        
        # Reduced concurrency to 5 (from 15) to prevent overwhelming local CPU/RAM on Windows
        semaphore = asyncio.Semaphore(5)
        
        async def process_chunk(chunk):
            async with semaphore:
                try:
                    # Update status to processing in DB
                    db = SessionLocal()
                    ids = [r["student_id"] for r in chunk]
                    db.query(RawResume).filter(RawResume.student_id.in_(ids)).update({"status": "processing"}, synchronize_session=False)
                    db.commit()
                    db.close()

                    # Step 1: Batch Parse (Async)
                    texts = [record["resume_text"] for record in chunk]
                    logger.info(f"Parsing batch of {len(texts)} resumes...")
                    start_p = time.time()
                    parsed_results = await self.parser.batch_parse(texts)
                    p_dur = (time.time() - start_p) * 1000
                    
                    # Log parsing success for all in batch
                    for record in chunk:
                        await asyncio.to_thread(self._log_success, record["student_id"], "parsing", p_dur / len(chunk))

                    # Step 2: Batch Enrichment (Concurrent)
                    enrich_tasks = [self.enricher.enrich_student(data) for data in parsed_results if isinstance(data, dict)]
                    enriched_results = await asyncio.gather(*enrich_tasks)
                    
                    # Step 3: Batch Skill Analysis (CPU Bound)
                    valid_indices = [i for i, d in enumerate(parsed_results) if isinstance(d, dict)]
                    analyzed_results = []
                    for i, (idx, enriched) in enumerate(zip(valid_indices, enriched_results)):
                        data = parsed_results[idx]
                        skill_input = {
                            "student_id": chunk[idx]["student_id"],
                            "resume_skills": data.get("skills", []),
                            "projects": data.get("projects", []),
                            "github_data": enriched.get("github_data"),
                            "linkedin_data": enriched.get("linkedin_data"),
                        }
                        analyzed_results.append(self.analyzer.analyze_student_skills(skill_input))
                    
                    # Step 4: Bulk Database Sync and Prepare KB Inputs
                    kb_inputs = await asyncio.to_thread(self._bulk_sync_to_db, chunk, parsed_results, enriched_results, analyzed_results)
                    
                    # Step 5: Batch KB Upsert (in background to avoid C++ display driver crash on Win)
                    if kb_inputs:
                        asyncio.create_task(asyncio.to_thread(_isolated_batch_kb_upsert, kb_inputs))
                    
                    logger.info(f"✨ Successfully processed batch of {len(chunk)} resumes.")
                except Exception as e:
                    logger.error(f"Chunk processing failed: {e}")
                    db = SessionLocal()
                    ids = [r["student_id"] for r in chunk]
                    db.query(RawResume).filter(RawResume.student_id.in_(ids)).update({
                        "status": "failed",
                        "error_message": f"[Batch] {str(e)}"
                    }, synchronize_session=False)
                    db.commit()
                    db.close()

        await asyncio.gather(*[process_chunk(c) for c in chunks])

        total_time = time.time() - start_batch
        logger.info(f"✨ Finished processing {total} resumes in {total_time:.1f}s (Avg: {(total/total_time):.1f} res/sec)")

    def _bulk_sync_to_db(self, chunk, parsed_results, enriched_results, analyzed_results):
        """Perform a single DB transaction for the whole batch of processed resumes."""
        db = SessionLocal()
        kb_inputs = []
        try:
            valid_indices = [i for i, d in enumerate(parsed_results) if isinstance(d, dict)]
            for i, (idx, enriched, analyzed) in enumerate(zip(valid_indices, enriched_results, analyzed_results)):
                record = chunk[idx]
                data = parsed_results[idx]
                
                db_student = self._sync_to_db(db, record, data, enriched, analyzed)
                
                kb_inputs.append({
                    "id":          db_student.id,
                    "name":        db_student.name,
                    "summary":     db_student.summary,
                    "skills_json": [{"name": s.name} for s in db_student.skills],
                    "projects":    [{"title": p.title, "description": p.description} for p in db_student.projects],
                    "internships": [{"role": i.role, "company": i.company} for i in db_student.internships],
                })

                # Mark resume as completed
                db.query(RawResume).filter(RawResume.student_id == record["student_id"]).update({"status": "completed"})
                
                # Log success for individual student (buffered sync log)
                self._log_success_sync_buffered(db, record["student_id"], "pipeline_complete", 0.0)

            db.commit()
            return kb_inputs
        except Exception as e:
            logger.error(f"Bulk sync failed: {e}")
            db.rollback()
            return []
        finally:
            db.close()

    def _log_success_sync_buffered(self, db, student_id, phase, duration_ms):
        """Helper to log success within an existing transaction."""
        db.add(PipelineLog(
            student_id=student_id,
            phase=phase,
            status="success",
            duration_ms=round(duration_ms, 2)
        ))

    def _clean_numeric(self, val, to_type=float):
        if val is None: return None
        s = str(val).strip().replace('%', '').replace(',', '')
        if s.lower() in ["null", "none", "", "nan"]: return None
        try:
            if to_type == int:
                # Handle cases like "2024.0" or "Grade: 12"
                import re
                num_match = re.search(r"[-+]?\d*\.?\d+", s)
                if num_match:
                    return int(float(num_match.group()))
                return None
            return float(s)
        except:
            return None

    def _sync_to_db(self, db, record, data, enriched_data, skill_result):
        """Unified sync logic (ported from previous orchestrator)."""
        import os
        email = data.get("email") or record.get("email")
        if not email:
            # Fallback for resumes with no identifiable email
            email = f"unknown_{record['student_id']}@talent.local"

        from sqlalchemy import func
        db_student = db.query(Student).filter(func.lower(Student.email) == email.lower()).first()
        if not db_student:
            db_student = Student(email=email.lower(), raw_text=record["resume_text"])
            db.add(db_student)
            db.flush()

        # Efficient field updates
        numeric_fields = {"tenth_percent": float, "twelfth_percent": float, "current_cgpa": float, "gpa": float, "batch_year": int}
        
        for field in ["name", "phone", "gpa", "education", "summary", "branch", "batch_year", "tenth_percent", "twelfth_percent", "current_cgpa"]:
            # Prioritize manual overrides from the upload screen (in the record dict)
            manual_val = record.get(field)
            extracted_val = data.get(field)
            
            # Use manual if present, else extracted
            val = manual_val if manual_val is not None and manual_val != "" else extracted_val
            
            if val is not None and str(val).strip().lower() not in ["null", "none", "", "nan"]:
                # Clean numeric fields
                if field in numeric_fields:
                    val = self._clean_numeric(val, numeric_fields[field])
                
                # If education is a list (structured from LLM), stringify it for the String(500) column
                if field == "education" and isinstance(val, list):
                    val = "; ".join([f"{e.get('degree','')} at {e.get('institution','')}" if isinstance(e, dict) else str(e) for e in val])
                
                if val is not None:
                    setattr(db_student, field, val)
        
        if record.get("student_id") and record.get("file_type"):
            storage_name = f"{record['student_id']}.{record['file_type']}"
            db_student.resume_filename = storage_name
            
            # Persist file if we have a path and it's not already in storage
            file_path = record.get("file_path")
            if file_path and os.path.exists(file_path):
                dest_path = os.path.join("./uploads", storage_name)
                # Avoid redundant copies if paths are same (e.g. re-processing)
                if os.path.abspath(file_path) != os.path.abspath(dest_path):
                    import shutil
                    os.makedirs("./uploads", exist_ok=True)
                    shutil.copy2(file_path, dest_path)
        
        if data.get("github_link"): db_student.github_link = data["github_link"]
        if data.get("linkedin_link"): db_student.linkedin_link = data["linkedin_link"]
        # Complex fields with manual override support
        ach_val = record.get("achievements") or data.get("achievements")
        if ach_val: db_student.achievements = ach_val
        if enriched_data.get("github_data"): db_student.github_data = enriched_data["github_data"]
        if enriched_data.get("linkedin_data"): db_student.linkedin_data = enriched_data["linkedin_data"]
        if enriched_data.get("skill_evidence"): db_student.skill_evidence = enriched_data["skill_evidence"]

        # Sync Skills (Delete + Bulk Insert)
        db.query(Skill).filter(Skill.student_id == db_student.id).delete()
        skills_to_add = skill_result.get("skills_verified") or data.get("skills_json", [])
        for sk in skills_to_add:
            if not isinstance(sk, dict):
                sk = {"skill": str(sk), "category": "Other", "confidence": 0.5}
            db.add(Skill(
                student_id=db_student.id,
                name=sk.get("skill") or sk.get("name", ""),
                category=sk.get("category", "Other"),
                confidence_score=sk.get("confidence_score", sk.get("confidence", 0.5)),
                sources=sk.get("sources", ["resume"]),
            ))

        # Sync Projects (Manual override support)
        db.query(Project).filter(Project.student_id == db_student.id).delete()
        projects = record.get("projects") or enriched_data.get("enriched_projects") or data.get("projects", [])
        for p in projects:
            if not isinstance(p, dict):
                # Fallback if p is just a string (common LLM failure)
                p = {"title": str(p), "description": "", "tools": []}
            db.add(Project(student_id=db_student.id, title=p.get("title", "Project"),
                           description=p.get("description", ""), tools=p.get("tools", [])))

        # Sync Internships (Manual override support)
        db.query(Internship).filter(Internship.student_id == db_student.id).delete()
        internships = record.get("internships") or data.get("internships", [])
        for i in internships:
            if not isinstance(i, dict):
                i = {"company": str(i), "role": "Intern", "description": ""}
            db.add(Internship(student_id=db_student.id, company=i.get("company", ""),
                              role=i.get("role", ""), description=i.get("description", "")))

        # Scoring Logic
        db.flush()
        profile = {
            "raw_text":      db_student.raw_text,
            "skills_json":   [{"skill": s.name, "confidence_score": s.confidence_score} for s in db_student.skills],
            "github_data":   db_student.github_data,
            "linkedin_data": db_student.linkedin_data,
            "github_link":   db_student.github_link,
            "linkedin_link": db_student.linkedin_link,
            "internships":   [{"role": i.role, "company": i.company} for i in db_student.internships],
        }
        scores = self.matcher.calculate_baseline_scores(profile)
        db_student.ats_score      = scores["ats_score"]
        db_student.git_score      = scores["git_score"]
        db_student.linkedin_score  = scores["li_score"]
        db_student.total_score    = scores["total_score"]
        db_student.scores_breakdown = scores
        
        return db_student

    def _log_success(self, student_id, phase, duration_ms):
        """Logs a successful phase completion to the database."""
        db = SessionLocal()
        try:
            db.add(PipelineLog(
                student_id=student_id,
                phase=phase,
                status="success",
                duration_ms=round(duration_ms, 2)
            ))
            db.commit()
        except Exception as e:
            logger.error(f"Failed to log success: {e}")
        finally:
            db.close()

    def _log_error(self, student_id, phase, error):
        print(f"PIPELINE ERROR: student={student_id} phase={phase} error={error}")
        db = SessionLocal()
        try:
            db.add(PipelineLog(student_id=student_id, phase=phase, status="failed", error_message=str(error)))
            db.query(RawResume).filter(RawResume.student_id == student_id).update({
                "status": "failed",
                "error_message": f"[{phase}] {str(error)}"
            })
            db.commit()
            print(f"Logged error for {student_id}")
        except Exception as e: 
            print(f"CRITICAL: Failed to log error to DB: {e}")
        finally: 
            db.close()

def _isolated_batch_kb_upsert(kb_inputs):
    """Runs in a background thread to handle batch KB updates safely."""
    from core.resources import Resources
    logger.info(f"Background KB: Starting upsert for {len(kb_inputs)} students...")
    try:
        # Use singleton KB from Resources to avoid multi-instance conflicts on Windows
        kb = Resources.get_kb()
        if kb:
            kb.batch_upsert_to_kb(kb_inputs)
            logger.info("Background KB: Successfully finished batch upsert.")
        else:
            logger.error("Background KB: KB instance unavailable.")
    except Exception as e:
        logger.error(f"Background KB CRASH: {e}")
        import traceback
        logger.error(traceback.format_exc())

