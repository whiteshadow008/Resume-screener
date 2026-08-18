
import time
import logging
import json
from celery import chain, chord

from core.celery_app import celery_app
from core.database import SessionLocal, Student, RawResume, Project, Internship, Skill, GitHubActivity, PipelineLog, PipelineMetric

logger = logging.getLogger("pipeline.tasks")


# ---------------------------------------------------------------------------
# Helper: DB log writer
# ---------------------------------------------------------------------------

def _log_phase(student_id: str, phase: str, status: str, error: str = None, duration_ms: float = 0.0):
    db = SessionLocal()
    try:
        db.add(PipelineLog(
            student_id=student_id, phase=phase, status=status,
            error_message=error, duration_ms=duration_ms
        ))
        db.commit()
    finally:
        db.close()


# ---------------------------------------------------------------------------
# TASK 1: Ingestion (file-level)
# ---------------------------------------------------------------------------

@celery_app.task(
    bind=True,
    queue="ingestion",
    max_retries=3,
    default_retry_delay=5,
    name="core.tasks.ingest_resume",
)
def ingest_resume(self, file_path: str, source_type: str = "api_upload"):
    """Extract raw text from a resume file and store as RawResume."""
    t0 = time.time()
    try:
        from core.ingestion import IngestionEngine
        ingestor = IngestionEngine()
        records = ingestor.process_batch(file_path, source_type=source_type)

        db = SessionLocal()
        try:
            student_ids = []
            for record in records:
                # Idempotency: skip if already ingested
                existing = db.query(RawResume).filter(
                    RawResume.file_name == record["file_name"]
                ).first()
                if existing:
                    student_ids.append(existing.student_id)
                    continue

                raw = RawResume(
                    student_id    = record["student_id"],
                    file_name     = record["file_name"],
                    file_type     = record["file_type"],
                    source        = record["source"],
                    resume_text   = record["resume_text"],
                    file_size     = record["file_size"],
                    status        = "ingested",
                    task_id       = self.request.id,
                )
                db.add(raw)
                student_ids.append(record["student_id"])

            db.commit()
        finally:
            db.close()

        # Kick off parsing for each ingested record
        for sid in student_ids:
            parse_resume.apply_async(args=[sid], queue="parsing")

        duration_ms = (time.time() - t0) * 1000
        logger.info(f"[Ingestion] Ingested {len(student_ids)} records in {duration_ms:.0f}ms")
        return {"status": "ok", "student_ids": student_ids}

    except Exception as exc:
        logger.error(f"[Ingestion] Failed: {exc}")
        raise self.retry(exc=exc)


# ---------------------------------------------------------------------------
# TASK 2: Parsing (single resume)
# ---------------------------------------------------------------------------

@celery_app.task(
    bind=True,
    queue="parsing",
    max_retries=3,
    default_retry_delay=10,
    name="core.tasks.parse_resume",
)
def parse_resume(self, student_id: str):
    """Hybrid parse a single resume and persist structured data."""
    t0 = time.time()
    db = SessionLocal()
    try:
        raw = db.query(RawResume).filter(RawResume.student_id == student_id).first()
        if not raw:
            return {"status": "not_found", "student_id": student_id}

        if raw.status == "completed":
            return {"status": "skipped", "student_id": student_id}

        from core.parser import HybridResumeParser
        parser = HybridResumeParser()
        data = parser.parse_resume(raw.resume_text)

        if not data:
            raw.status = "parse_failed"
            db.commit()
            return {"status": "parse_failed", "student_id": student_id}

        # Upsert Student
        email = data.get("email") or student_id
        student = db.query(Student).filter(Student.email == email).first()
        if not student:
            student = Student(
                name=data.get("name"), email=email,
                phone=data.get("phone"), gpa=data.get("gpa"),
                education=data.get("education"), summary=data.get("summary"),
                raw_text=raw.resume_text,
                github_link=data.get("github_link"),
                linkedin_link=data.get("linkedin_link"),
            )
            db.add(student)
            db.flush()
        else:
            student.name     = data.get("name") or student.name
            student.phone    = data.get("phone") or student.phone
            student.gpa      = data.get("gpa") or student.gpa
            student.education   = data.get("education") or student.education
            student.summary     = data.get("summary") or student.summary
            student.github_link = data.get("github_link") or student.github_link
            student.linkedin_link = data.get("linkedin_link") or student.linkedin_link

        # Sync Projects
        db.query(Project).filter(Project.student_id == student.id).delete()
        for p in data.get("projects", []):
            db.add(Project(student_id=student.id, title=p.get("title", "Project"),
                           description=p.get("description", ""), tools=p.get("tools", [])))

        # Sync Internships
        db.query(Internship).filter(Internship.student_id == student.id).delete()
        for i in data.get("internships", []):
            db.add(Internship(student_id=student.id, company=i.get("company", ""),
                              role=i.get("role", ""), description=i.get("description", "")))

        # Sync Skills (basic confidence from parser)
        db.query(Skill).filter(Skill.student_id == student.id).delete()
        for sk in data.get("skills_json", []):
            db.add(Skill(
                student_id       = student.id,
                name             = sk.get("skill") or sk.get("name", ""),
                category         = sk.get("category", "Other"),
                confidence_score = sk.get("confidence", 0.5),
                sources          = ["resume"],
                resume_mentions  = 1,
            ))

        raw.status = "parsed"
        raw.task_id = self.request.id
        db.commit()

        duration_ms = (time.time() - t0) * 1000
        _log_phase(student_id, "parsing", "success", duration_ms=duration_ms)

        # Chain: kick off enrichment
        enrich_profile.apply_async(args=[student.id], queue="enrichment")
        return {"status": "ok", "student_id": student_id, "db_id": student.id}

    except Exception as exc:
        db.rollback()
        _log_phase(student_id, "parsing", "failed", str(exc))
        raise self.retry(exc=exc)
    finally:
        db.close()


# ---------------------------------------------------------------------------
# TASK 3: Enrichment
# ---------------------------------------------------------------------------

@celery_app.task(
    bind=True,
    queue="enrichment",
    max_retries=3,
    default_retry_delay=15,
    name="core.tasks.enrich_profile",
)
def enrich_profile(self, student_db_id: int):
    """Fetch GitHub data and enrich the student profile."""
    t0 = time.time()
    db = SessionLocal()
    try:
        student = db.get(Student, student_db_id)
        if not student:
            return {"status": "not_found"}

        import asyncio
        from core.enrichment import EnrichmentEngine
        enricher = EnrichmentEngine()

        profile_data = {
            "github_link":  student.github_link,
            "linkedin_link": student.linkedin_link,
            "skills":       [s.name for s in student.skills],
            "projects":     [{"title": p.title, "description": p.description} for p in student.projects],
        }
        enriched = asyncio.run(enricher.enrich_student(profile_data))

        # Persist GitHub data
        if enriched.get("github_data"):
            gh = enriched["github_data"]
            student.github_data = gh

            # Upsert GitHubActivity
            existing_gh = db.query(GitHubActivity).filter(
                GitHubActivity.student_id == student.id
            ).first()
            if existing_gh:
                existing_gh.username            = gh.get("username")
                existing_gh.repo_count          = gh.get("repo_count", 0)
                existing_gh.total_stars         = gh.get("total_stars", 0)
                existing_gh.commit_count_approx = gh.get("commit_count_approx", 0)
                existing_gh.followers           = gh.get("followers", 0)
                existing_gh.languages           = gh.get("languages", {})
                existing_gh.repositories        = gh.get("repositories", [])
            else:
                db.add(GitHubActivity(
                    student_id=student.id,
                    username=gh.get("username"),
                    repo_count=gh.get("repo_count", 0),
                    total_stars=gh.get("total_stars", 0),
                    commit_count_approx=gh.get("commit_count_approx", 0),
                    followers=gh.get("followers", 0),
                    languages=gh.get("languages", {}),
                    repositories=gh.get("repositories", []),
                ))

        if enriched.get("linkedin_data"):
            student.linkedin_data = enriched["linkedin_data"]
        if enriched.get("skill_evidence"):
            student.skill_evidence = enriched["skill_evidence"]

        db.commit()
        duration_ms = (time.time() - t0) * 1000
        _log_phase(str(student_db_id), "enrichment", "success", duration_ms=duration_ms)

        # Chain: skill analysis
        analyze_skills.apply_async(args=[student.id], queue="analysis")
        return {"status": "ok", "student_id": student_db_id}

    except Exception as exc:
        db.rollback()
        _log_phase(str(student_db_id), "enrichment", "failed", str(exc))
        raise self.retry(exc=exc)
    finally:
        db.close()


# ---------------------------------------------------------------------------
# TASK 4: Skill Analysis
# ---------------------------------------------------------------------------

@celery_app.task(
    bind=True,
    queue="analysis",
    max_retries=3,
    default_retry_delay=5,
    name="core.tasks.analyze_skills",
)
def analyze_skills(self, student_db_id: int):
    """Re-compute skill confidence using multi-source evidence."""
    t0 = time.time()
    db = SessionLocal()
    try:
        student = db.get(Student, student_db_id)
        if not student:
            return {"status": "not_found"}

        from core.skill_analyzer import SkillAnalyzer
        analyzer = SkillAnalyzer()

        input_data = {
            "student_id":    student_db_id,
            "resume_skills": [s.name for s in student.skills],
            "projects":      [{"title": p.title, "tools": p.tools or []} for p in student.projects],
            "github_data":   student.github_data,
            "linkedin_data": student.linkedin_data,
        }
        result = analyzer.analyze_student_skills(input_data)

        # Update Skill rows with enriched confidence
        verified = result.get("skills_verified", [])
        db.query(Skill).filter(Skill.student_id == student.id).delete()
        for sk in verified:
            db.add(Skill(
                student_id        = student.id,
                name              = sk["skill"],
                category          = sk.get("category", "Other"),
                confidence_score  = sk["confidence_score"],
                sources           = sk.get("sources", ["resume"]),
                resume_mentions   = sk.get("resume_mentions", 0),
                project_mentions  = sk.get("project_mentions", 0),
                github_repo_usage = sk.get("github_repo_usage", 0),
                linkedin_mentions = sk.get("linkedin_mentions", 0),
            ))

        db.commit()
        duration_ms = (time.time() - t0) * 1000
        _log_phase(str(student_db_id), "skill_analysis", "success", duration_ms=duration_ms)

        # Chain: baseline scoring
        score_candidate.apply_async(args=[student.id], queue="scoring")
        return {"status": "ok", "student_id": student_db_id}

    except Exception as exc:
        db.rollback()
        _log_phase(str(student_db_id), "skill_analysis", "failed", str(exc))
        raise self.retry(exc=exc)
    finally:
        db.close()


# ---------------------------------------------------------------------------
# TASK 5: Candidate Scoring
# ---------------------------------------------------------------------------

@celery_app.task(
    bind=True,
    queue="scoring",
    max_retries=3,
    default_retry_delay=5,
    name="core.tasks.score_candidate",
)
def score_candidate(self, student_db_id: int):
    """Compute baseline readiness scores and persist them."""
    t0 = time.time()
    db = SessionLocal()
    try:
        student = db.get(Student, student_db_id)
        if not student:
            return {"status": "not_found"}

        from core.matching import MatchingEngine
        matcher = MatchingEngine()

        profile = {
            "raw_text":     student.raw_text,
            "skills_json":  [{"skill": s.name, "confidence_score": s.confidence_score} for s in student.skills],
            "github_data":  student.github_data,
            "linkedin_data": student.linkedin_data,
            "internships":  [{"role": i.role, "company": i.company} for i in student.internships],
        }
        scores = matcher.calculate_baseline_scores(profile)

        student.ats_score      = scores["ats_score"]
        student.git_score      = scores["git_score"]
        student.linkedin_score = scores["li_score"]
        student.total_score    = scores["total_score"]
        student.scores_breakdown = scores
        db.commit()

        duration_ms = (time.time() - t0) * 1000
        _log_phase(str(student_db_id), "scoring", "success", duration_ms=duration_ms)

        # Final: generate embeddings
        generate_embeddings.apply_async(args=[student.id], queue="embedding")
        return {"status": "ok", "student_id": student_db_id, "scores": scores}

    except Exception as exc:
        db.rollback()
        _log_phase(str(student_db_id), "scoring", "failed", str(exc))
        raise self.retry(exc=exc)
    finally:
        db.close()


# ---------------------------------------------------------------------------
# TASK 6: Embedding Generation
# ---------------------------------------------------------------------------

@celery_app.task(
    bind=True,
    queue="embedding",
    max_retries=3,
    default_retry_delay=10,
    name="core.tasks.generate_embeddings",
)
def generate_embeddings(self, student_db_id: int):
    """Upsert the student's vector embedding in ChromaDB."""
    t0 = time.time()
    db = SessionLocal()
    try:
        student = db.get(Student, student_db_id)
        if not student:
            return {"status": "not_found"}

        from core.rag import TalentKnowledgeBase
        kb = TalentKnowledgeBase()

        student_data = {
            "id":          student.id,
            "name":        student.name,
            "summary":     student.summary,
            "skills_json": [{"name": s.name} for s in student.skills],
            "projects":    [{"title": p.title, "description": p.description} for p in student.projects],
            "internships": [{"role": i.role, "company": i.company} for i in student.internships],
        }
        kb.upsert_to_kb(student_data)

        # Mark raw resume as completed
        db.query(RawResume).filter(RawResume.student_id.contains(str(student_db_id))).update(
            {"status": "completed"}, synchronize_session=False
        )
        db.commit()

        duration_ms = (time.time() - t0) * 1000
        _log_phase(str(student_db_id), "embedding", "success", duration_ms=duration_ms)
        logger.info(f"[Pipeline] Student {student_db_id} fully processed in pipeline.")
        return {"status": "completed", "student_id": student_db_id}

    except Exception as exc:
        db.rollback()
        _log_phase(str(student_db_id), "embedding", "failed", str(exc))
        raise self.retry(exc=exc)
    finally:
        db.close()


# ---------------------------------------------------------------------------
# BATCH: Parse multiple resumes in one LLM call — Step 4
# ---------------------------------------------------------------------------

@celery_app.task(
    bind=True,
    queue="parsing",
    max_retries=2,
    default_retry_delay=30,
    name="core.tasks.batch_parse_resumes",
)
def batch_parse_resumes(self, student_ids: list):
    """
    Parse up to 10 resumes in a single LLM call to reduce API usage.
    Step 4 implementation.
    """
    t0 = time.time()
    db = SessionLocal()
    try:
        records = db.query(RawResume).filter(RawResume.student_id.in_(student_ids)).all()
        if not records:
            return {"status": "not_found"}

        from core.parser import HybridResumeParser
        parser = HybridResumeParser()
        results = parser.batch_parse([r.resume_text for r in records])

        for raw, data in zip(records, results):
            if not data:
                raw.status = "parse_failed"
                continue

            email = data.get("email") or raw.student_id
            student = db.query(Student).filter(Student.email == email).first()
            if not student:
                student = Student(
                    name=data.get("name"), email=email,
                    phone=data.get("phone"), gpa=data.get("gpa"),
                    education=data.get("education"), summary=data.get("summary"),
                    raw_text=raw.resume_text,
                    github_link=data.get("github_link"),
                    linkedin_link=data.get("linkedin_link"),
                )
                db.add(student)
                db.flush()

            db.query(Project).filter(Project.student_id == student.id).delete()
            for p in data.get("projects", []):
                db.add(Project(student_id=student.id, title=p.get("title", "Project"),
                               description=p.get("description", ""), tools=p.get("tools", [])))

            db.query(Internship).filter(Internship.student_id == student.id).delete()
            for i in data.get("internships", []):
                db.add(Internship(student_id=student.id, company=i.get("company", ""),
                                  role=i.get("role", "")))

            raw.status = "parsed"

            # Trigger remaining pipeline for each student
            enrich_profile.apply_async(args=[student.id], queue="enrichment")

        db.commit()
        duration_ms = (time.time() - t0) * 1000
        logger.info(f"[BatchParse] Parsed {len(records)} resumes in {duration_ms:.0f}ms")
        return {"status": "ok", "parsed": len(records)}

    except Exception as exc:
        db.rollback()
        raise self.retry(exc=exc)
    finally:
        db.close()
