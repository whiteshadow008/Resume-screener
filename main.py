"""
Production FastAPI Server — All 14 Steps Integrated
New routes: /auth/*, /ats/*, /metrics, updated /students, /query-talent, /match-jd
"""
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from fastapi import (
    FastAPI, UploadFile, File, Form, HTTPException,
    Depends, BackgroundTasks, status, Request, Response
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy.orm import Session
from pydantic import BaseModel
from typing import Optional
import os, shutil, uuid, re, asyncio, logging
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger("main")
logging.basicConfig(level=logging.INFO)

# Core imports
from core.database import (
    SessionLocal, init_db, get_db,
    Student, Project, Internship, Skill, JobDescription,
    RawResume, Shortlist, User, UserRole, PipelineStage,
    CandidatePipeline, Interview, Offer, PipelineMetric, PipelineLog, EmailLog,
    DeveloperActionLog,
)
from core.ingestion  import IngestionEngine
from core.parser     import HybridResumeParser
from core.enrichment import EnrichmentEngine
from core.skill_analyzer import SkillAnalyzer
from core.rag        import TalentKnowledgeBase
from core.matching   import MatchingEngine
from core.analytics  import AnalyticsEngine
from core.orchestrator import PipelineOrchestrator
from core.auth import (
    hash_password, verify_password, create_access_token,
    require_auth, require_role, log_recruiter_query,
    require_developer,
)
from core.ats        import ATSEngine
from core.monitoring import get_metrics_response, PrometheusMiddleware
from core.resources import Resources

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

app = FastAPI(
    title="AI Talent Intelligence Platform",
    description="Production-grade AI resume screening and talent matching system",
    version="2.0.0",
)

# Prometheus middleware
app.add_middleware(PrometheusMiddleware)

# CORS — restrict to configured origins instead of "*"
_default_cors = [
    "http://localhost:8000",
    "http://127.0.0.1:8000",
    "http://localhost:3000",
]
cors_origins = [
    o.strip()
    for o in os.environ.get("CORS_ORIGINS", ",".join(_default_cors)).split(",")
    if o.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)

init_db()
Resources.preload_all() # Step 14: Eager load heavy models for stability on Windows
app.mount("/static", StaticFiles(directory="static"), name="static")
# NOTE: /uploads is intentionally NOT mounted publicly — resume PDFs contain PII
# and are only served via the authenticated /resumes/{student_id} route.

# ---------------------------------------------------------------------------
# Shared engine instances (using pre-loaded singletons)
# ---------------------------------------------------------------------------

ingestor    = IngestionEngine()
parser      = Resources.get_nlp()
parser_instance = HybridResumeParser() 
enricher    = EnrichmentEngine()
analyzer    = SkillAnalyzer()
kb          = Resources.get_kb()
matcher     = MatchingEngine()
orchestrator = PipelineOrchestrator(parser_instance, enricher, analyzer, kb, matcher)
ats_engine  = ATSEngine()


# Use Celery tasks if Redis is available, otherwise fall back to sync orchestrator
_USE_CELERY = bool(os.environ.get("REDIS_URL"))

# ---------------------------------------------------------------------------
# Pydantic request/response models
# ---------------------------------------------------------------------------

class LoginRequest(BaseModel):
    username: str
    password: str

class RegisterRequest(BaseModel):
    username: str
    email: str
    password: str
    role: str = "recruiter"
    institution: Optional[str] = None

class AdvanceStageRequest(BaseModel):
    pipeline_id: int
    stage: str

class ScheduleInterviewRequest(BaseModel):
    pipeline_id: int
    scheduled_at: str    # ISO datetime string
    format: str
    interviewer: str

class InterviewFeedbackRequest(BaseModel):
    interview_id: int
    feedback: str
    rating: float

class MakeOfferRequest(BaseModel):
    pipeline_id: int
    package_lpa: float
    role_title: str
    start_date: str

class AddNoteRequest(BaseModel):
    pipeline_id: int
    note: str

class DeveloperDeleteRequest(BaseModel):
    reason: str

class BulkDeleteRequest(BaseModel):
    ids: list[int]
    reason: str

class BulkDeleteResumesRequest(BaseModel):
    ids: list[str]
    reason: str

class DeveloperEditRequest(BaseModel):
    name: Optional[str] = None
    email: Optional[str] = None
    phone: Optional[str] = None
    branch: Optional[str] = None
    batch_year: Optional[int] = None
    tenth_percent: Optional[float] = None
    twelfth_percent: Optional[float] = None
    current_cgpa: Optional[float] = None
    education: Optional[str] = None
    summary: Optional[str] = None
    achievements: Optional[list] = None
    skills_json: Optional[list] = None
    projects: Optional[list] = None
    reason: str 

# ---------------------------------------------------------------------------
# Static pages
# ---------------------------------------------------------------------------

@app.get("/")
async def root():
    return FileResponse("static/index.html")

@app.get("/institution")
async def institution():
    return FileResponse("static/institution.html")

@app.get("/recruiter")
async def recruiter():
    return FileResponse("static/recruiter.html")

@app.get("/developer")
async def developer_dashboard():
    return FileResponse("static/developer.html")

@app.get("/login")
async def login_page():
    return FileResponse("static/login.html")

@app.get("/register")
async def register_page():
    return FileResponse("static/register.html")

# ---------------------------------------------------------------------------
# Step 14: Prometheus metrics endpoint
# ---------------------------------------------------------------------------

@app.get("/metrics", tags=["monitoring"])
async def metrics():
    data, content_type = get_metrics_response()
    return Response(content=data, media_type=content_type)

# ---------------------------------------------------------------------------
# Step 11: Authentication routes
# ---------------------------------------------------------------------------

@app.post("/auth/register", tags=["auth"])
async def register(req: RegisterRequest, db: Session = Depends(get_db)):
    if db.query(User).filter(User.username == req.username).first():
        raise HTTPException(status_code=400, detail="Username already taken")
    if db.query(User).filter(User.email == req.email).first():
        raise HTTPException(status_code=400, detail="Email already registered")

    role_map = {
        "admin": UserRole.ADMIN,
        "institution": UserRole.INSTITUTION,
        "recruiter": UserRole.RECRUITER,
        "developer": UserRole.DEVELOPER,
    }
    role = role_map.get(req.role.lower(), UserRole.RECRUITER)

    user = User(
        username=req.username,
        email=req.email,
        hashed_password=hash_password(req.password),
        role=role,
        institution=req.institution,
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return {"status": "success", "user_id": user.id, "role": user.role.value}


@app.post("/auth/login", tags=["auth"])
async def login(form_data: OAuth2PasswordRequestForm = Depends(), db: Session = Depends(get_db)):
    user = db.query(User).filter(User.username == form_data.username).first()
    if not user or not verify_password(form_data.password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    token = create_access_token({"sub": str(user.id), "role": user.role.value})
    return {
        "access_token": token,
        "token_type": "bearer",
        "role": user.role.value,
        "username": user.username,
    }


@app.get("/auth/me", tags=["auth"])
async def me(current_user: User = Depends(require_auth)):
    return {
        "id":          current_user.id,
        "username":    current_user.username,
        "email":       current_user.email,
        "role":        current_user.role.value,
        "institution": current_user.institution,
    }

# ---------------------------------------------------------------------------
# Resume upload (Step 2: triggers Celery or sync pipeline)
# ---------------------------------------------------------------------------

@app.post("/upload-resume", tags=["pipeline"])
async def upload_resume(
    files: Optional[list[UploadFile]] = File(None),
    drive_link: str  = Form(None),
    batch_year: Optional[int] = Form(None),
    branch: Optional[str] = Form(None),
    db: Session      = Depends(get_db),
    current_user: User = Depends(require_auth),
):
    try:
        combined_ingested = []
        if drive_link:
            ingested_records = ingestor.handle_gdrive(drive_link)
            for r in ingested_records:
                r["batch_year"] = batch_year
                r["branch"] = branch
            combined_ingested.extend(ingested_records)

        if files:
            upload_dir = "./uploads"
            os.makedirs(upload_dir, exist_ok=True)
            for file in files:
                file_id  = str(uuid.uuid4())
                ext      = file.filename.split(".")[-1]
                file_path = os.path.join(upload_dir, f"{file_id}.{ext}")
                with open(file_path, "wb") as buffer:
                    shutil.copyfileobj(file.file, buffer)
                recs = ingestor.process_batch(file_path, source_type="api_upload")
                for r in recs:
                    r["batch_year"] = batch_year
                    r["branch"] = branch
                combined_ingested.extend(recs)

        if not combined_ingested:
            raise HTTPException(status_code=400, detail="No source provided")

        # Step 1: Bulk insert raw resumes to DB
        for record in combined_ingested:
            db.merge(RawResume(
                student_id=record["student_id"], file_name=record["file_name"],
                file_type=record["file_type"], source=record["source"],
                resume_text=record["resume_text"], file_size=record["file_size"],
                batch_year=record.get("batch_year"), branch=record.get("branch"),
                status="ingested",
            ))
        db.commit()

        # Step 2: High-speed async pipeline
        asyncio.create_task(orchestrator.process_resumes_batch(combined_ingested))

        return {
            "status": "success",
            "message": f"Successfully ingested {len(combined_ingested)} resumes. High-speed processing started.",
            "count": len(combined_ingested),
        }
    except Exception as e:
        logger.error(f"Upload failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/sync-pending", tags=["pipeline"])
async def sync_pending(
    db: Session = Depends(get_db),
    current_user: User = Depends(require_auth),
):
    # Include 'ingested' (newly uploaded), 'processing' (stuck/interrupted), and 'failed' (for retry)
    pending = db.query(RawResume).filter(RawResume.status.in_(["ingested", "processing", "failed"])).all()
    if not pending:
        return {"status": "success", "message": "No pending resumes found."}

    records = [
        {"student_id": p.student_id, "file_name": p.file_name,
         "resume_text": p.resume_text, "file_type": p.file_type,
         "source": p.source, "file_size": p.file_size}
        for p in pending
    ]
    asyncio.create_task(orchestrator.process_resumes_batch(records))
    return {"status": "success", "message": f"Syncing {len(records)} resumes from queue (includes retries)."}


@app.post("/reprocess-failed", tags=["pipeline"])
async def reprocess_failed(
    db: Session = Depends(get_db),
    current_user: User = Depends(require_auth),
):
    """Specifically pick up only 'failed' records and push them back into the high-speed pipeline."""
    failed = db.query(RawResume).filter(RawResume.status == "failed").all()
    if not failed:
        return {"status": "success", "message": "No failed resumes found to reprocess."}

    records = [
        {"student_id": p.student_id, "file_name": p.file_name,
         "resume_text": p.resume_text, "file_type": p.file_type,
         "source": p.source, "file_size": p.file_size}
        for p in failed
    ]
    
    # Mark as 'ingested' so the orchestrator picks them up as new work
    for f in failed:
        f.status = "ingested"
    db.commit()

    asyncio.create_task(orchestrator.process_resumes_batch(records))
    return {"status": "success", "message": f"Reprocessing {len(records)} failed resumes."}

# ---------------------------------------------------------------------------
# Student queries
# ---------------------------------------------------------------------------

@app.get("/students", tags=["students"])
def get_students(
    skill: str = None,
    min_score: float = None,
    has_internship: bool = None,
    branch: str = None,
    batch_year: int = None,
    max_backlogs: int = None,
    search: str = None,
    sort: str = "recent",  # "recent" (last processed first) | "score"
    db: Session = Depends(get_db),
    current_user: User = Depends(require_auth),
):
    # Pass db to serializer
    students_query = db.query(Student)
    log_recruiter_query(current_user, "list_students",
                            f"skill={skill} min_score={min_score} branch={branch} batch={batch_year}", db)

    query = db.query(Student)
    if branch:
        query = query.filter(Student.branch == branch)
    if batch_year:
        query = query.filter(Student.batch_year == batch_year)
    if max_backlogs is not None:
        query = query.filter(Student.active_backlogs <= max_backlogs)
    if has_internship:
        query = query.join(Internship).distinct()
    if search:
        like = f"%{search.strip()}%"
        query = query.filter(
            (Student.name.ilike(like)) | (Student.email.ilike(like))
        )

    if sort == "score":
        students = query.order_by(Student.ats_score.desc()).all()
    else:
        # Most recently added/completed first
        students = query.order_by(Student.created_at.desc(), Student.id.desc()).all()

    if skill:
        skill_lower = skill.lower()
        students = [s for s in students if any(
            skill_lower in sk.name.lower() for sk in s.skills
        )]
    if min_score is not None:
        students = [s for s in students if (s.total_score or 0) >= min_score]

    return [_serialize_student_summary(s, db) for s in students]


@app.get("/student-metadata", tags=["students"])
def get_student_metadata(
    db: Session = Depends(get_db),
    current_user: User = Depends(require_auth),
):
    """Return unique branches and batch years for filter dropdowns."""
    branches = db.query(Student.branch).filter(Student.branch != None).distinct().all()
    batches = db.query(Student.batch_year).filter(Student.batch_year != None).distinct().all()
    return {
        "branches": [b[0] for b in branches if b[0]],
        "batches": [b[0] for b in batches if b[0]]
    }

@app.get("/students/{student_id}", tags=["students"])
def get_student_detail(
    student_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_auth),
):
    student = db.get(Student, student_id)
    if not student:
        raise HTTPException(status_code=404, detail="Student not found")

    if current_user:
        log_recruiter_query(current_user, "view_student", f"student_id={student_id}", db)

    return _serialize_student_detail(student, db)


def _serialize_student_summary(s: Student, db: Session = None) -> dict:
    return {
        "id":             s.id,
        "name":           s.name,
        "email":          s.email,
        "phone":          s.phone,
        "tenth_percent":  s.tenth_percent,
        "twelfth_percent": s.twelfth_percent,
        "current_cgpa":   s.current_cgpa,
        "gpa":            s.gpa,
        "branch":         s.branch,
        "batch_year":     s.batch_year,
        "active_backlogs": s.active_backlogs,
        "education":      s.education,
        "skills_json":    s.skills_json,
        "projects":        [{"title": p.title, "description": p.description} for p in s.projects],
        "github_link":    s.github_link,
        "linkedin_link":  s.linkedin_link,
        "ats_score":      s.ats_score or 0,
        "git_score":      s.git_score or 0,
        "linkedin_score": s.linkedin_score or 0,
        "total_score":    s.total_score or 0,
        "scores_breakdown": s.scores_breakdown or {},
        "internships":    [{"role": i.role, "company": i.company} for i in s.internships],
        "has_internship": len(s.internships) > 0,
        "achievements":   s.achievements or [],
        "has_been_emailed": db.query(EmailLog).filter(EmailLog.student_id == s.id).count() > 0 if db else False,
        "status": getattr(db.get(RawResume, s.resume_filename.split('.')[0]), "status", "completed") if (db and s.resume_filename and '.' in s.resume_filename) else "completed"
    }


def _serialize_student_detail(s: Student, db: Session = None) -> dict:
    base = _serialize_student_summary(s, db)
    base.update({
        "summary":          s.summary,
        "raw_text":         s.raw_text,
        "github_data":      s.github_data,
        "linkedin_data":    s.linkedin_data,
        "evidence":         s.skill_evidence,
        "projects":         [{"title": p.title, "description": p.description, "tools": p.tools, "github_repo": p.github_repo} for p in s.projects],
        "internships":      [{"role": i.role, "company": i.company, "description": i.description} for i in s.internships],
        "scores_breakdown": s.scores_breakdown,
        "domain_score":     s.domain_score or 0,
        "resume_filename":  s.resume_filename,
        "achievements":     s.achievements or [],
    })
    return base

@app.get("/resumes/{student_id}", tags=["students"])
def get_resume_file(
    student_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_auth),
):
    student = db.get(Student, student_id)
    if not student or not student.resume_filename:
        raise HTTPException(status_code=404, detail="Resume file not found")
    
    file_path = os.path.join("./uploads", student.resume_filename)
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="Resume file missing on disk")
    
    return FileResponse(file_path)

# ---------------------------------------------------------------------------
# Talent search — Step 9 hybrid search
# ---------------------------------------------------------------------------

@app.post("/query-talent", tags=["search"])
async def query_talent(
    query: str = Form(...),
    min_score: Optional[float] = Form(None),
    has_internship: Optional[bool] = Form(None),
    skill_filter: Optional[str] = Form(None),
    db: Session = Depends(get_db),
    current_user: User = Depends(require_auth),
):
    if current_user:
        log_recruiter_query(current_user, "query_talent", f"query={query[:80]}", db)

    # Use hybrid search (Step 9)
    profiles, vector_scores, latency_ms = kb.hybrid_search(
        query, db,
        min_score=min_score,
        has_internship=has_internship,
        skill_filter=skill_filter,
    )

    # LLM synthesis on top results
    if profiles:
        answer, _ = kb.natural_language_query(query, db)
    else:
        answer = "No matching candidates found."

    return {
        "answer":     answer,
        "count":      len(profiles),
        "profiles":   [_serialize_student_summary(p, db) for p in profiles], # Return full actionable data
        "latency_ms": round(latency_ms, 1),
    }

# ---------------------------------------------------------------------------
# JD Matching
# ---------------------------------------------------------------------------

@app.post("/match-jd", tags=["matching"])
async def match_jd(
    jd_text: str = Form(None),
    jd_file: UploadFile = File(None),
    db: Session = Depends(get_db),
    current_user: User = Depends(require_auth),
):
    if jd_file:
        file_path = os.path.join("./uploads", f"jd_{uuid.uuid4()}")
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(jd_file.file, buffer)
        jd_text = parser.extract_text(file_path)

    if not jd_text:
        raise HTTPException(status_code=400, detail="No JD text or file provided")

    jd_reqs = matcher.parse_job_description(jd_text)
    jd_reqs["description"] = jd_text

    db_jd = JobDescription(
        title=jd_reqs.get("job_role", "Matched Job"),
        description=jd_text,
        required_skills=jd_reqs.get("required_skills", []),
        preferred_skills=jd_reqs.get("preferred_skills", []),
        domain=jd_reqs.get("domain", "general"),
        recruiter_id=current_user.id if current_user else None,
    )
    db.add(db_jd)
    db.commit()
    db.refresh(db_jd)

    students = db.query(Student).all()
    results = []

    for s in students:
        student_profile = {
            "skills_json": s.skills_json,
            "projects":    [{"title": p.title, "description": p.description} for p in s.projects],
            "github_data": s.github_data,
            "internships": [{"role": i.role, "company": i.company} for i in s.internships],
        }
        score_data = matcher.calculate_final_score(student_profile, jd_reqs)
        results.append({
            "student_id":  s.id,
            "name":        s.name,
            "match_score": score_data["final_score"],
            "breakdown":   score_data["breakdown"],
            "ats_score":   s.ats_score,
            "git_score":   s.git_score,
            "li_score":    s.linkedin_score,
            "explanation": (
                f"Skill Match: {score_data['breakdown']['skill_match']}% | "
                f"Domain: {score_data['breakdown']['domain_relevance']}% | "
                f"Confidence: {score_data['breakdown']['skill_confidence']}%"
            ),
            "jd_id":       db_jd.id,
        })

    results.sort(key=lambda x: x["match_score"], reverse=True)

    if current_user:
        log_recruiter_query(current_user, "match_jd", f"jd_id={db_jd.id} results={len(results)}", db)

    return {"job_title": jd_reqs.get("job_role", "Unknown"), "jd_id": db_jd.id, "matches": results}

# ---------------------------------------------------------------------------
# Shortlist
# ---------------------------------------------------------------------------

@app.post("/shortlist", tags=["ats"])
def add_to_shortlist(
    student_id: int = Form(...),
    job_title:  str = Form(...),
    jd_id: Optional[int] = Form(None),
    db: Session = Depends(get_db),
    current_user: User = Depends(require_auth),
):
    entry = Shortlist(
        student_id=student_id,
        job_title=job_title,
        jd_id=jd_id,
        recruiter_id=current_user.id if current_user else None,
    )
    db.add(entry)
    db.commit()
    return {"status": "success"}


@app.post("/send-email", tags=["communication"])
async def send_email(
    student_id: int = Form(...),
    subject:    str = Form(...),
    body:       str = Form(...),
    db: Session = Depends(get_db),
    current_user: User = Depends(require_auth),
):
    student = db.get(Student, student_id)
    if not student:
        raise HTTPException(status_code=404, detail="Student not found")

    # MOCK EMAIL SENDING - In production, use an SMTP client or API
    print(f"--- MOCK EMAIL ---")
    print(f"To: {student.email}")
    print(f"Subject: {subject}")
    print(f"Body: {body[:100]}...")
    print(f"------------------")

    log = EmailLog(
        student_id=student_id,
        recruiter_id=current_user.id if current_user else None,
        subject=subject,
        body=body,
        status="sent"
    )
    db.add(log)
    db.commit()
    
    return {"status": "success", "message": f"Email sent to {student.email}"}


@app.get("/export-shortlist", tags=["ats"])
def export_shortlist(
    format: str = "csv",
    db: Session = Depends(get_db),
    current_user: User = Depends(require_auth),
):
    shortlisted = db.query(Shortlist).all()
    data = []
    for item in shortlisted:
        s = item.student
        data.append({
            "student_id": s.id,
            "name":       s.name,
            "job_title":  item.job_title,
            "skills":     ", ".join([sk.name for sk in s.skills[:10]]),
            "total_score": s.total_score or 0,
        })

    if format == "json":
        return data

    import pandas as pd, io
    df = pd.DataFrame(data)
    stream = io.StringIO()
    df.to_csv(stream, index=False)
    response = StreamingResponse(iter([stream.getvalue()]), media_type="text/csv")
    response.headers["Content-Disposition"] = "attachment; filename=shortlist.csv"
    return response

# ---------------------------------------------------------------------------
# Step 10: ATS Workflow routes
# ---------------------------------------------------------------------------

@app.post("/ats/apply", tags=["ats"])
def ats_apply(
    student_id: int = Form(...),
    jd_id: int      = Form(...),
    db: Session     = Depends(get_db),
    current_user: User = Depends(require_auth),
):
    pipeline = ats_engine.apply(
        student_id, jd_id,
        recruiter_id=current_user.id if current_user else None,
        db=db,
    )
    return {"pipeline_id": pipeline.id, "stage": pipeline.stage.value}


@app.post("/ats/stage", tags=["ats"])
def advance_ats_stage(
    req: AdvanceStageRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_auth),
):
    try:
        stage = PipelineStage(req.stage)
    except ValueError:
        raise HTTPException(status_code=400, detail=f"Invalid stage: {req.stage}")
    pipeline = ats_engine.advance_stage(req.pipeline_id, stage, db)
    return {"pipeline_id": pipeline.id, "stage": pipeline.stage.value}


@app.post("/ats/interview/schedule", tags=["ats"])
def schedule_interview(
    req: ScheduleInterviewRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_auth),
):
    interview = ats_engine.schedule_interview(
        pipeline_id=req.pipeline_id,
        scheduled_at=datetime.fromisoformat(req.scheduled_at),
        format=req.format,
        interviewer=req.interviewer,
        db=db,
    )
    return {"interview_id": interview.id, "scheduled_at": str(interview.scheduled_at)}


@app.post("/ats/interview/feedback", tags=["ats"])
def complete_interview_feedback(
    req: InterviewFeedbackRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_auth),
):
    interview = ats_engine.complete_interview(req.interview_id, req.feedback, req.rating, db)
    return {"interview_id": interview.id, "completed": interview.completed, "rating": interview.rating}


@app.post("/ats/offer", tags=["ats"])
def make_offer(
    req: MakeOfferRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_auth),
):
    offer = ats_engine.make_offer(
        pipeline_id=req.pipeline_id,
        package_lpa=req.package_lpa,
        role_title=req.role_title,
        start_date=datetime.fromisoformat(req.start_date),
        db=db,
    )
    return {"offer_id": offer.id, "status": offer.status, "package_lpa": offer.package_lpa}


@app.post("/ats/note", tags=["ats"])
def add_recruiter_note(
    req: AddNoteRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_auth),
):
    note = ats_engine.add_note(
        req.pipeline_id, req.note,
        author_id=current_user.id if current_user else None,
        db=db,
    )
    return {"note_id": note.id}


@app.get("/ats/pipeline/{jd_id}", tags=["ats"])
def get_pipeline(
    jd_id: int,
    stage: Optional[str] = None,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_auth),
):
    stage_enum = PipelineStage(stage) if stage else None
    entries    = ats_engine.get_pipeline_for_jd(jd_id, stage=stage_enum, db=db)
    return [
        {
            "pipeline_id": e.id,
            "student_id":  e.student_id,
            "student_name": e.student.name if e.student else None,
            "stage":       e.stage.value,
            "updated_at":  str(e.updated_at),
        }
        for e in entries
    ]


@app.get("/ats/dashboard", tags=["ats"])
def ats_dashboard(
    db: Session = Depends(get_db),
    current_user: User = Depends(require_auth),
):
    return ats_engine.get_dashboard_stats(db)

# ---------------------------------------------------------------------------
# Analytics
# ---------------------------------------------------------------------------

@app.get("/analytics", tags=["analytics"])
def get_analytics(
    skill: Optional[str] = None,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_auth),
):
    engine   = AnalyticsEngine(db)
    students = db.query(Student).all()
    
    if skill:
        skill_lower = skill.lower()
        students = [s for s in students if any(
            skill_lower in (sk.get("skill") or sk.get("name") or "").lower() 
            for sk in (s.skills_json or [])
        )]
        
    return engine.get_all_analytics(students, skill=skill)

# ---------------------------------------------------------------------------
# Monitoring
# ---------------------------------------------------------------------------

@app.get("/monitoring", tags=["monitoring"])
def get_monitoring(
    db: Session = Depends(get_db),
    current_user: User = Depends(require_auth),
):
    from sqlalchemy import desc
    metrics = db.query(PipelineMetric).order_by(desc(PipelineMetric.timestamp)).limit(20).all()
    logs    = db.query(PipelineLog).order_by(desc(PipelineLog.timestamp)).limit(50).all()
    return {
        "metrics": [
            {"phase": m.phase, "avg_ms": m.average_time_ms, "count": m.processed_records,
             "failures": m.failure_count, "timestamp": str(m.timestamp)}
            for m in metrics
        ],
        "logs": [
            {"student_id": l.student_id, "phase": l.phase, "status": l.status,
             "duration_ms": l.duration_ms, "error": l.error_message, 
             "retry_count": l.retry_count, "timestamp": str(l.timestamp)}
            for l in logs
        ],
    }

# ---------------------------------------------------------------------------
# Pipeline Stats — real-time counts for dashboard (pure queries, no logic)
# ---------------------------------------------------------------------------

@app.get("/pipeline-stats", tags=["monitoring"])
def pipeline_stats(
    db: Session = Depends(get_db),
    current_user: User = Depends(require_auth),
):
    """Return live ingestion & processing counts for the overview dashboard."""
    from sqlalchemy import func, text

    # Raw resume status counts
    status_rows = (
        db.query(RawResume.status, func.count(RawResume.student_id))
        .group_by(RawResume.status)
        .all()
    )
    status_counts = {row[0]: row[1] for row in status_rows}
    total_uploaded = sum(status_counts.values())

    # Students fully saved
    total_students = db.query(func.count(Student.id)).scalar()

    # Phase success counts from pipeline_logs
    phase_rows = (
        db.query(PipelineLog.phase, func.count(PipelineLog.id))
        .filter(PipelineLog.status == "success")
        .group_by(PipelineLog.phase)
        .all()
    )
    phase_success = {row[0]: row[1] for row in phase_rows}

    # Phase avg latencies
    latency_rows = (
        db.query(PipelineLog.phase, func.avg(PipelineLog.duration_ms))
        .filter(PipelineLog.status == "success")
        .group_by(PipelineLog.phase)
        .all()
    )
    phase_latency = {row[0]: round(row[1] or 0, 1) for row in latency_rows}

    # Recent activity
    recent_activity = (
        db.query(PipelineLog.student_id, PipelineLog.phase, PipelineLog.status, PipelineLog.duration_ms, PipelineLog.timestamp, PipelineLog.error_message)
        .order_by(PipelineLog.timestamp.desc())
        .limit(8)
        .all()
    )

    # Failed Records List
    failed_records = (
        db.query(RawResume.student_id, RawResume.file_name, RawResume.error_message, RawResume.upload_timestamp)
        .filter(RawResume.status == "failed")
        .limit(20)
        .all()
    )

    # Processing Records List (High accuracy timing)
    processing_records = (
        db.query(RawResume.student_id, RawResume.file_name, RawResume.upload_timestamp)
        .filter(RawResume.status == "processing")
        .limit(10)
        .all()
    )

    return {
        "total_uploaded":  total_uploaded,
        "ingested":        status_counts.get("ingested",   0),
        "processing":      status_counts.get("processing", 0),
        "completed":       status_counts.get("completed",  0),
        "failed":          status_counts.get("failed",     0),
        "total_students":  total_students,
        "phase_success":   phase_success,
        "phase_latency_ms": phase_latency,
        "recent_activity": [
            {
                "student_id": r[0][:8] + "..." if r[0] else "N/A",
                "phase":      r[1],
                "status":     r[2],
                "duration_ms": r[3] or 0,
                "timestamp":  str(r[4]),
                "error":      (r[5] or "")[:120],
            }
            for r in recent_activity
        ],
        "failed_records": [
            {
                "id": r[0],
                "file_name": r[1],
                "error": r[2] or "Unknown error",
                "timestamp": str(r[3])
            }
            for r in failed_records
        ],
        "processing_records": [
            {
                "id": r[0][:8] + "..." if r[0] else "N/A",
                "file_name": r[1],
                "timestamp": str(r[2])
            }
            for r in processing_records
        ]
    }


# ---------------------------------------------------------------------------
# Developer Administration — Audited Actions
# ---------------------------------------------------------------------------

@app.delete("/developer/students/{student_id}", tags=["developer"])
async def developer_delete_student(
    student_id: int, 
    req: DeveloperDeleteRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_developer)
):
    student = db.get(Student, student_id)
    if not student:
        raise HTTPException(status_code=404, detail="Student record not found")
    
    # Log the action before deleting
    log_entry = DeveloperActionLog(
        developer_id=current_user.id,
        action="DELETE_STUDENT",
        target_id=student_id,
        target_name=student.name,
        reason=req.reason,
        timestamp=datetime.utcnow()
    )
    db.add(log_entry)
    
    # Delete associated data in vector DB too if needed
    try:
        kb.collection.delete(ids=[str(student_id)])
    except:
        pass # Best effort

    db.delete(student)
    db.commit()
    return {"status": "success", "message": f"Student {student_id} deleted by developer."}


@app.post("/developer/bulk-delete-students", tags=["developer"])
async def bulk_delete_students(
    req: BulkDeleteRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_developer)
):
    students = db.query(Student).filter(Student.id.in_(req.ids)).all()
    if not students:
        return {"status": "success", "message": "No students found to delete."}

    for student in students:
        log_entry = DeveloperActionLog(
            developer_id=current_user.id,
            action="BULK_DELETE_STUDENT",
            target_id=student.id,
            target_name=student.name,
            reason=req.reason,
            timestamp=datetime.utcnow()
        )
        db.add(log_entry)
        try:
            kb.collection.delete(ids=[str(student.id)])
        except:
            pass
        db.delete(student)
    
    db.commit()
    return {"status": "success", "message": f"Deleted {len(students)} student records."}


@app.get("/developer/resumes", tags=["developer"])
async def get_raw_resumes(
    db: Session = Depends(get_db),
    current_user: User = Depends(require_developer)
):
    resumes = db.query(RawResume).order_by(RawResume.upload_timestamp.desc()).all()
    return [
        {
            "id": r.student_id,
            "student_id": r.student_id,
            "file_name": r.file_name,
            "status": r.status,
            "error": r.error_message,
            "timestamp": str(r.upload_timestamp)
        }
        for r in resumes
    ]


@app.delete("/developer/resumes/{resume_id}", tags=["developer"])
async def developer_delete_resume(
    resume_id: str,
    req: DeveloperDeleteRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_developer)
):
    resume = db.get(RawResume, resume_id)
    if not resume:
        raise HTTPException(status_code=404, detail="Resume record not found")
    
    log_entry = DeveloperActionLog(
        developer_id=current_user.id,
        action="DELETE_RESUME",
        target_id=0, # id is int, student_id is str. Log target_id as 0 or dummy.
        target_name=resume.file_name,
        reason=req.reason,
        timestamp=datetime.utcnow()
    )
    db.add(log_entry)
    db.delete(resume)
    db.commit()
    return {"status": "success", "message": f"Resume {resume_id} deleted."}


@app.post("/developer/bulk-delete-resumes", tags=["developer"])
async def bulk_delete_resumes(
    req: BulkDeleteResumesRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_developer)
):
    resumes = db.query(RawResume).filter(RawResume.student_id.in_(req.ids)).all()
    if not resumes:
        return {"status": "success", "message": "No resumes found to delete."}

    for resume in resumes:
        log_entry = DeveloperActionLog(
            developer_id=current_user.id,
            action="BULK_DELETE_RESUME",
            target_id=0,
            target_name=resume.file_name,
            reason=req.reason,
            timestamp=datetime.utcnow()
        )
        db.add(log_entry)
        db.delete(resume)
    
    db.commit()
    return {"status": "success", "message": f"Deleted {len(resumes)} resume records."}


@app.post("/developer/reset-database", tags=["developer"])
async def reset_database(
    req: DeveloperDeleteRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_developer)
):
    from core.database import Base, engine
    from sqlalchemy import text
    import shutil

    # Log the catastrophic action
    log_entry = DeveloperActionLog(
        developer_id=current_user.id,
        action="RESET_DATABASE",
        target_id=0,
        target_name="Entire Database",
        reason=req.reason,
        timestamp=datetime.utcnow()
    )
    db.add(log_entry)
    db.commit() # Commit log first so it survives (if possible)
    
    try:
        if engine.name == 'sqlite':
            db.execute(text("PRAGMA foreign_keys = OFF;"))
        
        # Clear all tables EXCEPT users (to keep the developer logged in)
        tables = Base.metadata.sorted_tables
        for table in tables:
            if table.name == "users":
                continue
            db.execute(table.delete())
        
        if engine.name == 'sqlite':
            db.execute(text("PRAGMA foreign_keys = ON;"))
            
        # Clear ChromaDB too
        try:
            kb.collection.delete(where={}) # Clear all from vector DB
        except:
            pass

        # Clear physical uploads
        upload_dir = "./uploads"
        if os.path.exists(upload_dir):
            for filename in os.listdir(upload_dir):
                file_path = os.path.join(upload_dir, filename)
                try:
                    if os.path.isfile(file_path): os.unlink(file_path)
                    elif os.path.isdir(file_path): shutil.rmtree(file_path)
                except: pass

        db.commit()
        return {"status": "success", "message": "Database and storage reset successfully. Users preserved."}
    except Exception as e:
        db.rollback()
        raise HTTPException(status_code=500, detail=f"Reset failed: {str(e)}")


@app.put("/developer/students/{student_id}", tags=["developer"])
async def developer_edit_student(
    student_id: int,
    req: DeveloperEditRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_developer)
):
    student = db.get(Student, student_id)
    if not student:
        raise HTTPException(status_code=404, detail="Student record not found")
    
    before_state = {
        "name": student.name, "email": student.email, "phone": student.phone,
        "branch": student.branch, "batch_year": student.batch_year,
        "current_cgpa": student.current_cgpa, "education": student.education
    }
    
    # Apply updates
    update_data = req.dict(exclude_unset=True, exclude={"reason", "skills_json", "projects"})
    for key, value in update_data.items():
        setattr(student, key, value)
    
    # Special handling for skills
    if req.skills_json is not None:
        db.query(Skill).filter(Skill.student_id == student_id).delete()
        for sk in req.skills_json:
            db.add(Skill(
                student_id=student.id,
                name=sk.get("skill") or sk.get("name", ""),
                category=sk.get("category", "Other"),
                confidence_score=sk.get("confidence_score", 1.0)
            ))

    # Special handling for projects
    if req.projects is not None:
        db.query(Project).filter(Project.student_id == student_id).delete()
        for p in req.projects:
            db.add(Project(
                student_id=student.id,
                title=p.get("title", "Project"),
                description=p.get("description", ""),
                tools=p.get("tools", [])
            ))

    db.flush()
    db.refresh(student)
    
    # Sync to Search KB (so recruiter results stay in sync)
    kb_input = _serialize_student_detail(student, db)
    asyncio.create_task(asyncio.to_thread(kb.upsert_to_kb, kb_input))

    after_state = _serialize_student_detail(student, db)
    
    # Log the edit
    log_entry = DeveloperActionLog(
        developer_id=current_user.id,
        action="UPDATE_STUDENT",
        target_id=student_id,
        target_name=student.name,
        reason=req.reason,
        details={"before": before_state, "after": after_state},
        timestamp=datetime.utcnow()
    )
    db.add(log_entry)
    db.commit()
    
    return {"status": "success", "message": f"Student {student_id} updated and KB synced.", "log_id": log_entry.id}


@app.get("/developer/logs", tags=["developer"])
async def get_developer_logs(
    db: Session = Depends(get_db),
    current_user: User = Depends(require_developer)
):
    logs = db.query(DeveloperActionLog).order_by(DeveloperActionLog.timestamp.desc()).limit(100).all()
    return [
        {
            "id": l.id,
            "developer": l.developer.username if l.developer else "Unknown",
            "action": l.action,
            "target_id": l.target_id,
            "target_name": l.target_name,
            "reason": l.reason,
            "details": l.details,
            "timestamp": str(l.timestamp)
        }
        for l in logs
    ]

# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------

@app.get("/health", tags=["monitoring"])
def health():
    return {
        "status": "healthy",
        "version": "2.0.0",
        "celery": _USE_CELERY,
    }


if __name__ == "__main__":
    import uvicorn
    workers = int(os.environ.get("UVICORN_WORKERS", 1))
    if os.environ.get("DEV_MODE", "false").lower() == "true":
        # Dev reload must run in-process (reload + workers are mutually exclusive)
        uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
    elif workers > 1:
        # Multi-worker mode: each worker re-loads all ML models (~2GB each)
        uvicorn.run("main:app", host="0.0.0.0", port=8000, workers=workers)
    else:
        # Single-process mode: models load once here, no child processes to die
        uvicorn.run(app, host="0.0.0.0", port=8000)
