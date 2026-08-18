"""
Production-Grade Database Layer — Step 1
Supports PostgreSQL (primary) with SQLite fallback for local development.
All tables are fully indexed. New tables added: skills, github_activity,
candidate_scores, interviews, offers, candidate_pipeline, recruiter_notes.
"""
from sqlalchemy import (
    Column, Integer, String, Float, ForeignKey, Text, JSON,
    DateTime, Boolean, Enum, Index, UniqueConstraint, event
)
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import relationship, sessionmaker
from sqlalchemy.pool import QueuePool
import datetime
import enum
import os

Base = declarative_base()

# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class PipelineStage(str, enum.Enum):
    APPLIED = "Applied"
    SHORTLISTED = "Shortlisted"
    INTERVIEW_SCHEDULED = "Interview Scheduled"
    INTERVIEW_COMPLETED = "Interview Completed"
    OFFER_MADE = "Offer Made"
    REJECTED = "Rejected"


class UserRole(str, enum.Enum):
    ADMIN = "admin"
    INSTITUTION = "institution"
    RECRUITER = "recruiter"
    DEVELOPER = "developer"


# ---------------------------------------------------------------------------
# Core Models
# ---------------------------------------------------------------------------

class Student(Base):
    __tablename__ = "students"

    id             = Column(Integer, primary_key=True, index=True)
    name           = Column(String(255), index=True)
    email          = Column(String(255), unique=True, nullable=False, index=True)
    phone          = Column(String(50))
    tenth_percent  = Column(Float)
    twelfth_percent = Column(Float)
    current_cgpa   = Column(Float)
    gpa            = Column(Float) # Keep for compatibility
    branch         = Column(String(100), index=True) # e.g. CSE, ECE
    batch_year     = Column(Integer, index=True) # e.g. 2025
    active_backlogs = Column(Integer, default=0)
    education      = Column(String(500))
    summary        = Column(Text)
    raw_text       = Column(Text)
    resume_filename = Column(String(255)) # Name of file in uploads directory
    achievements   = Column(JSON)        # NEW: List of honors, awards, etc.

    # Phase 3: Enrichment
    github_link    = Column(String(500))
    linkedin_link  = Column(String(500))
    github_data    = Column(JSON)   # Full GitHub API response
    linkedin_data  = Column(JSON)   # LinkedIn data (when available)
    skill_evidence = Column(JSON)   # skill → source mapping

    # Phase 9: Scoring
    ats_score      = Column(Float, default=0.0)
    git_score      = Column(Float, default=0.0)
    linkedin_score = Column(Float, default=0.0)
    domain_score   = Column(Float, default=0.0)   # NEW: domain relevance
    total_score    = Column(Float, default=0.0, index=True)
    scores_breakdown = Column(JSON)

    created_at     = Column(DateTime, default=datetime.datetime.utcnow, index=True)
    updated_at     = Column(DateTime, default=datetime.datetime.utcnow, onupdate=datetime.datetime.utcnow)

    # Relationships
    skills         = relationship("Skill",      back_populates="student", cascade="all, delete-orphan")
    projects       = relationship("Project",    back_populates="student", cascade="all, delete-orphan")
    internships    = relationship("Internship", back_populates="student", cascade="all, delete-orphan")
    github_activity = relationship("GitHubActivity", back_populates="student", uselist=False, cascade="all, delete-orphan")
    candidate_scores = relationship("CandidateScore",  back_populates="student", cascade="all, delete-orphan")
    pipeline_stages  = relationship("CandidatePipeline", back_populates="student", cascade="all, delete-orphan")

    # Legacy alias — keeps existing serialization working
    @property
    def skills_json(self):
        return [{"skill": s.name, "category": s.category, "confidence_score": s.confidence_score,
                 "sources": s.sources} for s in self.skills]

    @skills_json.setter
    def skills_json(self, value):
        """Accepts the old list-of-dicts format and upserts Skill rows."""
        if value is None:
            return
        # Caller must flush that skills are cleared before calling this
        for item in value:
            name = item.get("skill") or item.get("name", "")
            self.skills.append(Skill(
                name=name,
                category=item.get("category", "Other"),
                confidence_score=item.get("confidence_score", item.get("confidence", 0.5)),
                sources=item.get("sources", ["resume"]),
                resume_mentions=item.get("resume_mentions", 1),
                project_mentions=item.get("project_mentions", 0),
                github_repo_usage=item.get("github_repo_usage", 0),
                linkedin_mentions=item.get("linkedin_mentions", 0),
            ))


class Skill(Base):
    """Normalised skills table — one row per (student, skill) pair."""
    __tablename__ = "skills"
    __table_args__ = (
        UniqueConstraint("student_id", "name", name="uq_student_skill"),
        Index("ix_skills_name", "name"),
        Index("ix_skills_confidence", "confidence_score"),
    )

    id                = Column(Integer, primary_key=True)
    student_id        = Column(Integer, ForeignKey("students.id", ondelete="CASCADE"), nullable=False, index=True)
    name              = Column(String(255), nullable=False)
    category          = Column(String(100), index=True)
    confidence_score  = Column(Float, default=0.5)
    sources           = Column(JSON)   # ["resume", "project", "github"]
    resume_mentions   = Column(Integer, default=0)
    project_mentions  = Column(Integer, default=0)
    github_repo_usage = Column(Integer, default=0)
    linkedin_mentions = Column(Integer, default=0)

    student = relationship("Student", back_populates="skills")


class Project(Base):
    __tablename__ = "projects"

    id          = Column(Integer, primary_key=True)
    student_id  = Column(Integer, ForeignKey("students.id", ondelete="CASCADE"), nullable=False, index=True)
    title       = Column(String(255))
    description = Column(Text)
    tools       = Column(JSON)
    github_repo = Column(String(255))

    student = relationship("Student", back_populates="projects")


class Internship(Base):
    __tablename__ = "internships"

    id          = Column(Integer, primary_key=True)
    student_id  = Column(Integer, ForeignKey("students.id", ondelete="CASCADE"), nullable=False, index=True)
    company     = Column(String(255))
    role        = Column(String(255), index=True)
    description = Column(Text)
    duration    = Column(String(100))

    student = relationship("Student", back_populates="internships")


class GitHubActivity(Base):
    """Denormalised GitHub stats for fast scoring queries."""
    __tablename__ = "github_activity"

    id                   = Column(Integer, primary_key=True)
    student_id           = Column(Integer, ForeignKey("students.id", ondelete="CASCADE"), unique=True, nullable=False, index=True)
    username             = Column(String(255))
    repo_count           = Column(Integer, default=0)
    total_stars          = Column(Integer, default=0)
    commit_count_approx  = Column(Integer, default=0)
    followers            = Column(Integer, default=0)
    languages            = Column(JSON)   # {"Python": 12, "JavaScript": 5}
    repositories         = Column(JSON)   # list of repo summary dicts
    fetched_at           = Column(DateTime, default=datetime.datetime.utcnow)

    student = relationship("Student", back_populates="github_activity")


# ---------------------------------------------------------------------------
# Job & Scoring Models
# ---------------------------------------------------------------------------

class JobDescription(Base):
    __tablename__ = "job_descriptions"

    id              = Column(Integer, primary_key=True)
    title           = Column(String(255), index=True)
    company         = Column(String(255))
    description     = Column(Text)
    required_skills = Column(JSON)
    preferred_skills = Column(JSON)
    domain          = Column(String(100), index=True)   # NEW: for domain relevance scoring
    created_at      = Column(DateTime, default=datetime.datetime.utcnow)
    recruiter_id    = Column(Integer, ForeignKey("users.id"), nullable=True)

    scores    = relationship("CandidateScore", back_populates="job_description")
    shortlists = relationship("Shortlist",     back_populates="job_description")
    pipeline_stages = relationship("CandidatePipeline", back_populates="job_description")


class CandidateScore(Base):
    """Stores the full scoring breakdown for a (student, JD) pair."""
    __tablename__ = "candidate_scores"
    __table_args__ = (
        UniqueConstraint("student_id", "jd_id", name="uq_candidate_jd_score"),
        Index("ix_candidate_scores_final", "final_score"),
    )

    id                  = Column(Integer, primary_key=True)
    student_id          = Column(Integer, ForeignKey("students.id",       ondelete="CASCADE"), nullable=False, index=True)
    jd_id               = Column(Integer, ForeignKey("job_descriptions.id", ondelete="CASCADE"), nullable=False, index=True)
    final_score         = Column(Float, default=0.0)
    skill_match         = Column(Float, default=0.0)
    skill_confidence    = Column(Float, default=0.0)
    project_similarity  = Column(Float, default=0.0)
    github_activity     = Column(Float, default=0.0)
    internship_exp      = Column(Float, default=0.0)
    domain_relevance    = Column(Float, default=0.0)   # NEW — Step 7
    scored_at           = Column(DateTime, default=datetime.datetime.utcnow)

    student         = relationship("Student",        back_populates="candidate_scores")
    job_description = relationship("JobDescription", back_populates="scores")


# ---------------------------------------------------------------------------
# ATS Workflow Models — Step 10
# ---------------------------------------------------------------------------

class CandidatePipeline(Base):
    """Tracks a candidate's stage in the ATS hiring workflow."""
    __tablename__ = "candidate_pipeline"
    __table_args__ = (
        Index("ix_pipeline_stage", "stage"),
        Index("ix_pipeline_jd", "jd_id"),
    )

    id           = Column(Integer, primary_key=True)
    student_id   = Column(Integer, ForeignKey("students.id",        ondelete="CASCADE"), nullable=False, index=True)
    jd_id        = Column(Integer, ForeignKey("job_descriptions.id", ondelete="CASCADE"), nullable=False, index=True)
    stage        = Column(Enum(PipelineStage), default=PipelineStage.APPLIED, nullable=False)
    recruiter_id = Column(Integer, ForeignKey("users.id"), nullable=True)
    updated_at   = Column(DateTime, default=datetime.datetime.utcnow, onupdate=datetime.datetime.utcnow)
    created_at   = Column(DateTime, default=datetime.datetime.utcnow)

    student         = relationship("Student",        back_populates="pipeline_stages")
    job_description = relationship("JobDescription", back_populates="pipeline_stages")
    interviews      = relationship("Interview",      back_populates="pipeline", cascade="all, delete-orphan")
    notes           = relationship("RecruiterNote",  back_populates="pipeline", cascade="all, delete-orphan")
    offer           = relationship("Offer",          back_populates="pipeline", uselist=False, cascade="all, delete-orphan")


class Interview(Base):
    __tablename__ = "interviews"

    id              = Column(Integer, primary_key=True)
    pipeline_id     = Column(Integer, ForeignKey("candidate_pipeline.id", ondelete="CASCADE"), nullable=False, index=True)
    scheduled_at    = Column(DateTime, nullable=False)
    format          = Column(String(100))   # "Video", "In-person", "Phone"
    interviewer     = Column(String(255))
    feedback        = Column(Text)
    rating          = Column(Float)          # 1-5
    completed       = Column(Boolean, default=False)
    created_at      = Column(DateTime, default=datetime.datetime.utcnow)

    pipeline = relationship("CandidatePipeline", back_populates="interviews")


class RecruiterNote(Base):
    __tablename__ = "recruiter_notes"

    id          = Column(Integer, primary_key=True)
    pipeline_id = Column(Integer, ForeignKey("candidate_pipeline.id", ondelete="CASCADE"), nullable=False, index=True)
    note        = Column(Text, nullable=False)
    author_id   = Column(Integer, ForeignKey("users.id"), nullable=True)
    created_at  = Column(DateTime, default=datetime.datetime.utcnow)

    pipeline = relationship("CandidatePipeline", back_populates="notes")


class Offer(Base):
    __tablename__ = "offers"

    id           = Column(Integer, primary_key=True)
    pipeline_id  = Column(Integer, ForeignKey("candidate_pipeline.id", ondelete="CASCADE"), unique=True, nullable=False, index=True)
    package_lpa  = Column(Float)   # CTC in LPA
    role_title   = Column(String(255))
    start_date   = Column(DateTime)
    status       = Column(String(50), default="pending")   # "pending","accepted","rejected"
    created_at   = Column(DateTime, default=datetime.datetime.utcnow)

    pipeline = relationship("CandidatePipeline", back_populates="offer")


class Shortlist(Base):
    __tablename__ = "shortlists"

    id           = Column(Integer, primary_key=True)
    recruiter_id = Column(Integer, ForeignKey("users.id"), nullable=True)
    jd_id        = Column(Integer, ForeignKey("job_descriptions.id", ondelete="CASCADE"), nullable=True, index=True)
    student_id   = Column(Integer, ForeignKey("students.id",         ondelete="CASCADE"), nullable=False, index=True)
    job_title    = Column(String(255))
    created_at   = Column(DateTime, default=datetime.datetime.utcnow)

    student         = relationship("Student")
    job_description = relationship("JobDescription", back_populates="shortlists")


class EmailLog(Base):
    __tablename__ = "email_logs"
    id           = Column(Integer, primary_key=True)
    student_id   = Column(Integer, ForeignKey("students.id", ondelete="CASCADE"), nullable=False, index=True)
    recruiter_id = Column(Integer, ForeignKey("users.id"), nullable=True)
    subject      = Column(String(255))
    body         = Column(Text)
    status       = Column(String(50), default="sent")
    created_at   = Column(DateTime, default=datetime.datetime.utcnow)

    student = relationship("Student")


# ---------------------------------------------------------------------------
# Auth Models — Step 11
# ---------------------------------------------------------------------------

class User(Base):
    __tablename__ = "users"

    id            = Column(Integer, primary_key=True)
    username      = Column(String(100), unique=True, nullable=False, index=True)
    email         = Column(String(255), unique=True, nullable=False, index=True)
    hashed_password = Column(String(255), nullable=False)
    role          = Column(Enum(UserRole), default=UserRole.RECRUITER, nullable=False, index=True)
    institution   = Column(String(255))   # For institution users
    is_active     = Column(Boolean, default=True)
    created_at    = Column(DateTime, default=datetime.datetime.utcnow)


class DeveloperActionLog(Base):
    """Logs for developer auditing (deletions and manual edits)."""
    __tablename__ = "developer_action_logs"

    id           = Column(Integer, primary_key=True)
    developer_id = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    action       = Column(String(50))   # "DELETE_STUDENT", "UPDATE_STUDENT"
    target_id    = Column(Integer)      # ID of the student
    target_name  = Column(String(255))
    reason       = Column(Text)         # REQUIRED field for developers
    details      = Column(JSON)         # Before/After diffs
    timestamp    = Column(DateTime, default=datetime.datetime.utcnow, index=True)

    developer = relationship("User")


# ---------------------------------------------------------------------------
# Pipeline / Ingestion Models
# ---------------------------------------------------------------------------

class RawResume(Base):
    __tablename__ = "raw_resumes"

    student_id       = Column(String(100), primary_key=True, index=True)
    file_name        = Column(String(255))
    file_type        = Column(String(50))
    source           = Column(String(255))
    storage_path     = Column(String(500))   # NEW: S3/MinIO path
    resume_text      = Column(Text)
    file_size        = Column(Integer)
    batch_year       = Column(Integer, index=True) # Manual override from upload
    branch           = Column(String(100), index=True) # Manual override
    status           = Column(String(50), default="ingested", index=True)
    error_message    = Column(Text, nullable=True)
    upload_timestamp = Column(DateTime, default=datetime.datetime.utcnow, index=True)
    task_id          = Column(String(255))   # Celery task ID for tracking


class PipelineMetric(Base):
    __tablename__ = "pipeline_metrics"
    __table_args__ = (
        Index("ix_metrics_phase_ts", "phase", "timestamp"),
    )

    id                = Column(Integer, primary_key=True)
    phase             = Column(String(100), index=True)
    processed_records = Column(Integer)
    average_time_ms   = Column(Float)
    failure_count     = Column(Integer, default=0)
    timestamp         = Column(DateTime, default=datetime.datetime.utcnow)


class PipelineLog(Base):
    __tablename__ = "pipeline_logs"
    __table_args__ = (
        Index("ix_logs_student_phase", "student_id", "phase"),
    )

    id            = Column(Integer, primary_key=True)
    student_id    = Column(String(100), index=True)
    phase         = Column(String(100))
    status        = Column(String(50))   # "success", "failed", "retrying"
    error_message = Column(Text, nullable=True)
    retry_count   = Column(Integer, default=0)
    duration_ms   = Column(Float, default=0.0)
    timestamp     = Column(DateTime, default=datetime.datetime.utcnow)


# ---------------------------------------------------------------------------
# Database Setup
# ---------------------------------------------------------------------------

def _build_engine():
    """
    Build SQLAlchemy engine.
    Prefers DATABASE_URL env var (PostgreSQL).
    Falls back to SQLite for local development.
    """
    url = os.environ.get("DATABASE_URL")
    if not url:
        url = "sqlite:///./talent_intelligence.db"
        print("[WARNING] DATABASE_URL not set — using SQLite (dev mode). Set DATABASE_URL for production PostgreSQL.")

    if url.startswith("postgresql"):
        from sqlalchemy import create_engine
        return create_engine(
            url,
            poolclass=QueuePool,
            pool_size=20,
            max_overflow=40,
            pool_pre_ping=True,   # Detect stale connections
            pool_recycle=3600,
            echo=os.environ.get("SQL_ECHO", "false").lower() == "true",
        )
    else:
        from sqlalchemy import create_engine
        return create_engine(url, connect_args={"check_same_thread": False})


engine = _build_engine()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def init_db():
    """Create all tables and indexes."""
    Base.metadata.create_all(bind=engine)
    print("Database initialized.")


def get_db():
    """FastAPI dependency for getting a DB session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
