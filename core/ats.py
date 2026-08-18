"""
ATS Workflow Engine — Step 10
Manages the full candidate lifecycle:
  Applied → Shortlisted → Interview Scheduled → Interview Completed → Offer Made → Rejected
"""
import logging
from datetime import datetime
from sqlalchemy.orm import Session

from core.database import (
    CandidatePipeline, Interview, RecruiterNote, Offer,
    Student, JobDescription, PipelineStage,
)

logger = logging.getLogger("ats")


class ATSEngine:

    # ------------------------------------------------------------------
    # Pipeline stage management
    # ------------------------------------------------------------------

    def apply(self, student_id: int, jd_id: int, recruiter_id: int, db: Session) -> CandidatePipeline:
        """Move a candidate to 'Applied' stage."""
        existing = db.query(CandidatePipeline).filter(
            CandidatePipeline.student_id == student_id,
            CandidatePipeline.jd_id     == jd_id,
        ).first()

        if existing:
            return existing  # Idempotent

        pipeline = CandidatePipeline(
            student_id   = student_id,
            jd_id        = jd_id,
            recruiter_id = recruiter_id,
            stage        = PipelineStage.APPLIED,
        )
        db.add(pipeline)
        db.commit()
        db.refresh(pipeline)
        logger.info(f"[ATS] Student {student_id} applied to JD {jd_id}")
        return pipeline

    def advance_stage(self, pipeline_id: int, new_stage: PipelineStage, db: Session) -> CandidatePipeline:
        """Move candidate to the next stage in the pipeline."""
        pipeline = db.get(CandidatePipeline, pipeline_id)
        if not pipeline:
            raise ValueError(f"Pipeline {pipeline_id} not found")

        pipeline.stage      = new_stage
        pipeline.updated_at = datetime.utcnow()
        db.commit()
        db.refresh(pipeline)
        logger.info(f"[ATS] Pipeline {pipeline_id} → {new_stage.value}")
        return pipeline

    def reject(self, pipeline_id: int, db: Session, reason: str = None) -> CandidatePipeline:
        pipeline = self.advance_stage(pipeline_id, PipelineStage.REJECTED, db)
        if reason:
            self.add_note(pipeline_id, reason, None, db)
        return pipeline

    # ------------------------------------------------------------------
    # Interviews
    # ------------------------------------------------------------------

    def schedule_interview(
        self,
        pipeline_id: int,
        scheduled_at: datetime,
        format: str,
        interviewer: str,
        db: Session,
    ) -> Interview:
        pipeline = db.get(CandidatePipeline, pipeline_id)
        if not pipeline:
            raise ValueError(f"Pipeline {pipeline_id} not found")

        interview = Interview(
            pipeline_id  = pipeline_id,
            scheduled_at = scheduled_at,
            format       = format,
            interviewer  = interviewer,
        )
        db.add(interview)

        # Auto-advance stage
        pipeline.stage      = PipelineStage.INTERVIEW_SCHEDULED
        pipeline.updated_at = datetime.utcnow()
        db.commit()
        db.refresh(interview)
        return interview

    def complete_interview(
        self,
        interview_id: int,
        feedback: str,
        rating: float,
        db: Session,
    ) -> Interview:
        interview = db.get(Interview, interview_id)
        if not interview:
            raise ValueError(f"Interview {interview_id} not found")

        interview.feedback  = feedback
        interview.rating    = rating
        interview.completed = True

        # Auto-advance pipeline stage
        pipeline = db.get(CandidatePipeline, interview.pipeline_id)
        if pipeline:
            pipeline.stage      = PipelineStage.INTERVIEW_COMPLETED
            pipeline.updated_at = datetime.utcnow()

        db.commit()
        db.refresh(interview)
        return interview

    # ------------------------------------------------------------------
    # Notes
    # ------------------------------------------------------------------

    def add_note(self, pipeline_id: int, note: str, author_id: int, db: Session) -> RecruiterNote:
        rec_note = RecruiterNote(
            pipeline_id = pipeline_id,
            note        = note,
            author_id   = author_id,
        )
        db.add(rec_note)
        db.commit()
        db.refresh(rec_note)
        return rec_note

    # ------------------------------------------------------------------
    # Offers
    # ------------------------------------------------------------------

    def make_offer(
        self,
        pipeline_id: int,
        package_lpa: float,
        role_title: str,
        start_date: datetime,
        db: Session,
    ) -> Offer:
        pipeline = db.get(CandidatePipeline, pipeline_id)
        if not pipeline:
            raise ValueError(f"Pipeline {pipeline_id} not found")

        # Check if offer already exists
        existing_offer = db.query(Offer).filter(Offer.pipeline_id == pipeline_id).first()
        if existing_offer:
            existing_offer.package_lpa = package_lpa
            existing_offer.role_title  = role_title
            existing_offer.start_date  = start_date
            existing_offer.status      = "pending"
            db.commit()
            db.refresh(existing_offer)
            return existing_offer

        offer = Offer(
            pipeline_id = pipeline_id,
            package_lpa = package_lpa,
            role_title  = role_title,
            start_date  = start_date,
            status      = "pending",
        )
        db.add(offer)
        pipeline.stage      = PipelineStage.OFFER_MADE
        pipeline.updated_at = datetime.utcnow()
        db.commit()
        db.refresh(offer)
        logger.info(f"[ATS] Offer made — pipeline {pipeline_id}, {package_lpa} LPA")
        return offer

    def respond_to_offer(self, offer_id: int, accepted: bool, db: Session) -> Offer:
        offer = db.get(Offer, offer_id)
        if not offer:
            raise ValueError(f"Offer {offer_id} not found")
        offer.status = "accepted" if accepted else "rejected"
        db.commit()
        db.refresh(offer)
        return offer

    # ------------------------------------------------------------------
    # Query helpers
    # ------------------------------------------------------------------

    def get_pipeline_for_jd(self, jd_id: int, stage: PipelineStage = None, db: Session = None) -> list:
        query = db.query(CandidatePipeline).filter(CandidatePipeline.jd_id == jd_id)
        if stage:
            query = query.filter(CandidatePipeline.stage == stage)
        return query.all()

    def get_candidate_history(self, student_id: int, db: Session) -> list:
        return db.query(CandidatePipeline).filter(
            CandidatePipeline.student_id == student_id
        ).all()

    def get_dashboard_stats(self, db: Session) -> dict:
        """Quick counts per pipeline stage."""
        from sqlalchemy import func
        rows = (
            db.query(CandidatePipeline.stage, func.count(CandidatePipeline.id))
            .group_by(CandidatePipeline.stage)
            .all()
        )
        stats = {stage.value: 0 for stage in PipelineStage}
        for stage, count in rows:
            stats[stage.value] = count

        total_offers   = db.query(Offer).count()
        accepted_offers = db.query(Offer).filter(Offer.status == "accepted").count()

        return {
            "stages":           stats,
            "total_offers":     total_offers,
            "accepted_offers":  accepted_offers,
            "offer_acceptance_rate": round(accepted_offers / total_offers * 100, 1) if total_offers else 0,
        }
