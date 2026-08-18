"""
Matching Engine — Step 7
Updated scoring model adds DomainRelevance (10%) and rebalances weights.

New weights:
  FinalScore = 0.25 SkillMatch
             + 0.20 SkillConfidence
             + 0.20 ProjectSimilarity
             + 0.15 GitHubActivity
             + 0.10 Internship
             + 0.10 DomainRelevance
"""
import os
import json
import logging
import numpy as np
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from core.resources import Resources

logger = logging.getLogger("matching")

# ---------------------------------------------------------------------------
# Domain keyword taxonomy for DomainRelevance scoring (Step 7)
# ---------------------------------------------------------------------------
DOMAIN_TAXONOMY = {
    "ai_ml": [
        "machine learning", "deep learning", "nlp", "computer vision",
        "tensorflow", "pytorch", "huggingface", "bert", "llm", "rag",
        "scikit-learn", "keras", "xgboost", "data science",
    ],
    "web_dev": [
        "react", "angular", "vue", "nextjs", "nodejs", "django", "flask",
        "fastapi", "spring", "html", "css", "typescript", "javascript",
    ],
    "cloud_devops": [
        "aws", "azure", "gcp", "docker", "kubernetes", "terraform",
        "jenkins", "ci/cd", "devops", "linux", "bash",
    ],
    "data_engineering": [
        "spark", "hadoop", "kafka", "airflow", "sql", "postgresql",
        "mongodb", "data pipeline", "etl", "bigquery",
    ],
    "cybersecurity": [
        "penetration testing", "network security", "firewall", "siem",
        "encryption", "vulnerability", "ethical hacking",
    ],
    "mobile": [
        "android", "ios", "flutter", "react native", "swift", "kotlin",
    ],
}


class MatchingEngine:

    def __init__(self, api_key: str = None, embeddings=None):
        self.api_key = api_key or os.environ.get("GROQ_API_KEY")
        self._llm = None   # Lazy-loaded — only needed for JD matching, not baseline scoring
        self.embeddings = embeddings or Resources.get_embeddings()

        # Step 7: Updated weights
        self.weights = {
            "skill_match":       0.25,
            "skill_confidence":  0.20,
            "project_relevance": 0.20,
            "github_activity":   0.15,
            "internship_exp":    0.10,
            "domain_relevance":  0.10,   # NEW
        }

    def _get_llm(self):
        """Lazy-load Groq LLM only when needed for JD parsing."""
        if self._llm is None:
            if not self.api_key:
                raise ValueError("GROQ_API_KEY not set — cannot use LLM features.")
            self._llm = ChatGroq(
                model_name="llama-3.3-70b-versatile",
                temperature=0.1,
                api_key=self.api_key,
            )
        return self._llm

    # ------------------------------------------------------------------
    # JD Parsing
    # ------------------------------------------------------------------

    def parse_job_description(self, jd_text: str) -> dict:
        prompt = PromptTemplate.from_template("""
Extract from this Job Description. Return ONLY valid JSON.

JD: {jd_text}

Output:
{{
    "job_role": "Title",
    "required_skills": ["Skill1"],
    "preferred_skills": ["Skill2"],
    "domain": "ai_ml|web_dev|cloud_devops|data_engineering|cybersecurity|mobile|general"
}}
""")
        try:
            chain = prompt | self._get_llm()
            response = chain.invoke({"jd_text": jd_text[:4000]})
            content = response.content.strip()
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0]
            return json.loads(content)
        except Exception:
            return {"job_role": "Unknown", "required_skills": [], "preferred_skills": [], "domain": "general"}

    # ------------------------------------------------------------------
    # Step 7: Full JD match scoring
    # ------------------------------------------------------------------

    def calculate_final_score(self, student_profile: dict, jd_requirements: dict) -> dict:
        required_skills = [s.lower() for s in jd_requirements.get("required_skills", [])]
        # Safety: Ensure student_profile items are dicts
        student_skills_obj = student_profile.get("skills_json") or []
        github_data = student_profile.get("github_data") or {}
        if isinstance(github_data, str):
            try: github_data = json.loads(github_data)
            except: github_data = {}
        
        student_skill_names = [
            (s.get("skill") or s.get("name", "")).lower()
            for s in student_skills_obj if isinstance(s, dict)
        ]

        # 1. Skill Match (25%)
        matched_required = [s for s in required_skills if s in student_skill_names]
        skill_match_score = (
            (len(matched_required) / len(required_skills)) * 100
            if required_skills else 100
        )

        # 2. Skill Confidence (20%)
        matched_confs = [
            s_obj.get("confidence_score", s_obj.get("confidence", 0))
            for s_obj in student_skills_obj
            if (s_obj.get("skill") or s_obj.get("name", "")).lower() in required_skills
        ]
        skill_confidence_score = (
            (sum(matched_confs) / len(matched_confs)) * 100
            if matched_confs else 0
        )

        # 3. Project Relevance (20%) — cosine similarity
        project_texts = [
            f"{p.get('title', '')}: {p.get('description', '')}"
            for p in student_profile.get("projects", [])
        ]
        jd_text = jd_requirements.get("description", "")
        if project_texts and jd_text:
            try:
                jd_emb   = self.embeddings.embed_query(jd_text[:2000])
                proj_embs = self.embeddings.embed_documents([t[:500] for t in project_texts])
                sims = [self._cosine_similarity(jd_emb, pe) for pe in proj_embs]
                project_score = max(sims) * 100 if sims else 0
            except Exception:
                project_score = 0
        else:
            project_score = 0

        # 4. GitHub Activity (15%)
        github_score = self._calc_github_score(student_profile, required_skills)

        # 5. Internship Experience (10%)
        intern_score = self._calc_internship_score(
            student_profile.get("internships", []),
            jd_requirements.get("job_role", "")
        )

        # 6. Domain Relevance (10%) — NEW
        domain_score = self._calc_domain_relevance(student_skill_names, jd_requirements.get("domain", "general"))

        final_score = (
            self.weights["skill_match"]       * skill_match_score +
            self.weights["skill_confidence"]  * skill_confidence_score +
            self.weights["project_relevance"] * project_score +
            self.weights["github_activity"]   * github_score +
            self.weights["internship_exp"]    * intern_score +
            self.weights["domain_relevance"]  * domain_score
        )

        return {
            "final_score": round(min(final_score, 100.0), 1),
            "breakdown": {
                "skill_match":       round(skill_match_score, 1),
                "skill_confidence":  round(skill_confidence_score, 1),
                "project_relevance": round(project_score, 1),
                "github_activity":   round(github_score, 1),
                "internship_exp":    round(intern_score, 1),
                "domain_relevance":  round(domain_score, 1),
            },
        }

    # ------------------------------------------------------------------
    # Baseline scoring (no JD)
    # ------------------------------------------------------------------

    def calculate_baseline_scores(self, student_profile: dict) -> dict:
        # 1. Achievement Score (New Weightage)
        resume_text = student_profile.get("raw_text", "")
        achievement_keywords = [
            "winner", "runner", "rank", "hackathon", "gold medalist", "topper", 
            "dean's list", "scholarship", "olympiad", "kickstart", "codechef", "leetcode",
            "position", "merit", "certified", "award", "prize", "first place", "second place"
        ]
        text_lower = resume_text.lower()
        keyword_count = sum(1 for kw in achievement_keywords if kw in text_lower)
        
        # Explicit achievements list from parser
        explicit_achievements = student_profile.get("achievements") or []
        if not isinstance(explicit_achievements, list): explicit_achievements = []
        
        # Scoring: 15 points per keyword match + 20 points per explicit achievement
        achievement_score = (keyword_count * 10) + (len(explicit_achievements) * 20)
        achievement_score = min(achievement_score, 100) 

        # 2. ATS Score
        all_skills = student_profile.get("skills_json", []) or []
        skills = [s for s in all_skills if isinstance(s, dict)]
        avg_conf = (
            np.mean([s.get("confidence_score", s.get("confidence", 0)) for s in skills]) * 100
            if skills else 0
        )
        completeness = min((len(resume_text.split()) / 300) * 100, 100)
        
        # New ATS weightage: 50% Skill Conf, 20% Completeness, 30% Achievements
        ats_score = (0.5 * avg_conf) + (0.2 * completeness) + (0.3 * achievement_score)

        # 3. Git Score
        github_data = student_profile.get("github_data") or {}
        if isinstance(github_data, str):
            try: github_data = json.loads(github_data)
            except: github_data = {}
        
        if not isinstance(github_data, dict): github_data = {}
            
        repo_count  = github_data.get("repo_count", 0)
        stars       = github_data.get("total_stars", 0)
        activity    = github_data.get("commit_count_approx", 0)
        
        git_score   = (repo_count * 5) + (stars * 10) + (activity * 2)
        # Give a small baseline of 20 if link is present but data is empty (rate limit/private)
        if git_score == 0 and student_profile.get("github_link"):
            git_score = 20
        git_score = min(git_score, 100)

        # 4. LinkedIn Score
        li_data = student_profile.get("linkedin_data") or {}
        if isinstance(li_data, str):
            try: li_data = json.loads(li_data)
            except: li_data = {}
        
        if not isinstance(li_data, dict): li_data = {}
            
        experience_count = len(li_data.get("experience", [])) if isinstance(li_data.get("experience"), list) else 0
        li_skills_count  = len(li_data.get("skills", [])) if isinstance(li_data.get("skills"), list) else 0
        li_score         = (experience_count * 30) + (li_skills_count * 5)
        # Baseline for LinkedIn if link present
        if li_score == 0 and student_profile.get("linkedin_link"):
            li_score = 30 # LinkedIn presence is highly valued
        li_score = min(li_score, 100)

        # 5. Domain score (general baseline without JD)
        skill_names = []
        for s in skills:
            if not isinstance(s, dict): continue
            name = s.get("skill") or s.get("name") or ""
            if isinstance(name, dict): 
                name = name.get("name") or name.get("skill") or ""
            if isinstance(name, str) and name:
                skill_names.append(name.lower())
        
        domain_score = 0
        try:
            domain_score = self._calc_domain_relevance(skill_names, "general")
        except Exception as e:
            logger.error(f"Domain relevance failed: {e}")
            domain_score = 0

        # Total readiness
        total_score = (0.40 * ats_score) + (0.30 * git_score) + (0.20 * li_score) + (0.10 * domain_score)

        return {
            "ats_score":    round(float(ats_score), 1),
            "git_score":    round(float(git_score), 1),
            "li_score":     round(float(li_score), 1),
            "domain_score": round(float(domain_score), 1),
            "total_score":  round(float(min(total_score, 100.0)), 1),
            "scores_breakdown": {
                "achievement_score": round(float(achievement_score), 1),
                "git_score": round(float(git_score), 1),
                "li_score": round(float(li_score), 1),
                "skill_confidence": round(float(avg_conf), 1),
                "completeness": round(float(completeness), 1)
            }
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _calc_github_score(self, student_profile: dict, required_skills: list) -> float:
        github_data = student_profile.get("github_data") or {}
        repo_count  = github_data.get("repo_count", 0)
        norm_repos  = min(repo_count / 15, 1.0) * 100   # 15 repos = 100%

        lang_match  = 0
        if github_data.get("languages") and required_skills:
            gh_langs   = [l.lower() for l in github_data["languages"].keys()]
            matched    = [l for l in gh_langs if l in required_skills]
            lang_match = (len(matched) / len(required_skills)) * 100

        activity = min(github_data.get("commit_count_approx", 0) / 50, 1.0) * 100  # 50 commits = 100%

        return (0.35 * norm_repos) + (0.40 * lang_match) + (0.25 * activity)

    def _calc_internship_score(self, internships: list, job_role: str) -> float:
        n = len(internships)
        if n == 0:
            score = 0
        elif n == 1:
            score = 50
        else:
            score = 100

        # Domain match bonus
        if job_role:
            role_l = job_role.lower()
            if any(role_l in (i.get("role", "").lower()) for i in internships if isinstance(i, dict)):
                score = min(score + 20, 100)
        return float(score)

    def _calc_domain_relevance(self, student_skill_names: list, jd_domain: str) -> float:
        """
        Step 7: DomainRelevance score.
        Measures how deeply the student's skills align with the job's domain.
        """
        if jd_domain == "general" or jd_domain not in DOMAIN_TAXONOMY:
            # When domain is unknown, give a moderate score if student has breadth
            return min(len(set(student_skill_names)) * 3, 60)

        domain_keywords = DOMAIN_TAXONOMY[jd_domain]
        matched = sum(1 for kw in domain_keywords if kw in student_skill_names)
        return min((matched / max(len(domain_keywords), 1)) * 100 * 3, 100)  # Scale aggressively

    def _cosine_similarity(self, a, b):
        a = np.array(a)
        b = np.array(b)
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(np.dot(a, b) / (norm_a * norm_b))
