"""
Skill Evidence Analyzer — Step 6
Updated confidence formula:
  confidence = 0.40 * resume_mentions
             + 0.30 * project_usage
             + 0.20 * github_usage
             + 0.10 * linkedin_mentions

Evidence sources are stored per skill for full auditability.
"""
import re
import logging
from core.skill_graph import map_skill_to_category

logger = logging.getLogger("skill_analyzer")

NORMALIZATION_MAP = {
    "python":                    "Python",
    "js":                        "JavaScript",
    "javascript":                "JavaScript",
    "typescript":                "TypeScript",
    "reactjs":                   "React",
    "react.js":                  "React",
    "react native":              "React Native",
    "nodejs":                    "Node.js",
    "node.js":                   "Node.js",
    "ml":                        "Machine Learning",
    "machine learning":          "Machine Learning",
    "dl":                        "Deep Learning",
    "deep learning":             "Deep Learning",
    "ai":                        "Artificial Intelligence",
    "nlp":                       "NLP",
    "natural language processing": "NLP",
    "sql":                       "SQL",
    "postgresql":                "PostgreSQL",
    "mongodb":                   "MongoDB",
    "docker":                    "Docker",
    "k8s":                       "Kubernetes",
    "kubernetes":                "Kubernetes",
    "aws":                       "AWS",
    "gcp":                       "Google Cloud",
    "tf":                        "TensorFlow",
    "tensorflow":                "TensorFlow",
    "pytorch":                   "PyTorch",
    "scikit-learn":              "Scikit-learn",
    "sklearn":                   "Scikit-learn",
    "spring boot":               "Spring Boot",
    "nextjs":                    "Next.js",
    "next.js":                   "Next.js",
}

# Step 6: Updated weights
CONFIDENCE_WEIGHTS = {
    "resume":   0.40,
    "project":  0.30,
    "github":   0.20,
    "linkedin": 0.10,
}


class SkillAnalyzer:
    """
    Builds a verified skills list from multiple evidence sources.
    Each skill gets a confidence score (0–1) based on evidence depth.
    """

    def normalize_skill(self, skill_name: str) -> str:
        original = skill_name.strip()
        lower    = original.lower()
        return NORMALIZATION_MAP.get(lower, original.title() if original.islower() else original)

    def analyze_student_skills(self, student_data: dict) -> dict:
        """
        Main entry point.
        student_data should contain:
          - resume_skills (list[str])
          - projects (list of {title, tools, description})
          - github_data (dict with 'languages')
          - linkedin_data (dict with 'skills')
        """
        skill_map: dict[str, dict] = {}

        # 1. Resume skills
        for raw_skill in student_data.get("resume_skills", []):
            name = self.normalize_skill(raw_skill)
            self._update(skill_map, name, "resume", 1)

        # 2. Project tools
        for project in student_data.get("projects", []):
            if not isinstance(project, dict):
                project = {"title": str(project), "tools": [], "description": ""}
            tools = project.get("tools") or project.get("technologies") or []
            for tool in tools:
                if not isinstance(tool, str): continue
                name = self.normalize_skill(tool)
                self._update(skill_map, name, "project", 1)
            # Also scan project description for skill mentions
            desc = project.get("description") or ""
            for raw_skill in list(skill_map.keys()):
                if raw_skill.lower() in str(desc).lower():
                    self._update(skill_map, raw_skill, "project", 0)  # count stays but source added

        # 3. GitHub languages
        github_data  = student_data.get("github_data") or {}
        if not isinstance(github_data, dict): github_data = {}
        github_langs = github_data.get("languages") or {}
        if not isinstance(github_langs, dict): github_langs = {}
        
        for lang, count in github_langs.items():
            name = self.normalize_skill(lang)
            self._update(skill_map, name, "github", count)

        # 4. LinkedIn skills
        linkedin_data = student_data.get("linkedin_data") or {}
        if not isinstance(linkedin_data, dict): linkedin_data = {}
        for skill in linkedin_data.get("skills", []):
            name = self.normalize_skill(skill)
            self._update(skill_map, name, "linkedin", 1)

        # 5. Confidence scoring — Step 6 formula
        verified_skills = []
        for name, data in skill_map.items():
            sources = sorted(list(data["sources"]))

            # Binary presence (cap at 1.0 per source)
            resume_p   = min(data["resume_count"],   1)
            project_p  = min(data["project_count"],  1)
            github_p   = min(data["github_count"],   1)
            linkedin_p = min(data["li_count"],       1)

            confidence_score = (
                CONFIDENCE_WEIGHTS["resume"]   * resume_p +
                CONFIDENCE_WEIGHTS["project"]  * project_p +
                CONFIDENCE_WEIGHTS["github"]   * github_p +
                CONFIDENCE_WEIGHTS["linkedin"] * linkedin_p
            )

            verified_skills.append({
                "skill":             name,
                "category":          map_skill_to_category(name),
                "sources":           sources,
                "resume_mentions":   data["resume_count"],
                "project_mentions":  data["project_count"],
                "github_repo_usage": data["github_count"],
                "linkedin_mentions": data["li_count"],
                "confidence_score":  round(confidence_score, 3),
            })

        # Sort by confidence descending
        verified_skills.sort(key=lambda x: x["confidence_score"], reverse=True)

        return {
            "student_id":     student_data.get("student_id"),
            "skills_verified": verified_skills,
        }

    def _update(self, skill_map: dict, name: str, source: str, count: int):
        if name not in skill_map:
            skill_map[name] = {
                "sources":       set(),
                "resume_count":  0,
                "project_count": 0,
                "github_count":  0,
                "li_count":      0,
            }

        if count > 0:
            skill_map[name]["sources"].add(source)

        if source == "resume":
            skill_map[name]["resume_count"]  += count
        elif source == "project":
            skill_map[name]["project_count"] += count
        elif source == "github":
            skill_map[name]["github_count"]  += count
        elif source == "linkedin":
            skill_map[name]["li_count"]      += count
