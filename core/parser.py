import re
import os
import json
import logging
import asyncio
from typing import Optional, List, Dict
import spacy
from transformers import pipeline  # New: BERT NER integration
from core.resources import Resources
from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from core.skill_graph import map_skill_to_category, get_skill_confidence

logger = logging.getLogger("parser.hybrid")

# ---------------------------------------------------------------------------
# Known skills dictionary for fast deterministic extraction
# ---------------------------------------------------------------------------
KNOWN_SKILLS = {
    # Languages
    "python", "java", "javascript", "typescript", "c", "c++", "c#", "ruby",
    "go", "rust", "scala", "kotlin", "swift", "r", "matlab", "php", "dart", "html", "css",
    # Frameworks & Libraries
    "react", "angular", "vue", "nextjs", "django", "flask", "fastapi",
    "spring", "spring boot", "express", "nodejs", "tensorflow", "pytorch", "keras",
    "scikit-learn", "pandas", "numpy", "opencv", "nltk", "spacy",
    "huggingface", "langchain", "bootstrap", "tailwind", "jquery", "flutter",
    # Databases
    "sql", "mysql", "postgresql", "mongodb", "redis", "elasticsearch",
    "cassandra", "sqlite", "dynamodb", "firebase", "oracle", "mariadb",
    # Cloud & DevOps
    "aws", "azure", "gcp", "docker", "kubernetes", "terraform", "ansible",
    "jenkins", "gitlab", "github actions", "linux", "bash", "aws lambda", "s3", "ec2",
    # Data / ML
    "machine learning", "deep learning", "nlp", "computer vision", "artificial intelligence",
    "data analysis", "tableau", "powerbi", "spark", "hadoop", "excel", "powerpoint", "ms word", "microsoft word",
    "web development", "latex", "technical writing",
    # Other
    "git", "rest api", "graphql", "microservices", "agile", "scrum", "kanban",
    "unit testing", "jest", "selenium", "pytest", "cypress",
    # Additional common skills
    "restful", "api", "microservices", "kubernetes", "automation", "testing", "aws lambda",
    "redshift", "bigquery", "snowflake", "databricks", "pyspark", "kafka", "rabbitmq",
    "graphql", "apollo", "redux", "context api", "hooks", "material ui", "chakra ui",
    "next.js", "nest.js", "nuxt", "svelte", "solidity", "ethers.js", "web3",
    "unity", "unreal", "blender", "photoshop", "figma", "ui", "ux", "scrum", "jira",
    "streamlit", "gradio", "mlflow", "dvc", "wandb", "airflow", "hadoop", "spark", "kafka",
    "rabbitmq", "celery", "redis", "elasticsearch", "kibana", "grafana", "prometheus",
    "splunk", "tableau", "powerbi", "qlik", "sas", "spss", "stata", "matlab"
}
# EMAIL: More robust to handle spaces and weird breaks
_EMAIL_RE = re.compile(
    r"[a-zA-Z0-9._%+\-]+(?:\s*@\s*|\s*AT\s*)[a-zA-Z0-9.\-]+\s*(?:\.\s*|\s*DOT\s*)(?:com|in|edu|org|net|co|ai|io|gov|ac\.in)",
    re.IGNORECASE
)

# PHONE (India + International + spaces/dots)
_PHONE_RE = re.compile(
    r"(?:\+91[\-\s]?)?[6-9]\d{4}[\s\-\.]?\d{5}|"
    r"(?:\+1[\-\s]?)?\(?\d{3}\)?[\-\s\.]?\d{3}[\-\s\.]?\d{4}"
)

# GPA / CGPA / Grade
_GPA_RE = re.compile(
    r"(?:gpa|cgpa|grade|cumulative\s*gpa|current\s*cgpa|overall\s*gpa|score)"
    r"\s*[:\-]?\s*(\d+(?:\.\d+)?)\s*[*]?\s*(?:/\s*(?:10|4))?",
    re.IGNORECASE
)

# 10th marks
_10TH_RE = re.compile(
    r"(?:10th|secondary|high\s*school|sslc|matriculation)"
    r".{0,30}?(?:percentage|marks|percent|score|cgpa)?"
    r"\s*[:\-]?\s*(\d+(?:\.\d+)?)\s*%?",
    re.IGNORECASE
)

# 12th marks
_12TH_RE = re.compile(
    r"(?:12th|higher\s*secondary|hsc|intermediate|senior\s*secondary)"
    r".{0,30}?(?:percentage|marks|percent|score|cgpa)?"
    r"\s*[:\-]?\s*(\d+(?:\.\d+)?)\s*%?",
    re.IGNORECASE
)

# GitHub
_GH_RE = re.compile(
    r"(?:github\.com|github\.io)/([\w\-\.]+)",
    re.IGNORECASE
)

# LinkedIn
_LI_RE = re.compile(
    r"(?:linkedin\.com/(?:in|pub))/([\w\-\.]+)",
    re.IGNORECASE
)

# Achievements
_ACHIEVEMENT_RE = re.compile(
    r"(?:winner|runner[-\s]?up|rank(?:ed)?|top\s*\d+|topper|"
    r"participat(?:ed|ion)|finalist|semi[-\s]?finalist|"
    r"first|second|third|1st|2nd|3rd|"
    r"medal|gold|silver|bronze|"
    r"hackathon|competition|contest|olympiad|"
    r"dean['’]s\s*list|scholarship|award(?:ed)?|merit|honor|distinction|"
    r"certificate|certified)",
    re.IGNORECASE
)
# SECTION HEADERS (expanded for variety)
_SECTION_HEADERS = {
    "education": r"(?:education|academic|qualification|academics|educational\s*background|study)",
    
    "skills": r"(?:skills|technical\s*skills|technologies|tools|tech\s*stack|"
              r"core\s*competencies|expertise|proficiencies|languages\s*known)",

    "experience": r"(?:experience|internship|work\s*experience|employment|"
                  r"professional\s*experience|industry\s*experience|positions?\s*of\s*responsibility)",

    "projects": r"(?:projects|personal\s*projects|academic\s*projects|technical\s*projects|"
                r"key\s*projects|relevant\s*projects|case\s*studies|work\s*samples)",

    "certifications": r"(?:certifications?|certificates?|courses?|"
                      r"online\s*courses|licenses?|training)",

    "achievements": r"(?:achievements?|awards?|honors?|honours?|accomplishments|"
                    r"recognitions?|rankings?|trophies)",
    
    "summary": r"(?:summary|professional\s*summary|profile|about\s*me|objective|intro)"
}

class HybridResumeParser:
    """
    Two-stage parser:
    1. Fast deterministic extraction (spaCy + regex + section splitting)
    2. LLM completion for content the deterministic stage can't handle
    Now fully asynchronous for high-performance batching.
    """

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.environ.get("GROQ_API_KEY")
        self._llm = None       # Big LLM (Groq)
        self._slm = None       # Small Local Model (Ollama)
        
        self._nlp = Resources.get_nlp()
        
        # BERT managed by Resources singleton for stability
        self._bert_ner = Resources.get_bert()

        # Concurrency control for local/remote LLMs
        self._groq_semaphore = asyncio.Semaphore(10)
        self._slm_semaphore  = asyncio.Semaphore(2)  # Limited to 2 as local LLM is heavy

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def parse_resume(self, text: str) -> Optional[dict]:
        """Parse a single resume using the hybrid approach (Async)."""
        if not text or len(text.strip()) < 50:
            return None

        # Stage 1 — deterministic (no LLM cost, synchronous)
        deterministic = self._deterministic_parse(text)

        # Stage 2 — LLM for ambiguous sections only (asynchronous)
        llm_data = await self._llm_fallback(text, deterministic)

        # Merge: deterministic takes precedence for structured fields
        merged = self._merge(deterministic, llm_data, text)
        return merged

    async def batch_parse(self, texts: list[str]) -> list[dict]:
        """Entry point for parallel processing of multiple resumes."""
        try:
            if not texts:
                return []

            # Tier 1: Deterministic (Run in parallel threads to avoid event loop blocking)
            det_tasks = [asyncio.to_thread(self._deterministic_parse, t) for t in texts]
            det_results = list(await asyncio.gather(*det_tasks))
            
            # Tier 2: Local SLM (Ollama) - Run FIRST to avoid Groq Rate Limits
            needs_s2 = [i for i, d in enumerate(det_results) if self._needs_llm(d)]
            if needs_s2:
                logger.info(f"Tier 2: Local SLM fallback for {len(needs_s2)} resumes")
                tasks = [self._tier2_slm_parse(texts[i], det_results[i]) for i in needs_s2]
                slm_results = await asyncio.gather(*tasks)
                for idx, slm_data in zip(needs_s2, slm_results):
                    if isinstance(slm_data, dict):
                        det_results[idx] = self._merge(det_results[idx], slm_data, texts[idx])
            
            # Tier 3: Remote LLM (Groq) - Run ONLY if Ollama fails or times out
            needs_s3 = [i for i, d in enumerate(det_results) if self._needs_llm(d)]
            if needs_s3:
                logger.info(f"Tier 3: Remote LLM fallback for {len(needs_s3)} resumes")
                batch_text_subset = [texts[i] for i in needs_s3]
                llm_results = await self._batch_llm_call(batch_text_subset)
                for idx, llm_data in zip(needs_s3, llm_results):
                    if isinstance(llm_data, dict):
                        det_results[idx] = self._merge(det_results[idx], llm_data, texts[idx])
            
            # Final Post-process
            return [self._post_process(r, t) for r, t in zip(det_results, texts)]
        except Exception as e:
            import traceback
            logger.error(f"Batch parse failure: {traceback.format_exc()}")
            raise e

    async def _tier2_slm_parse(self, text: str, det: dict) -> dict:
        """Helper to call local SLM for a single resume with concurrency control."""
        async with self._slm_semaphore:
            prompt = self._get_slm_prompt(text, det)
            try:
                response = await asyncio.wait_for(
                    self._get_slm().ainvoke(prompt),
                    timeout=25.0
                )
                slm_data = self._parse_json_safe(response.content)
                return slm_data if isinstance(slm_data, dict) else {}
            except Exception as e:
                logger.debug(f"Tier 2 SLM failed/timed out: {e}")
                return {}

    def _get_slm_prompt(self, text: str, det: dict) -> str:
        """Helper to build prompt for Tier 2/3."""
        # Note: In a real implementation, we'd only ask for MISSSING fields to save tokens/time
        # Reusing the basic prompt structure
        return f"""
        Extract the following fields from the resume text in JSON format:
        name, email, phone, branch, batch_year, tenth_percent, twelfth_percent, current_cgpa, gpa, education, skills, projects, internships, achievements, github_link, linkedin_link, summary.
        
        
        Important Extraction Instructions:
        - name: MUST extract the candidate's ACTUAL name. Do NOT pick up skills, titles, or company names (like Streamlit, Python, Developer, etc.). Look at the very top of the resume. If uncertain, prioritize the most prominent text at the start.
        - branch: Look for major like CSE, AI, Data Science, ECE, EEE, Mechanical, etc.
        - projects: Extract ALL projects with full titles and specific tools used.
        - achievements: Extract ALL awards, certifications, and contest rankings (e.g. Winner, Rank, Certificates).
        - tenth_percent/twelfth_percent: Extract numeric percentages (e.g. 94.5).
        - batch_year: Graduation or expected graduation year.
        
        Resume text:
        {text[:6000]}
        """

    # ------------------------------------------------------------------
    # Stage 1: Deterministic Parser
    # ------------------------------------------------------------------

    def _heal_text(self, text: str) -> str:
        """Heal common PDF extraction artifacts like extra spaces in names/emails."""
        if not text: return ""
        # 1. Standard healing for words like "P ython" -> "Python"
        text = re.sub(r'\b([A-Z])\s+([a-z]{2,})\b', r'\1\2', text)
        text = re.sub(r'\b([A-Za-z])\s+([a-z]{2,})\b', r'\1\2', text)
        
        # 2. Heal widely spaced letters (e.g. "D H A N U S H" -> "DHANUSH")
        # Fixed: Handle mixed case or initials with spaces more reliably
        text = re.sub(r'\b([A-Za-z](?:\s+[A-Za-z])+)\b', lambda m: m.group(0).replace(" ", ""), text)

        # 3. Heal potential emails with spaces (e.g. "u s e r @ g m a i l . c o m")
        def fix_email(m):
            return m.group(0).replace(" ", "")
        
        text = re.sub(r'[a-zA-Z0-9._%+\-]+\s*@\s*[a-zA-Z0-9.\-]+\s*\.\s*[a-zA-Z]{2,}', fix_email, text)
        
        return text

    def _deterministic_parse(self, text: str) -> dict:
        """Tier 1: Fast deterministic extraction (spaCy + regex)."""
        # Normalize text to heal broken words from PDF extraction (e.g., 'W eb' -> 'Web')
        text = self._heal_text(text)
        
        data = {}

        # 0. Section splitting (Early for targeted extraction)
        sections = self._split_sections(text)
        
        # 1. Regex-based contact info
        email_match = _EMAIL_RE.search(text)
        data["email"] = email_match.group(0) if email_match else None

        phone_match = _PHONE_RE.search(text)
        data["phone"] = phone_match.group(0).replace(" ", "").replace("-", "") if phone_match else None

        gpa_match = _GPA_RE.search(text)
        if gpa_match:
            try:
                data["current_cgpa"] = float(gpa_match.group(1))
                data["gpa"] = float(gpa_match.group(1))
            except ValueError:
                pass

        # 10th and 12th marks
        match_10 = _10TH_RE.search(text)
        if match_10:
            try: data["tenth_percent"] = float(match_10.group(1))
            except: pass
            
        match_12 = _12TH_RE.search(text)
        if match_12:
            try: data["twelfth_percent"] = float(match_12.group(1))
            except: pass

        # Branch extraction (Deterministic)
        branch_keywords = ["computer science", "artificial intelligence", "data science", "information technology", "cse", "ece", "eee", "it", "mechanical", "civil", "robotics"]
        edu_text = sections.get("education", "").lower()
        for bk in branch_keywords:
            if bk in edu_text:
                data["branch"] = bk.upper()
                break

        # Batch Year extraction (Deterministic - look for years in education)
        year_matches = re.findall(r"\b(20\d{2})\b", edu_text)
        if year_matches:
            # Usually the highest year is the graduation year
            data["batch_year"] = int(max(year_matches))

        # 2. Links
        gh_match = _GH_RE.search(text)
        if gh_match:
            data["github_link"] = f"https://github.com/{gh_match.group(1)}"
        else:
            data["github_link"] = None

        li_match = _LI_RE.search(text)
        if li_match:
            data["linkedin_link"] = f"https://linkedin.com/in/{li_match.group(1)}"
        else:
            data["linkedin_link"] = None

        # 3. spaCy Entity Extraction (Name, Education)
        if self._nlp:
            doc = self._nlp(text[:2000]) # Scan first 2k chars for header info
            
            name_blacklist = {
                "java", "python", "javascript", "c++", "c#", "ruby", "sql", "html", "css",
                "basic", "programming", "developer", "engineer", "software", "tamil", "nadu", "india",
                "curriculum", "vitae", "resume", "experience", "education", "skills", "projects",
                "phone", "email", "link", "linkedin", "github", "www", "http", "address",
                "college", "university", "institute", "school", "academy", "training",
                "matric", "hr", "sec", "secondary", "higher", "b.tech", "btech", "degree",
                "cgpa", "grade", "board", "percentage", "boy", "girl", "male", "female",
                "word", "web", "development", "developer", "software", "system", "application",
                "analysis", "design", "management", "tools", "visualization", "server", "client",
                "professional", "summary", "profile", "contact", "address", "phone", "email",
                "objective", "hobbies", "interests", "languages", "personal", "details", "internship",
                "n/a", "none", "null", "undefined", "unknown", "placeholder",
                "pandas", "numpy", "matplotlib", "seaborn", "scipy", "scikit", "sklearn", "tensorflow", "pytorch", "keras",
                "django", "flask", "fastapi", "react", "angular", "vue", "nextjs", "spring", "rust", "docker", "kubernetes",
                "powerbi", "jupyter", "tableau", "notebook", "mysql", "mongodb", "postgresql", "oracle", "excel", "powerpoint",
                "tableau", "bi", "analytics", "intern", "trainee", "student", "fresher", "associate"
            }
            # Also include all KNOWN_SKILLS in the blacklist
            for s in KNOWN_SKILLS:
                name_blacklist.add(s.lower())
            
            # 1. Candidate Collection Phase
            candidates = []

            # (A) Try spaCy PERSON entities
            for ent in doc.ents:
                if ent.label_ == "PERSON":
                    clean_name = ent.text.strip().replace("\n", " ")
                    if not self._is_suspicious_name(clean_name):
                        score = self._score_name_candidate(clean_name, -1, text)
                        candidates.append((clean_name, score))
            
            # (B) Try BERT NER Fallback (if spaCy results are weak or non-existent)
            # We only run BERT on the first 1000 chars to keep it fast
            if not candidates or max([c[1] for c in candidates]) < 2:
                bert_names = self._extract_name_bert(text[:1000])
                for b_name in bert_names:
                    if not self._is_suspicious_name(b_name):
                        score = self._score_name_candidate(b_name, -1, text)
                        candidates.append((b_name, score))

            # (C) Rule-based Fallback scanning (first 5 lines)
            lines = [l.strip() for l in text.split("\n") if l.strip()][:5]
            for i, l in enumerate(lines):
                if len(l) < 3 or len(l) > 40: continue
                # Basic cleaning: remove common noise but keep letters/spaces
                clean_l = re.sub(r'[^A-Za-z\s.]', '', l).strip()
                if not self._is_suspicious_name(clean_l):
                    score = self._score_name_candidate(clean_l, i, text)
                    candidates.append((clean_l, score))

            # 2. Candidate Selection (Picking the highest score)
            if candidates:
                # Sort by score DESC
                candidates.sort(key=lambda x: x[1], reverse=True)
                best_name, best_score = candidates[0]
                
                # Only trust the name if it has a non-negative score
                if best_score >= 0:
                    data["name"] = best_name

            orgs = [ent.text for ent in doc.ents if ent.label_ == "ORG"]
            if orgs:
                data["education"] = ", ".join(orgs[:2])

        # 4. Skills — keyword scan
        text_lower = text.lower()
        found_skills = []
        for s in KNOWN_SKILLS:
            if s in text_lower:
                if re.search(r'\b' + re.escape(s) + r'\b', text_lower):
                    found_skills.append(s)
        data["skills"] = found_skills

        # 5. Achievements — scanning for keyword-rich lines
        achievements = []
        # Look specifically in the 'achievements' section if detected
        ach_section = sections.get("achievements", "")
        lines = text.split("\n")
        
        if ach_section:
            for al in ach_section.split("\n"):
                if 5 < len(al.strip()) < 200: 
                    achievements.append(al.strip().lstrip('•- '))
        
        # Scan whole text for winner/rank keywords if section was small
        if len(achievements) < 4:
            for al in lines:
                if _ACHIEVEMENT_RE.search(al) and 10 < len(al.strip()) < 150:
                    ach_line = al.strip().lstrip('•- ')
                    if ach_line not in achievements:
                        achievements.append(ach_line)
        data["achievements"] = list(dict.fromkeys(achievements))

        # 6. Projects — Deterministic extraction (Fast)
        projects = []
        proj_section = sections.get("projects", "")
        if proj_section:
            proj_lines = [l.strip() for l in proj_section.split("\n") if l.strip()]
            current_project = None
            for pl in proj_lines:
                # Detect possible project title: Start case, short, common separators, no periods
                words = pl.split()
                is_title = (1 <= len(words) <= 8 and pl[0].isupper() and 
                           not pl.endswith(('.', ':', '?')) and 
                           not _SECTION_HEADERS["projects"] in pl.lower())
                
                if is_title or (":" in pl and len(pl.split(":")[0].split()) <= 4):
                    if current_project: projects.append(current_project)
                    title_part = pl.split(":")[0] if ":" in pl else pl
                    current_project = {"title": title_part, "description": pl, "tools": []}
                elif current_project:
                    current_project["description"] += " " + pl
            if current_project: projects.append(current_project)
        data["projects"] = projects

        # 7. Metadata
        data["_sections"] = sections
        data["_raw_text"]  = text

        return data

    def _split_sections(self, text: str) -> dict:
        """Split resume into named sections for targeted extraction."""
        sections = {}
        lines = text.split("\n")
        current_section = "header"
        current_lines   = []

        for line in lines:
            stripped = line.strip()
            matched_section = None
            for sec_name, pattern in _SECTION_HEADERS.items():
                if re.match(pattern, stripped, re.IGNORECASE) and len(stripped) < 60:
                    matched_section = sec_name
                    break

            if matched_section:
                sections[current_section] = "\n".join(current_lines)
                current_section = matched_section
                current_lines   = []
            else:
                current_lines.append(line)

        sections[current_section] = "\n".join(current_lines)
        return sections

    # ------------------------------------------------------------------
    # Stage 2: LLM Fallback (single resume)
    # ------------------------------------------------------------------

    def _needs_llm(self, det: dict) -> bool:
        """Return True if the deterministic parse is incomplete or suspicious."""
        name = det.get("name")
        email = det.get("email")
        skills_count = len(det.get("skills", []))
        
        # Check if we have enough "core" info to avoid LLM
        has_reliable_name = name and not self._is_suspicious_name(name)
        
        # 1. ALWAYS trigger LLM if the name is missing or suspicious (Requirement: Perfect Name Extraction)
        if not has_reliable_name:
            return True
            
        # 2. Trigger LLM if we lack OTHER basic info (email) and haven't found enough skills deterministically
        if not email and skills_count < 5:
            return True
            
        return False

    def _is_suspicious_name(self, name: str, is_llm: bool = False) -> bool:
        """
        Improved precision-focused name verification.
        Returns True if the candidate is likely a title, technical noise, or junk.
        """
        if not name or not isinstance(name, str):
            return True
        
        name = name.strip()
        words = name.split()
        if not words or len(name) < 2:
            return True

        name_lower = name.lower()

        # 1. Structural Rejection (Reject numbers, symbols, excessive length)
        if len(words) > 4: return True
        if any(char.isdigit() for char in name): return True
        if any(c in "@http.comwww:|/()[]{}" for c in name): return True

        # 2. Blacklist & Skills Rejection
        blacklist = {
            "analyzer", "analyser", "extractor", "resume", "cv", "portfolio", 
            "developer", "engineer", "software", "student", "fresher", "intern", 
            "trainee", "associate", "skills", "experience", "education", "projects", 
            "summary", "profile", "contact", "address", "phone", "email", "objective", 
            "university", "college", "institute", "school", "data", "python",
            "dashboard", "template", "id", "candidate", "applicant"
        }
        
        # Exact word match and substring check for broader rejection (e.g. "Software Development")
        if any(b in name_lower for b in blacklist): return True
        if any(skill.lower() in name_lower for skill in KNOWN_SKILLS): return True

        # 3. Capitalization & Case consistency
        # Reject purely lowercase candidates unless it's a validated LLM result
        if not is_llm:
            starts_with_cap = all(w[0].isupper() for w in words if len(w) > 0)
            is_all_caps = name.isupper()
            if not (starts_with_cap or is_all_caps):
                return True

        # 4. Valid single word check (Requirement: length >= 3, capitalized)
        if len(words) == 1:
            w = words[0]
            is_valid = len(w) >= 3 and w[0].isupper()
            # Tier 1 single words trigger further verification (return True if NOT looking great)
            return not (is_valid if is_llm else False)

        return False

    def _score_name_candidate(self, name: str, line_index: int, full_text: str) -> int:
        """Score a candidate based on word count, capitalization, and position."""
        score = 0
        words = name.split()
        
        # Word count (2-3 words is ideal: +2)
        if 2 <= len(words) <= 3:
            score += 2
        elif len(words) > 4:
            score -= 2 # Penalty for too long
        
        # Capitalization (All words capitalized: +2)
        if all(w[0].isupper() for w in words):
            score += 2
        
        # Position (First 2 lines: +1)
        if 0 <= line_index <= 1:
            score += 1
        
        # Blacklist/Known Skills Penalty: -3
        name_lower = name.lower()
        if any(b in name_lower for b in ["developer", "engineer", "software", "data", "analysis"]):
            score -= 3
        if any(skill in name_lower for skill in KNOWN_SKILLS):
            score -= 3
            
        return score

    def _extract_name_bert(self, text: str) -> List[str]:
        """Use BERT-based NER to find person names."""
        if not self._bert_ner:
            return []
            
        try:
            # HuggingFace pipeline with aggregation_strategy="simple" handles subwords
            results = self._bert_ner(text)
            person_names = []
            
            for res in results:
                if res['entity_group'] == 'PER':
                    name = res['word'].strip()
                    # Clean the ## artifacts if they still appear (aggregation usually handles this)
                    name = name.replace("##", "")
                    if len(name) > 2:
                        person_names.append(name)
            
            return person_names
        except Exception as e:
            logger.debug(f"BERT NER extraction failed: {e}")
            return []

    def _get_llm(self) -> ChatGroq:
        """Tier 3: Big LLM (Groq) - Use only when needed."""
        if self._llm is None:
            self._llm = ChatGroq(
                model_name="llama-3.3-70b-versatile",
                temperature=0.0,
                api_key=self.api_key,
            )
        return self._llm

    def _get_slm(self) -> ChatOllama:
        """Tier 2: Local SLM (Ollama) - Main worker for parsing."""
        if self._slm is None:
            self._slm = ChatOllama(
                model="llama3",
                temperature=0.0,
            )
        return self._slm

    async def _llm_fallback(self, text: str, det: dict) -> dict:
        """Call LLM only for missing fields (Async)."""
        if not self._needs_llm(det):
            return {}

        chunks = self._chunk_text(text, chunk_size=6000, overlap=500)
        merged_llm = {}

        # Parallelize chunk processing for a single large resume
        tasks = [self._call_llm_single(chunk) for chunk in chunks]
        results = await asyncio.gather(*tasks)

        for result in results:
            if not isinstance(result, dict): continue
            
            if "skills" in result:
                merged_llm.setdefault("skills", [])
                merged_llm["skills"].extend(result["skills"])
            
            for field in ["name", "email", "phone", "tenth_percent", "twelfth_percent", "current_cgpa", "gpa", "education", "summary", "github_link", "linkedin_link"]:
                if not merged_llm.get(field) and result.get(field):
                    merged_llm[field] = result[field]
            
            merged_llm.setdefault("projects",    []).extend(result.get("projects",    []))
            merged_llm.setdefault("internships", []).extend(result.get("internships", []))
            merged_llm.setdefault("achievements", []).extend(result.get("achievements", []))
            merged_llm.setdefault("certifications", []).extend(result.get("certifications", []))

        if "skills" in merged_llm:
            merged_llm["skills"] = list(dict.fromkeys(merged_llm["skills"]))

        return merged_llm

    async def _call_llm_single(self, text: str) -> Optional[dict]:
        """Worker to call LLM for a single chunk (Async) with concurrency control."""
        prompt = PromptTemplate.from_template("""
Extract structured information from this resume chunk. Return ONLY valid JSON.
Missing fields should be null, not omitted.

Extraction Instructions:
- Name: CRITICAL. Identify the candidate's full name at the top. 
  - Fix spaced out names (e.g., 'D H A N U S H' -> 'Dhanush').
  - Preserve initials (e.g., 'Dhanush N'). 
  - DO NOT pick company names, job titles, or technical tools (e.g., 'Analyzer', 'Streamlit', 'Python Developer') as the name.
  - If unsure, pick the most prominent, non-technical title at the beginning.
- Email/Phone: Standard contact extraction.
- Branch: Capture full major (e.g., Computer Science and Engineering).
- CGPA: Extract only the numeric value (e.g., 8.9), not the scale.
- Skills: List all technical skills including languages, frameworks, databases, and DevOps tools.
- Projects: Extract ALL projects with their full titles, detailed descriptions, and a list of specific tools/technologies used in each.
- Internships: Capture company name, role, and a summary of responsibilities.
- Achievements: Extract ALL awards, hackathon participations, certifications, academic ranks, and notable accomplishments.

Required Output Format:
{{
    "name": "Full Name",
    "email": "email",
    "phone": "phone",
    "branch": "Extracted Major",
    "batch_year": 2025,
    "tenth_percent": 0.0,
    "twelfth_percent": 0.0,
    "current_cgpa": 0.0,
    "gpa": 0.0,
    "education": "University info",
    "skills": ["A", "B"],
    "projects": [{"title": "Project Title", "description": "Full description", "tools": ["Tool1", "Tool2"]}],
    "internships": [{"company": "Company Name", "role": "Role Title", "description": "Responsibilities"}],
    "achievements": ["Achievement title here", "Ranked 1st in X"],
    "github_link": "URL",
    "linkedin_link": "URL",
    "summary": "Short professional summary"
}}

Resume chunk:
{text}
""")
        
        # Try SLM first to save API Limits, then Groq LLM with timeout
        try:
            # TIER 2: Local SLM (with 18s timeout) handled via semaphore
            async with self._slm_semaphore:
                response = await asyncio.wait_for(
                    self._get_slm().ainvoke(prompt.format(text=text)),
                    timeout=22.0
                )
                result = self._parse_json_safe(response.content)
                if isinstance(result, dict) and result.get("name"): return result
        except Exception as e:
            logger.warning(f"Tier 2 SLM fallback failed/timed out: {e}")
        
        try:
            # TIER 3: Big LLM (Groq) with semaphore and 15s timeout
            async with self._groq_semaphore:
                response = await asyncio.wait_for(
                    self._get_llm().ainvoke(prompt.format(text=text)),
                    timeout=15.0
                )
                return self._parse_json_safe(response.content)
        except Exception as e2:
            logger.error(f"Tier 3 LLM fallback failed: {e2}")
            return None

    def _parse_json_safe(self, content: str) -> Optional[dict]:
        try:
            content = content.strip()
            # Clean markdown formatting
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0]
            elif "```" in content:
                content = content.split("```")[1].split("```")[0]
            
            # Handle trailing commas or other LLM artifacts
            content = re.sub(r',\s*\}', '}', content)
            content = re.sub(r',\s*\]', ']', content)
            
            return json.loads(content)
        except Exception:
            # Final fallback: brute force regex for names/emails if JSON is totally broken
            return None

    # ------------------------------------------------------------------
    # Stage 2b: BATCH LLM call — Step 4 (Async)
    # ------------------------------------------------------------------

    async def _batch_llm_call(self, texts: list[str]) -> list[Optional[dict]]:
        """Parse multiple resumes in a single LLM call (Async) with extreme care for context limits."""
        # Split into smaller batches of 5 instead of potential 65
        BATCH_CHUNK_SIZE = 5
        final_results = []
        
        for i in range(0, len(texts), BATCH_CHUNK_SIZE):
            chunk = texts[i:i + BATCH_CHUNK_SIZE]
            snippets = [t[:3000] for t in chunk] 
            numbered = "\n\n---RESUME_SEPARATOR---\n\n".join(
                [f"[RESUME {j+1}]\n{s}" for j, s in enumerate(snippets)]
            )

            prompt = PromptTemplate.from_template("""
Return a JSON array of length {n}. Each object: name, email, phone, tenth_percent, twelfth_percent, current_cgpa, gpa, education, skills, projects, internships, achievements, github_link, linkedin_link, summary.
Return ONLY valid raw JSON array.

{resumes}
""")
            try:
                async with self._groq_semaphore:
                    response = await asyncio.wait_for(
                        self._get_llm().ainvoke(prompt.format(n=len(chunk), resumes=numbered)),
                        timeout=30.0
                    )
                    parsed = self._parse_json_safe(response.content)
                    if isinstance(parsed, list):
                        final_results.extend(parsed[:len(chunk)])
                    else:
                        final_results.extend([None] * len(chunk))
            except Exception as e:
                logger.error(f"Batch LLM sub-call failed: {e}")
                final_results.extend([None] * len(chunk))
                
        return final_results

    # ------------------------------------------------------------------
    # Merge + Post-process
    # ------------------------------------------------------------------

    def _clean_skills(self, skills: list) -> list:
        cleaned = []
        for s in (skills or []):
            if not isinstance(s, str): continue
            for part in re.split(r'[,|;]', s):
                p = part.strip()
                if 2 <= len(p) <= 40: cleaned.append(p)
        return cleaned

    def _merge(self, det: dict, llm: dict, raw_text: str) -> dict:
        if not isinstance(llm, dict):
            return det
            
        merged = dict(det)  # Preserve deterministic data like _sections
        for field in ["email", "phone", "github_link", "linkedin_link", "tenth_percent", "twelfth_percent", "current_cgpa", "branch", "batch_year"]:
            merged[field] = det.get(field) or llm.get(field)

        for field in ["name", "gpa", "education", "summary"]:
            llm_val, det_val = llm.get(field), det.get(field)
            if field == "name":
                llm_is_bad = self._is_suspicious_name(llm_val, is_llm=True)
                det_is_bad = self._is_suspicious_name(det_val, is_llm=False)
                
                if llm_val and not llm_is_bad:
                    merged[field] = llm_val
                elif det_val and not det_is_bad:
                    merged[field] = det_val
                else:
                    # Fallback to deterministic if both are suspicious, unless it's null or 'n/a'
                    fallback = det_val or llm_val
                    # If fallback is from LLM, use leniency
                    fb_is_llm = (fallback == llm_val and llm_val is not None)
                    if fallback and self._is_suspicious_name(fallback, is_llm=fb_is_llm):
                        # If even the fallback is bad, try to avoid explicit 'N/A'
                        if (not fallback or fallback.lower() in ["n/a", "none", "null"]) and (det_val and det_val.lower() not in ["n/a", "none", "null"]):
                             merged[field] = det_val
                        elif (not fallback or fallback.lower() in ["n/a", "none", "null"]) and (llm_val and llm_val.lower() not in ["n/a", "none", "null"]):
                             merged[field] = llm_val
                        else:
                             merged[field] = fallback
                    else:
                        merged[field] = fallback
            else:
                merged[field] = llm_val or det_val

        det_skills = set(self._clean_skills(det.get("skills", [])))
        llm_skills = set(self._clean_skills(llm.get("skills", [])))
        merged["skills"] = list(det_skills | llm_skills)
        merged["projects"]    = llm.get("projects",    []) or det.get("projects", [])
        merged["internships"] = llm.get("internships", []) or det.get("internships", [])
        
        # Clean achievements — handle both strings and occasional structured objects from LLM
        det_ach = det.get("achievements", [])
        if isinstance(det_ach, str): det_ach = [det_ach]
        elif not isinstance(det_ach, list): det_ach = []
        
        llm_ach = llm.get("achievements", [])
        if isinstance(llm_ach, str): llm_ach = [llm_ach]
        elif not isinstance(llm_ach, list): llm_ach = []
        
        raw_ach = (llm_ach or []) + (det_ach or [])
        clean_ach = []
        for x in raw_ach:
            if isinstance(x, dict):
                # Flatten dict to string: "Title: Description"
                clean_ach.append(": ".join(filter(None, [str(x.get("title", "")), str(x.get("description", ""))])))
            elif isinstance(x, str) and len(x.strip()) > 3:
                clean_ach.append(x.strip())
        merged["achievements"] = list(dict.fromkeys(clean_ach))
        
        merged["certifications"] = llm.get("certifications", []) or det.get("certifications", [])
        return merged

    def _post_process(self, data: dict, raw_text: str) -> dict:
        if data is None: return None
        structured_skills = []
        for skill in data.get("skills", []):
            confidence = get_skill_confidence(skill, raw_text, data.get("projects", []), data.get("internships", []))
            structured_skills.append({
                "name": skill, "skill": skill,
                "category": map_skill_to_category(skill), "confidence": confidence,
            })
        data["skills_json"] = structured_skills
        data["raw_text"]    = raw_text
        return data

    def _chunk_text(self, text: str, chunk_size: int = 6000, overlap: int = 500) -> list[str]:
        if len(text) <= chunk_size: return [text]
        chunks, start = [], 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            chunks.append(text[start:end])
            start += chunk_size - overlap
        return chunks

    def extract_text(self, file_path: str) -> str:
        from core.ingestion import IngestionEngine
        return IngestionEngine().extract_text(file_path)
