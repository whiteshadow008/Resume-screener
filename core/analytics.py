from collections import Counter
import json
import time

_ANALYTICS_CACHE = {}
_CACHE_TTL = 300  # 5 minutes

class AnalyticsEngine:
    def __init__(self, db_session):
        self.session = db_session

    def get_skill_distribution(self, students):
        """1. Student Skill Distribution"""
        all_skills = []
        for s in students:
            # skills_json is a list of verified skill dicts from Phase 4
            skills = s.skills_json or []
            all_skills.extend([skill.get("skill", skill.get("name", "")) for skill in skills])
        
        return dict(Counter(all_skills).most_common(20))

    def get_domain_distribution(self, students):
        """2. Domain Distribution"""
        # Rules for domain assignment based on common skills
        domain_map = {
            "Artificial Intelligence": ["Python", "Machine Learning", "Deep Learning", "NLP", "TensorFlow", "PyTorch"],
            "Web Development": ["JavaScript", "React", "NodeJS", "HTML", "CSS", "Frontend", "Backend"],
            "Data Science": ["SQL", "Pandas", "NumPy", "Data Analysis", "R"],
            "Cloud Computing": ["AWS", "Docker", "Kubernetes", "Cloud", "GCP", "Azure"]
        }
        
        counts = Counter()
        for s in students:
            skills = [sk.get("skill", sk.get("name", "")).lower() for sk in (s.skills_json or [])]
            assigned = False
            for domain, keywords in domain_map.items():
                if any(kw.lower() in skills for kw in keywords):
                    counts[domain] += 1
                    assigned = True
            if not assigned:
                counts["Other"] += 1
                
        return dict(counts)

    def get_project_tech_analysis(self, students):
        """3. Project Technology Analysis"""
        tech_counter = Counter()
        for s in students:
            for p in s.projects:
                tools = p.tools or []
                if isinstance(tools, str):
                    try: tools = json.loads(tools)
                    except: tools = []
                for tool in tools:
                    tech_counter[tool] += 1
        return dict(tech_counter.most_common(10))

    def get_internship_analysis(self, students):
        """4. Internship Experience Analysis"""
        with_internship = 0
        roles = Counter()
        for s in students:
            if s.internships:
                with_internship += 1
                for i in s.internships:
                    # Simple normalization for domain counting
                    role = i.role.lower()
                    if "data" in role: roles["Data Science"] += 1
                    elif "software" in role or "dev" in role: roles["Software Development"] += 1
                    elif "cloud" in role: roles["Cloud Engineering"] += 1
                    else: roles["Other"] += 1
                    
        return {
            "students_with_internships": with_internship,
            "students_without_internships": len(students) - with_internship,
            "role_domains": dict(roles)
        }

    def get_score_distribution(self, students):
        """5. Candidate Score Distribution (Using Phase 9 Real Scores)"""
        ranges = {
            "80–100": 0,
            "60–79": 0,
            "40–59": 0,
            "0–39": 0
        }
        for s in students:
            score = s.total_score or 0
            if score >= 80: ranges["80–100"] += 1
            elif score >= 60: ranges["60–79"] += 1
            elif score >= 40: ranges["40–59"] += 1
            else: ranges["0–39"] += 1
            
        return ranges

    def get_skill_gap_analysis(self, students):
        """6. Skill Gap Identification"""
        # Compare availability with aggregate demand from uploaded JDs
        from core.database import JobDescription
        jds = self.session.query(JobDescription).all()
        
        demand = Counter()
        for jd in jds:
            skills = jd.required_skills or []
            for s in skills:
                demand[s] += 1
                
        availability = Counter()
        for s in students:
            for sk in (s.skills_json or []):
                availability[sk.get("skill", sk.get("name", ""))] += 1
                
        analysis = []
        for skill, count in demand.most_common(5):
            analysis.append({
                "skill": skill,
                "demand_freq": count,
                "available": availability[skill],
                "gap": max(0, count * 10 - availability[skill]) # Heuristic gap
            })
        return analysis

    def get_summary(self, students):
        total = len(students)
        top_skill = "N/A"
        dist = self.get_skill_distribution(students)
        if dist:
            top_skill = list(dist.keys())[0]
            
        intern_data = self.get_internship_analysis(students)
        
        return {
            "total_students": total,
            "top_skill": top_skill,
            "internship_rate": round((intern_data["students_with_internships"] / total * 100), 1) if total > 0 else 0
        }

    def get_batch_distribution(self, students):
        """7. Batch Year Distribution"""
        counts = Counter([s.batch_year for s in students if s.batch_year])
        return dict(sorted(counts.items()))

    def get_branch_distribution(self, students):
        """8. Branch Distribution"""
        counts = Counter([s.branch for s in students if s.branch])
        return dict(counts.most_common(10))

    def get_all_analytics(self, students, skill: str = None):
        """Gather all Phase 7 components with caching"""
        cache_key = f"all_analytics_v2_{skill.lower() if skill else 'all'}"
        now = time.time()
        
        # Check cache validity
        if cache_key in _ANALYTICS_CACHE:
            cached_data, timestamp = _ANALYTICS_CACHE[cache_key]
            if (now - timestamp) < _CACHE_TTL:
                return cached_data

        # Calculate if expired or missing
        result = {
            "summary": self.get_summary(students),
            "skill_distribution": self.get_skill_distribution(students),
            "domain_distribution": self.get_domain_distribution(students),
            "project_tech": self.get_project_tech_analysis(students),
            "internship_analysis": self.get_internship_analysis(students),
            "score_distribution": self.get_score_distribution(students),
            "skill_gaps": self.get_skill_gap_analysis(students),
            "batch_distribution": self.get_batch_distribution(students),
            "branch_distribution": self.get_branch_distribution(students)
        }
        
        # Store in cache
        _ANALYTICS_CACHE[cache_key] = (result, now)
        return result
