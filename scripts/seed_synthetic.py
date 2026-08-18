
import random
import uuid
import json
from datetime import datetime
from sqlalchemy.orm import Session
from core.database import SessionLocal, init_db, Student, Skill, Project, Internship, RawResume, CandidatePipeline, PipelineStage, JobDescription
from core.rag import TalentKnowledgeBase

# Expanded Constants for 1000+ records
FIRST_NAMES = ["Aravind", "Deepika", "Vijay", "Nayanthara", "Dhanush", "Trisha", "Suriya", "Rashmika", "Kamal", "Rajinikanth", "Ajith", "Vikram", "Samantha", "Keerthy", "Karthi", "Sivakarthikeyan", "Anirudh", "Shreya", "Madhavan", "Arya"]
LAST_NAMES = ["Swamy", "Padukone", "Sethupathi", "Kurian", "K", "Krishnan", "Sivakumar", "Mandanna", "Haasan", "S", "Kumar", "Prabhu", "Ruth", "Suresh", "R", "Doss", "Ravichander", "Ghoshal", "Balaji", "Sayeed"]
UNIVERSITIES = ["Anna University", "IIT Madras", "Vellore Institute of Technology", "PSG College of Technology", "Amrita Vishwa", "SRMIST", "Sastra University", "NIT Trichy", "Madras Institute of Technology", "SSN College of Engineering"]
BRANCHES = ["Computer Science", "Information Technology", "Electronic Engineering", "Mechanical Engineering", "Electrical Engineering", "Data Science", "Cyber Security"]

SKINS = {
    "Web Development": ["React", "Node.js", "JavaScript", "HTML5", "CSS3", "Next.js", "Express", "MongoDB", "PostgreSQL", "TailwindCSS", "TypeScript", "Redux"],
    "Data Science": ["Python", "Pandas", "NumPy", "Scikit-Learn", "TensorFlow", "PyTorch", "SQL", "Tableau", "PowerBI", "Matplotlib", "Seaborn", "Spark"],
    "Cloud/DevOps": ["AWS", "Docker", "Kubernetes", "Terraform", "Jenkins", "Ansible", "Linux", "GCP", "Azure", "CircleCI", "Prometheus", "Grafana"],
    "App Development": ["Flutter", "React Native", "Swift", "Kotlin", "Java", "Firebase", "SQLite", "CoreML", "Retrofit", "Dagger", "Jetpack Compose"]
}

PROJECT_TEMPLATES = [
    "Build a {domain} platform for {industry}",
    "Developed a {tool}-based system to optimize {process}",
    "Real-time {domain} application using {tool}",
    "Deep Learning model for {subject} with {tool}",
    "Architecture of a scalable {domain} service",
    "Blockchain solution for {industry}",
    "Predictive analytics for {subject} using {tool}"
]

INDUSTRIES = ["E-commerce", "Healthcare", "Fintech", "Logistics", "Education", "Real Estate"]
PROCESSES = ["data ingestion", "user authentication", "supply chain", "inventory management", "customer churn", "latency"]
SUBJECTS = ["stock prices", "customer behavior", "medical images", "weather patterns", "natural language"]

def generate_synthetic_data(num_students=1000):
    init_db()
    db = SessionLocal()
    kb = TalentKnowledgeBase()
    
    print(f"--- Seeding {num_students} Synthetic Students + JDs ---")
    
    # 0. Create default JDs first
    jds = []
    for title, domain in [("Senior Full Stack Developer", "Web Development"), 
                          ("Junior Data Scientist", "Data Science"), 
                          ("Cloud Architect", "Cloud/DevOps"),
                          ("Mobile App Lead", "App Development")]:
        jd = JobDescription(
            title=title,
            company="Tech Corp International",
            description=f"Looking for an expert in {domain}. Must know {', '.join(SKINS[domain][:3])}.",
            domain=domain,
            required_skills=json.dumps(SKINS[domain][:5])
        )
        db.add(jd)
        db.flush()
        jds.append(jd)
    
    all_student_data_for_kb = []
    batch_size = 50
    
    for i in range(num_students):
        fname = random.choice(FIRST_NAMES)
        lname = random.choice(LAST_NAMES)
        name = f"{fname} {lname} {i//10}-{i%10}"
        
        target_jd = random.choice(jds)
        domain = target_jd.domain
        skills = random.sample(SKINS[domain], k=random.randint(5, 8))
        
        # 1. Create Student
        student = Student(
            name=name,
            email=f"talent_{i}_{uuid.uuid4().hex[:4]}@clg-scanner.edu",
            phone=f"+91 {random.randint(6,9)}{random.randint(100000000, 999999999)}",
            tenth_percent=round(random.uniform(75, 98), 2),
            twelfth_percent=round(random.uniform(75, 98), 2),
            current_cgpa=round(random.uniform(7.0, 9.9), 2),
            gpa=round(random.uniform(7.0, 9.9), 2),
            branch=random.choice(BRANCHES),
            batch_year=random.choice([2024, 2025, 2026, 2027]),
            active_backlogs=random.choices([0, 1, 2], weights=[90, 8, 2])[0],
            education=f"B.Tech/B.E in {random.choice(BRANCHES)}, {random.choice(UNIVERSITIES)}",
            summary=f"Experienced {domain.lower()} enthusiast. Proficient in {', '.join(skills[:4])}.",
            total_score=random.uniform(60, 98),
            github_link=f"https://github.com/{fname.lower()}{random.randint(100,999)}",
            linkedin_link=f"https://linkedin.com/in/{lname.lower()}{random.randint(100,999)}",
            created_at=datetime.utcnow()
        )
        db.add(student)
        db.flush()
        
        # 2. Create Skills
        for s_name in skills:
            db.add(Skill(
                student_id=student.id,
                name=s_name,
                category=domain,
                confidence_score=random.uniform(0.6, 0.99),
                sources=["resume", "project"]
            ))
            
        # 3. Create Projects
        for _ in range(random.randint(1, 3)):
            tpl = random.choice(PROJECT_TEMPLATES)
            title = tpl.format(domain=domain, industry=random.choice(INDUSTRIES), tool=random.choice(skills), process=random.choice(PROCESSES), subject=random.choice(SUBJECTS))
            db.add(Project(
                student_id=student.id,
                title=title,
                description=f"Developed this {domain} project using {random.choice(skills)}.",
                tools=json.dumps(random.sample(skills, k=min(4, len(skills))))
            ))
            
        # 4. Create Internship
        if random.random() > 0.4:
            db.add(Internship(
                student_id=student.id,
                company=random.choice(['Google', 'Amazon', 'Meta', 'Netflix', 'Zoho']),
                role=f"{domain} Intern",
                description=f"Interned as a {domain} specialist."
            ))
            
        # 5. Pipeline - FIXED: Added jd_id
        db.add(CandidatePipeline(
            student_id=student.id,
            jd_id=target_jd.id,
            stage=random.choice(list(PipelineStage)),
            updated_at=datetime.utcnow()
        ))
        
        # Prep for KB
        all_student_data_for_kb.append({
            "id": student.id,
            "name": name,
            "summary": student.summary,
            "skills_json": [{"name": s} for s in skills],
            "projects": [{"title": "Project", "description": "Desc"}], 
            "internships": [{"role": "Intern", "company": "Co"}]
        })
        
        if (i + 1) % batch_size == 0:
            db.commit()
            print(f"✓ Committed {i+1} profiles...")
            kb.batch_upsert_to_kb(all_student_data_for_kb)
            all_student_data_for_kb = [] 
            
    db.commit()
    print(f"--- Success: 1000 Students Seeded ---")
    db.close()

if __name__ == "__main__":
    generate_synthetic_data(1000)
