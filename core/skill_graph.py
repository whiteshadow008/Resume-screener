SKILL_HIERARCHY = {
    "AI & Machine Learning": {
        "subcategories": ["Deep Learning", "Natural Language Processing", "Computer Vision", "Reinforcement Learning"],
        "keywords": ["python", "pytorch", "tensorflow", "scikit-learn", "pandas", "numpy", "keras", "opencv", "nltk", "spacy", "huggingface", "bert", "gpt", "cnn", "rnn", "lstm", "xgboost", "lightgbm"]
    },
    "Data Science & Analytics": {
        "subcategories": ["Data Visualization", "Big Data", "Statistical Analysis"],
        "keywords": ["r", "tableau", "powerbi", "sql", "spark", "hadoop", "excel", "matplotlib", "seaborn", "plotly", "sas", "spss", "statistics", "data mining", "data engineering"]
    },
    "Web Development": {
        "subcategories": ["Frontend", "Backend", "Full Stack"],
        "keywords": ["html", "css", "javascript", "react", "angular", "vue", "nextjs", "nodejs", "express", "django", "flask", "fastapi", "spring boot", "php", "laravel", "ruby", "rails", "typescript", "sass", "tailwind"]
    },
    "Cloud & DevOps": {
        "subcategories": ["Cloud Platforms", "Infrastructure as Code", "CI/CD"],
        "keywords": ["aws", "azure", "gcp", "docker", "kubernetes", "jenkins", "terraform", "ansible", "linux", "bash", "git", "github", "gitlab", "prometheus", "grafana", "nginx"]
    },
    "Cybersecurity": {
        "subcategories": ["Ethical Hacking", "Network Security", "Application Security"],
        "keywords": ["wireshark", "metasploit", "nmap", "encryption", "firewall", "ids", "ips", "penetration testing", "siem", "vulnerability assessment"]
    },
    "Mobile Development": {
        "subcategories": ["iOS", "Android", "Cross-platform"],
        "keywords": ["swift", "kotlin", "java", "flutter", "react native", "objective-c", "dart", "xamarin"]
    }
}

def map_skill_to_category(skill_name):
    skill_lower = skill_name.lower()
    for category, details in SKILL_HIERARCHY.items():
        if skill_lower in [k.lower() for k in details["keywords"]]:
            return category
        for sub in details["subcategories"]:
            if skill_lower == sub.lower():
                return category
    return "Other"

def get_skill_confidence(skill_name, resume_text, projects, internships):
    """
    Calculate confidence based on evidence in projects and internships.
    """
    confidence = 0.5  # Base confidence if it's just in the skills list
    skill_lower = skill_name.lower()
    
    # Check in projects
    for project in projects:
        if not isinstance(project, dict): continue
        desc = project.get("description", "").lower()
        tools = [t.lower() for t in project.get("tools", []) if isinstance(t, str)]
        if skill_lower in desc or skill_lower in tools:
            confidence += 0.2
            
    # Check in internships
    for internship in internships:
        if not isinstance(internship, dict): continue
        if skill_lower in internship.get("description", "").lower():
            confidence += 0.2
            
    # Check in overall text context (more mentions = higher confidence)
    mentions = resume_text.lower().count(skill_lower)
    if mentions > 3:
        confidence += 0.1
        
    return min(1.0, confidence)
