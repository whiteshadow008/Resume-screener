import re

_SECTION_HEADERS = {
    "education": r"(?:education|academic|qualification|academics|educational\s*background)",
    "achievements": r"(?:achievements?|awards?|honors?|accomplishments|recognitions?)"
}

_GPA_RE = re.compile(
    r"(?:gpa|cgpa|grade|cumulative\s*gpa|current\s*cgpa|overall\s*gpa|score)"
    r"\s*[:\-]?\s*(\d+(?:\.\d+)?)\s*[*]?\s*(?:/\s*(?:10|4))?",
    re.IGNORECASE
)

resume_text = """
Dhanush N
EDUCATION
B.Tech- Artificial intelligence and Data Science,
Karpagam College of Engineering
CGPA : 8.7*
ACHIEVEMENT
Winners - National Level Hackathon
Winners IN AIM'25 @Infynd Hackathon
"""

sections = {}
lines = resume_text.split("\n")
current_section = "header"
current_lines = []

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
        current_lines = []
    else:
        current_lines.append(line)
sections[current_section] = "\n".join(current_lines)

print(f"Sections: {list(sections.keys())}")
print(f"Education: {sections.get('education', 'MISSING')}")
print(f"Achievements: {sections.get('achievements', 'MISSING')}")

gpa_match = _GPA_RE.search(resume_text)
if gpa_match:
    print(f"GPA Found: {gpa_match.group(1)}")
else:
    print("GPA NOT FOUND")
