# ============================================================
# VM JD Matcher – Phase 1 (PyCharm Version with Resume + JD .docx)
# Author: Valarmathi Ganessin (with Copilot guidance)
# Purpose: Validate resume vs JD similarity, skill overlap, gaps, and summary
# ============================================================

import docx, re
from sentence_transformers import SentenceTransformer, util

# --- Read .docx File ---
def read_docx(file):
    doc = docx.Document(file)
    full_text = []
    for para in doc.paragraphs:
        t = para.text.strip()
        if t:
            full_text.append(t)
    return "\n".join(full_text)

# --- Set File Paths ---
resume_filename = r"C:\Users\valarsri\Downloads\VM DATA SCIENTIST (2).docx"
jd_filename = r"C:\Users\valarsri\Downloads\_JD.docx"

resume_text = read_docx(resume_filename)
jd_text = read_docx(jd_filename)

print("=== Resume Preview (first 500 chars) ===")
print(resume_text[:500])

print("\n=== JD Preview (first 500 chars) ===")
print(jd_text[:500])

# --- Skills Dictionary (expanded) ---
skills = {
    "python": ["python"],
    "sql": ["sql", "sql server", "structured query language"],
    "statistics": ["statistics", "statistical", "statistical models", "hypothesis testing", "statistical inference"],
    "eda": ["eda", "exploratory data analysis"],
    "numpy": ["numpy"],
    "pandas": ["pandas"],
    "scikit-learn": ["scikit-learn", "sklearn"],
    "torch": ["torch", "pytorch"],
    "tensorflow": ["tensorflow"],
    "scipy": ["scipy"],
    "feature engineering": ["feature engineering"],
    "ab testing": ["a/b testing", "ab testing", "experimentation", "split test"],
    "mixpanel": ["mixpanel"],
    "product analytics": ["product analytics", "product metrics", "feature adoption"],
    "gaming analytics": ["gaming", "game economy", "matchmaking", "player behavior", "game balancing"],
    "power bi": ["power bi", "powerbi"],
    "dashboarding": ["dashboard", "dashboards", "reporting"],
    "nlp": ["nlp", "natural language processing"],
    "cloud": ["aws", "azure", "gcp", "cloud"],
}

def normalize(text):
    return re.sub(r"[^a-z0-9+ ]", " ", text.lower())

def extract_skills(text, skills_dict):
    text_norm = normalize(text)
    present = []
    for skill, variants in skills_dict.items():
        for v in variants:
            if v in text_norm:
                present.append(skill)
                break
    return sorted(set(present))

def fmt_list(items):
    return ", ".join(items) if items else "None"

# --- Role Input ---
print("\nAre you a recruiter or a jobseeker? Type 'recruiter' or 'jobseeker' (or just 'r'/'j'). Type 'q' to quit:")
role_input = input().strip().lower()

if role_input in ["recruiter", "r"]:
    role = "recruiter"
elif role_input in ["jobseeker", "j"]:
    role = "jobseeker"
elif role_input in ["quit", "q"]:
    print("\nThank you for using VM JD Matcher 💙")
    exit()
else:
    print("\nInvalid input. Please type either 'r' for recruiter, 'j' for jobseeker', or 'q' to quit.")
    exit()

# --- Match Score ---
embed_model = SentenceTransformer("all-MiniLM-L6-v2")
emb_resume = embed_model.encode(resume_text, convert_to_tensor=True)
emb_jd = embed_model.encode(jd_text, convert_to_tensor=True)
cos_sim = float(util.cos_sim(emb_resume, emb_jd)[0][0])
match_score = round((cos_sim + 1) / 2 * 100, 2)

# --- Skills ---
resume_skills = extract_skills(resume_text, skills)
jd_skills = extract_skills(jd_text, skills)
overlap_skills = sorted(set(jd_skills) & set(resume_skills))
missing_skills = sorted(set(jd_skills) - set(resume_skills))

# --- Results ---
print("\n=== VM JD Matcher Results ===")
print(f"Match Score: {match_score}%")
print("Overlap Skills:", fmt_list(overlap_skills))
print("Missing Skills:", fmt_list(missing_skills))

if role == "recruiter":
    print("\n--- Recruiter Summary ---")
    print(f"Candidate shows {match_score}% alignment with the role.")
    print("Strengths:")
    print(f"- Technical match on: {fmt_list(overlap_skills)}")
    print("- Demonstrated delivery across multiple industries")
    print("Gaps:")
    print(f"- Missing: {fmt_list(missing_skills)}")
    print("Justification:")
    print("- Score reflects semantic alignment, not just keywords.")
    print("- Resume emphasizes broad domains; JD is gaming-focused.")
    print("- Adding Mixpanel, A/B testing, and game analytics would improve fit.")

elif role == "jobseeker":
    print("\n--- Jobseeker Guidance ---")
    print(f"Your resume matches {match_score}% of the job description.")
    print("What you did well:")
    print(f"- Skills matched: {fmt_list(overlap_skills)}")
    print("What to improve:")
    print(f"- Add or highlight: {fmt_list(missing_skills)}")
    print("Why your score isn't 100%:")
    print("- JD emphasizes gaming-specific tools and experimentation.")
    print("- Resume focuses on general data science across industries.")
    print("Next steps:")
    print("- Tailor resume bullets to include Mixpanel, A/B testing, and player behavior analytics.")
    print("- Use JD language in project descriptions to raise alignment.")
