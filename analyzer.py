# analyzer.py
"""
This module serves as the core analysis engine for the BoostMyCV application.
It orchestrates a sophisticated, multi-stage hybrid AI pipeline that leverages
rule-based systems, traditional NLP models (SpaCy, Sentence Transformers), and a
large language model (Google Gemini) to provide a comprehensive resume analysis.
"""

import re
import json
from typing import Dict, List, Tuple, Optional

import streamlit as st
import spacy
from sentence_transformers import SentenceTransformer, util
import google.generativeai as genai

# --- API and Model Configuration ---
GEMINI_API_KEY = "AIzaSyCz0Uk-tBaTQ6jBxBb3KAmK-xfpfa3PNBY" 

try:
        genai.configure(api_key=GEMINI_API_KEY)
except Exception as e:
    st.error(f"Error configuring Gemini API: {e}")
    GEMINI_API_KEY = None

@st.cache_resource(show_spinner=False)
def load_models():
    """Loads all models once and caches them."""
    spacy_model, gemini_model, sentence_transformer = None, None, None
    try:
        spacy_model = spacy.load("en_core_web_sm")
    except OSError:
        st.error("SpaCy model not found. Please run 'python -m spacy download en_core_web_sm'")
    
    if GEMINI_API_KEY:
        try:
            gemini_model = genai.GenerativeModel('gemini-1.5-flash-latest')
        except Exception as e:
            st.error(f"Could not load Gemini model. Error: {e}")

    try:
        sentence_transformer = SentenceTransformer('paraphrase-MiniLM-L6-v2')
    except Exception as e:
        st.error(f"Failed to load SentenceTransformer model: {e}")
        
    return spacy_model, gemini_model, sentence_transformer

# --- API and Model Configuration ---
nlp, gemini_model, model = load_models()


# --- Stage 1: Rule-Based Analysis Functions ---
# Data structures for the rule-based system.
SECTION_ALIASES: Dict[str, List[str]] = {
    "education": [
        "education", "educational background", "academic background", "qualifications",
        "academic qualifications", "degrees", "academics", "scholastics", "education & training",
        "training & education", "academia"
    ],
    "experience": [
        "experience", "work experience", "professional experience", "employment history",
        "career history", "work history", "professional background", "employment", "career",
        "work", "relevant experience", "industry experience"
    ],
    "skills": [
        "skills", "technical skills", "core competencies", "competencies", "expertise",
        "proficiencies", "technologies", "tools", "tech stack", "stack", "skills & tools"
    ],
    "projects": ["projects", "selected projects", "personal projects", "academic projects"],
    "summary": ["summary", "professional summary", "profile", "objective", "about"],
    "certifications": ["certifications", "licenses", "certs"],
}

ALIAS_TO_CANON: Dict[str, str] = {}
for canon, aliases in SECTION_ALIASES.items():
    for a in aliases:
        ALIAS_TO_CANON[a.lower()] = canon

NON_HEAD_WORDS = {"details", "information", "contact", "references"}

# ---------- Domain Map ----------
DOMAIN_MAP: Dict[str, Dict[str, List[str]]] = {
    "technology": {
        "wordpress developer": ["wordpress", "themes", "plugins", "php", "gutenberg", "elementor", "woocommerce", "cpanel", "hosting"],
        "backend developer": ["python", "java", "node", "spring", "django", "flask", "api", "microservices", "sql", "nosql", "database", "rest", "graphql", "backend", "server-side"],
        "frontend developer": ["react", "angular", "vue", "html", "css", "javascript", "typescript", "ui", "ux", "responsive design", "sass", "webpack", "babel"],
        "full stack developer": ["mern", "mean", "lamp", "full stack", "frontend", "backend", "devops", "sql", "javascript", "node.js"],
        "data scientist": ["machine learning", "deep learning", "tensorflow", "pandas", "numpy", "statistics", "ai", "r", "python", "scikit-learn", "data mining", "predictive modeling"],
        "devops engineer": ["aws", "azure", "docker", "kubernetes", "ci/cd", "terraform", "cloud", "linux", "jenkins", "ansible", "monitoring", "gitops"],
        "cybersecurity analyst": ["cybersecurity", "network security", "firewall", "vulnerability assessment", "malware", "incident response", "threat analysis", "splunk"],
        "mobile developer": ["ios", "android", "swift", "kotlin", "react native", "flutter", "mobile apps", "xcode", "android studio"],
    },
    "business": {
        "business analyst": ["requirements", "stakeholder", "process improvement", "gap analysis", "agile", "scrum", "business case", "data analysis", "reporting"],
        "project manager": ["scrum", "agile", "pmp", "kanban", "project plan", "milestones", "jira", "trello", "budget management", "risk assessment"],
        "marketing specialist": ["seo", "social media", "branding", "campaigns", "content", "digital marketing", "google analytics", "email marketing", "ppc", "market research"],
        "finance analyst": ["budgeting", "forecasting", "financial analysis", "roi", "revenue", "financial modeling", "excel", "accounting", "risk management", "investment"],
        "human resources": ["hr", "recruitment", "employee relations", "onboarding", "benefits", "compensation", "payroll", "hris"],
        "sales manager": ["sales", "crm", "customer relationship management", "revenue growth", "b2b", "b2c", "lead generation", "negotiation"],
    },
    "healthcare": {
        "nurse": ["nurse", "patient care", "icu", "er", "registered nurse", "rn", "acls", "bls", "patient assessment", "clinical skills", "electronic health records"],
        "doctor": ["physician", "doctor", "surgery", "clinic", "hospital", "patient diagnosis", "treatment plans", "medical license", "specialty"],
        "pharmacist": ["pharmacy", "pharmacist", "medication", "dispensing", "patient counseling", "drug interaction", "compounding"],
        "physical therapist": ["physical therapy", "rehabilitation", "patient mobility", "injury recovery", "musculoskeletal", "kinesiology"],
    },
    "education": {
        "teacher": ["teacher", "curriculum", "lesson plan", "students", "classroom", "student engagement", "pedagogy", "grading", "parent communication"],
        "professor": ["professor", "research", "university", "lecturer", "academic", "publications", "thesis", "phd", "tenure-track"],
        "school administrator": ["principal", "dean", "school management", "staff supervision", "budgeting", "enrollment", "student services"],
        "special child educator": ["special education", "iep", "individualized education program", "differentiated instruction", "inclusive classroom", "autism", "adhd", "behavior management", "learning disabilities", "special needs", "ece", "early childhood education"],
    },
    "creative": {
        "graphic designer": ["photoshop", "illustrator", "indesign", "graphic design", "brand identity", "typography", "adobe creative suite", "layout"],
        "ux/ui designer": ["ui", "ux", "figma", "sketch", "user research", "wireframing", "prototyping", "usability testing", "interaction design"],
        "copywriter": ["copywriting", "content creation", "seo content", "blog posts", "web content", "editing", "proofreading", "marketing copy"],
    },
    "finance": {
        "accountant": ["accounting", "financial statements", "gaap", "tax preparation", "auditing", "bookkeeping", "quickbooks", "sap"],
        "investment banker": ["investment banking", "mergers and acquisitions", "m&a", "valuation", "financial modeling", "equity research", "deal flow"],
    },
    "legal": {
        "lawyer": ["law", "legal research", "litigation", "jurisprudence", "court proceedings", "legal counsel", "case management"],
        "paralegal": ["paralegal", "legal documents", "case summaries", "client interviews", "court filings", "legal administration"],
    },
    "engineering": {
        "mechanical engineer": ["mechanical engineering", "cad", "solidworks", "thermodynamics", "product design", "prototyping", "machinery", "robotics"],
        "civil engineer": ["civil engineering", "autocad", "infrastructure", "construction", "site management", "structural analysis", "surveying"],
        "electrical engineer": ["electrical engineering", "circuit design", "pspice", "matlab", "power systems", "electronics", "telecommunications"],
    },
    "hospitality": {
        "hotel manager": ["hotel management", "front office", "guest services", "reservations", "hospitality operations", "revenue management"],
        "event planner": ["event planning", "event coordination", "budget management", "vendor relations", "logistics", "conferences", "weddings"],
        "travel agent": ["travel agency", "itinerary planning", "customer service", "booking", "reservations", "travel packages"],
        "tour guide": ["tour guide", "customer service", "itinerary", "local history", "cultural knowledge", "group management"],
    }
}


def _normalize_text(text: str) -> str:
    if not text:
        return ""
    lines: List[str] = []
    for raw in text.splitlines():
        s = ' '.join(raw.strip().split())
        lines.append(s)
    norm_lines: List[str] = []
    prev_blank = False
    for ln in lines:
        is_blank = (ln == "")
        if is_blank and prev_blank:
            continue
        norm_lines.append(ln)
        prev_blank = is_blank
    return "\n".join(norm_lines).strip()


def _build_line_offsets(text: str) -> List[int]:
    offsets = []
    pos = 0
    for ln in text.splitlines(True):
        offsets.append(pos)
        pos += len(ln)
    return offsets


def _canonical_from_heading(h: str) -> Optional[str]:
    base = re.sub(r"[^A-Za-z &]", "", h).strip().lower()
    base = re.sub(r"\s+", " ", base)
    if not base or base in NON_HEAD_WORDS:
        return None
    if base in ALIAS_TO_CANON:
        return ALIAS_TO_CANON[base]
    for alias, canon in ALIAS_TO_CANON.items():
        if alias in base:
            return canon
    return None


def _find_headings(text: str) -> List[Tuple[int, str]]:
    headings: List[Tuple[int, str]] = []
    lines = text.splitlines()
    pat = re.compile(r"^(?:[\u2022\-\*\d\.\)]+\s*)?(?P<h>[A-Za-z][A-Za-z &/]{1,58})\s*:?$")
    for i, ln in enumerate(lines):
        if len(ln) > 80:
            continue
        m = pat.match(ln)
        if not m:
            continue
        h = m.group('h').strip()
        canon = _canonical_from_heading(h)
        if not canon:
            continue
        if headings and headings[-1][1] == canon:
            continue
        headings.append((i, canon))
    return headings


def extract_sections(text: str, max_chars_per_section: int = 4000) -> Dict[str, str]:
    """
    Extracts key sections (Education, Experience, Skills) from the resume text.
    It uses a primary strategy of finding capitalized headings via regex and falls
    back to a keyword search if no distinct headings are found.

    Args:
        text: The cleaned resume text.
        max_chars_per_section: A limit to prevent sections from bleeding into each other.

    Returns:
        Dict[str, str]: A dictionary with canonical section names as keys and their content as values.
    """
    sections: Dict[str, str] = {k: "" for k in SECTION_ALIASES}
    if not text:
        return sections
    norm = _normalize_text(text)
    lines = norm.splitlines(True)
    offsets = _build_line_offsets(norm)

    heads = _find_headings(norm)
    if heads:
        for idx, (line_idx, canon) in enumerate(heads):
            start = offsets[line_idx] + len(lines[line_idx])
            if idx + 1 < len(heads):
                next_line_idx = heads[idx + 1][0]
                end = offsets[next_line_idx]
            else:
                end = len(norm)
            span_text = norm[start:end].strip()
            if span_text:
                sections[canon] = span_text[:max_chars_per_section].strip()
        for canon in ("education", "experience", "skills"):
            if not sections.get(canon):
                sections[canon] = _keyword_window(norm, SECTION_ALIASES[canon], max_chars_per_section)
        return sections

    for canon in ("education", "experience", "skills"):
        sections[canon] = _keyword_window(norm, SECTION_ALIASES[canon], max_chars_per_section)
    return sections


def _keyword_window(text: str, keywords: List[str], max_chars: int) -> str:
    tl = text.lower()
    best_idx = -1
    for kw in keywords:
        i = tl.find(kw.lower())
        if i != -1 and (best_idx == -1 or i < best_idx):
            best_idx = i
    if best_idx == -1:
        return ""
    end = min(best_idx + max_chars, len(text))
    return text[best_idx:end].strip()


# ---------- Contact info ----------
def extract_contact_info(text: str) -> Dict[str, str]:
    contact_info: Dict[str, str] = {}
    if not text:
        return contact_info
    email_pattern = r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
    emails = re.findall(email_pattern, text)
    if emails:
        contact_info['email'] = emails[0]
    phone_pattern = r"(?:(?:\+|00)\d{1,3}[\s.-]?)?(?:\(?\d{2,4}\)?[\s.-]?){2,4}\d{3,4}"
    phones = re.findall(phone_pattern, text)
    if phones:
        phone = max(phones, key=len)
        phone = re.sub(r"\s+", " ", phone).strip()
        contact_info['phone'] = phone
    return contact_info

# --- Contextual Domain Detection ---
def detect_domain_with_rules(full_text: str, sections: Dict[str, str]) -> Tuple[str, str]:
    """
    Performs rule-based domain detection with contextual weighting.
    Keywords found in the 'experience' section are weighted more heavily than
    those in the 'skills' section. A large bonus is given for finding job titles.

    Args:
        full_text: The entire resume text.
        sections: The dictionary of extracted sections.

    Returns:
        Tuple[str, str]: The detected primary domain and specific subdomain.
    """
    if not full_text:
        return "general", "general"

    EXPERIENCE_WEIGHT = 3.0
    SKILLS_WEIGHT = 1.0
    JOB_TITLE_BONUS = 10.0

    subdomain_scores: Dict[str, float] = {}
    experience_text = sections.get("experience", "").lower()
    skills_text = sections.get("skills", "").lower()

    for domain, sub_domains in DOMAIN_MAP.items():
        for sub_domain, keywords in sub_domains.items():
            score = 0
            if experience_text:
                if sub_domain in experience_text:
                    score += JOB_TITLE_BONUS
                hits = sum(1 for kw in keywords if kw in experience_text)
                score += hits * EXPERIENCE_WEIGHT
            
            if skills_text:
                hits = sum(1 for kw in keywords if kw in skills_text)
                score += hits * SKILLS_WEIGHT
            
            if score > 0:
                subdomain_scores[sub_domain] = score

    if not subdomain_scores:
        return "general", "general"
    
    best_subdomain = max(subdomain_scores, key=subdomain_scores.get)
    
    best_domain = "general"
    for domain, sub_domains in DOMAIN_MAP.items():
        if best_subdomain in sub_domains:
            best_domain = domain
            break
            
    return best_domain, best_subdomain


# ---------- Layout score ----------
def layout_score(text: str) -> Tuple[int, List[str]]:
    if not text:
        return 0, ["❌ No text found (0)"]
    score = 0
    breakdown: List[str] = []
    word_count = len(text.split())
    if word_count > 300:
        score += 10; breakdown.append(f"✔️ Resume has {word_count} words (>300) (+10)")
    elif word_count > 150:
        score += 5; breakdown.append(f"⚠️ Resume has {word_count} words (150-300) (+5)")
    else:
        breakdown.append(f"❌ Resume too short ({word_count} words) (0)")
    if any(b in text for b in ["•", "▪", "▫", "◦", "‣", "-", "*"]):
        score += 8; breakdown.append("✔️ Bullet points detected (+8)")
    else:
        breakdown.append("❌ No bullet points found (0)")
    common_sections = ["education", "experience", "skills", "summary", "objective", "projects"]
    found_sections = [s for s in common_sections if s in text.lower()]
    if len(found_sections) >= 3:
        score += 12; breakdown.append(f"✔️ Multiple sections found: {', '.join(found_sections)} (+12)")
    elif len(found_sections) >= 1:
        score += 6; breakdown.append(f"⚠️ Some sections found: {', '.join(found_sections)} (+6)")
    else:
        breakdown.append("❌ No recognizable sections (0)")
    return score, breakdown

# ---------- Similarity ----------
@st.cache_resource(show_spinner=False)
def compute_similarity(text1: str, text2: str) -> float:
    """
    Calculates the semantic similarity between two text strings.

    This function uses a pre-trained Sentence Transformer model to convert each text
    into a numerical vector (embedding) and then computes the cosine similarity
    between them to determine how similar they are in meaning.

    Args:
        text1 (str): The first text string (e.g., the resume).
        text2 (str): The second text string (e.g., a job description).

    Returns:
        float: A similarity score between -1.0 and 1.0, where 1.0 indicates
               a strong semantic match.
    """
    
    if not model or not text1 or not text2:
        return 0.0
    try:
        text1, text2 = text1[:2000], text2[:2000]
        emb1 = model.encode(text1, convert_to_tensor=True)
        emb2 = model.encode(text2, convert_to_tensor=True)
        sim = util.cos_sim(emb1, emb2)
        return sim.item()
    except Exception:
        return 0.0

# ---------- Suggestions ----------
def suggest_improvements_with_rules(domain: str, subdomain: str, sections: Dict[str, str]) -> List[str]:
    suggestions: List[str] = []
    if not sections.get("education"):
        suggestions.append("❌ Add an Education section with degrees and institutions.")
    if not sections.get("experience"):
        suggestions.append("❌ Add detailed Work Experience with roles and measurable achievements.")
    if not sections.get("skills"):
        suggestions.append("❌ Add a Skills section listing technical or soft skills.")

    domain_suggestions = {
        "technology": {
            "backend developer": [
                "✔️ Include API design and database optimization experience.",
                "✔️ Highlight scalability and performance improvements.",
                "✔️ Quantify impact: 'Reduced API response time by 30%.'"
            ],
            "frontend developer": [
                "✔️ Add portfolio or GitHub links with UI/UX projects.",
                "✔️ Mention frameworks and performance optimizations.",
                "✔️ Quantify impact: 'Improved page load speed by 2 seconds.'"
            ],
            "full stack developer": [
                "✔️ Highlight both front-end and back-end skills in a balanced way.",
                "✔️ Mention your experience with database design and API development.",
                "✔️ Showcase a complete project from ideation to deployment."
            ],
            "wordpress developer": [
                "✔️ Mention specific experience with popular themes and builders (e.g., Elementor, Divi).",
                "✔️ Highlight security practices and site speed optimization.",
                "✔️ Include examples of custom plugin or theme development."
            ],
            "data scientist": [
                "✔️ Add ML projects with accuracy metrics.",
                "✔️ Mention datasets, tools (Pandas, TensorFlow), and visualization skills.",
                "✔️ Quantify results: 'Increased model prediction accuracy to 95%.'"
            ],
            "devops engineer": [
                "✔️ List CI/CD tools and cloud platforms.",
                "✔️ Highlight automation scripts and scaling experience.",
                "✔️ Quantify efficiency: 'Automated deployment pipeline, reducing release time by 50%.'"
            ],
            "cybersecurity analyst": [
                "✔️ Mention experience with specific security tools and software (e.g., Splunk, Wireshark).",
                "✔️ Describe incident response procedures you've implemented or participated in.",
                "✔️ List relevant certifications (e.g., CompTIA Security+, CISSP)."
            ],
            "mobile developer": [
                "✔️ Provide links to apps you've published on the App Store or Google Play.",
                "✔️ Mention the specific mobile development frameworks you're proficient in.",
                "✔️ Highlight your experience with performance optimization for mobile devices."
            ],
        },
        "business": {
            "business analyst": [
                "✔️ Describe requirements gathering and stakeholder collaboration.",
                "✔️ Include examples of process improvements.",
                "✔️ Quantify impact: 'Identified inefficiencies that saved $50k annually.'"
            ],
            "project manager": [
                "✔️ Mention Agile/Scrum methodologies and tools used.",
                "✔️ Add project size, budget, and delivery metrics.",
                "✔️ Quantify results: 'Delivered project 2 weeks ahead of schedule and 10% under budget.'"
            ],
            "marketing specialist": [
                "✔️ Use key metrics like conversions, CTR, and ROI.",
                "✔️ Mention specific campaigns and your role in their success.",
                "✔️ List social media platforms and analytics tools you have used."
            ],
            "finance analyst": [
                "✔️ Highlight experience with financial modeling and valuation techniques.",
                "✔️ Mention specific software like Bloomberg, Excel, or Python for analysis.",
                "✔️ Quantify impact: 'Developed a forecast model that improved budget accuracy by 15%.'"
            ],
            "human resources": [
                "✔️ Describe the size of the team or organization you've supported.",
                "✔️ Highlight experience with HRIS platforms and compliance.",
                "✔️ Mention any specific HR-related projects or initiatives you led."
            ],
            "sales manager": [
                "✔️ Quantify your sales achievements using numbers and percentages.",
                "✔️ Mention the CRM systems you are familiar with.",
                "✔️ Highlight your team management and training experience."
            ],
        },
        "healthcare": {
            "nurse": [
                "✔️ Add patient volume or departments worked in.",
                "✔️ Mention certifications (BLS, ACLS).",
                "✔️ Describe your patient care responsibilities and clinical skills."
            ],
            "doctor": [
                "✔️ Mention your medical specialization and any research or publications.",
                "✔️ Detail your experience with patient diagnosis and treatment.",
                "✔️ List affiliations with hospitals or clinics."
            ],
            "pharmacist": [
                "✔️ Highlight experience with medication therapy management.",
                "✔️ Mention specific pharmacy software you've used.",
                "✔️ Describe your patient counseling and drug compounding skills."
            ],
            "physical therapist": [
                "✔️ Mention your patient caseload and the types of conditions you treat.",
                "✔️ Highlight your expertise in specific rehabilitation techniques.",
                "✔️ List relevant certifications and licenses."
            ],
        },
        "education": {
            "teacher": [
                "✔️ Mention grade levels, subjects taught, and improvements in student outcomes.",
                "✔️ Add curriculum development or teaching certifications.",
                "✔️ Quantify impact: 'Improved student test scores by an average of 10 points.'"
            ],
            "professor": [
                "✔️ Highlight your research focus and list key publications.",
                "✔️ Mention the courses you've taught and the size of your classes.",
                "✔️ Describe any grants or funding you've secured."
            ],
            "school administrator": [
                "✔️ Quantify improvements in school metrics like attendance or test scores.",
                "✔️ Describe your experience with budget management and staff development.",
                "✔️ Mention any successful programs or policies you've implemented."
            ],
            "special child educator": [
                "✔️ Specify the types of special needs you have experience with (e.g., autism, ADHD, learning disabilities).",
                "✔️ Describe your experience with Individualized Education Programs (IEPs) and the tools you used to implement them.",
                "✔️ Highlight any relevant certifications or training in special education."
            ]
        },
        "creative": {
            "graphic designer": [
                "✔️ Include a link to your online portfolio.",
                "✔️ List your proficiency in specific design software and tools.",
                "✔️ Describe your experience with various design projects (e.g., logo design, marketing materials)."
            ],
            "ux/ui designer": [
                "✔️ Provide a link to your portfolio with case studies.",
                "✔️ Mention your experience with user research methods and prototyping.",
                "✔️ Describe how your design decisions led to a better user experience."
            ],
            "copywriter": [
                "✔️ Include a portfolio or links to published work.",
                "✔️ Mention specific metrics like engagement rates or conversions from your copy.",
                "✔️ Highlight your experience writing for different channels (e.g., web, email, social media)."
            ],
        },
        "finance": {
            "accountant": [
                "✔️ Mention specific accounting software you're proficient in.",
                "✔️ Describe your experience with financial reporting and auditing.",
                "✔️ Highlight your knowledge of GAAP or other regulatory standards."
            ],
            "investment banker": [
                "✔️ Quantify the value of deals you've worked on.",
                "✔️ Describe your experience with financial modeling and valuation.",
                "✔️ Mention the industries you specialize in."
            ],
        },
        "legal": {
            "lawyer": [
                "✔️ Mention your areas of practice and specific case experience.",
                "✔️ Describe your experience with legal research and drafting documents.",
                "✔️ Highlight your trial or negotiation skills."
            ],
            "paralegal": [
                "✔️ Mention the types of legal documents you prepare.",
                "✔️ Describe your experience with case management and client interviews.",
                "✔️ List your proficiency in legal research tools like Westlaw or LexisNexis."
            ],
        },
        "engineering": {
            "mechanical engineer": [
                "✔️ Mention your experience with CAD software (e.g., SolidWorks, AutoCAD).",
                "✔️ Quantify the scale of your projects (e.g., project budget, size of team).",
                "✔️ Describe your role in the full product lifecycle, from design to manufacturing."
            ],
            "civil engineer": [
                "✔️ Highlight your experience with construction project management.",
                "✔️ List specific software used for structural analysis or surveying.",
                "✔️ Mention the types of projects you've worked on (e.g., bridges, buildings, roads)."
            ],
            "electrical engineer": [
                "✔️ Describe your experience with circuit design and testing.",
                "✔️ Mention any specific hardware or software platforms you've worked with.",
                "✔️ Highlight your knowledge of power systems, robotics, or telecommunications."
            ],
        },
        "hospitality": {
            "hotel manager": [
                "✔️ Highlight your experience with guest services and operations management.",
                "✔️ Mention any property management systems (PMS) you've used.",
                "✔️ Quantify your impact on guest satisfaction or revenue."
            ],
            "event planner": [
                "✔️ Describe your experience with various types of events (e.g., corporate, weddings).",
                "✔️ Mention your skills in budget management and vendor relations.",
                "✔️ Quantify the number of attendees or the budget for an event you managed."
            ],
            "travel agent": [
                "✔️ Highlight your experience with itinerary planning and customer service.",
                "✔️ Mention any travel booking systems you're proficient in.",
                "✔️ Describe your knowledge of popular travel destinations and packages."
            ],
            "tour guide": [
                "✔️ Mention the types of tours you lead and your knowledge of local history.",
                "✔️ Highlight your customer service skills and ability to manage groups.",
                "✔️ Describe any languages you speak or certifications you hold."
            ],
        }
    }

    if domain in domain_suggestions and subdomain in domain_suggestions[domain]:
        suggestions.extend(domain_suggestions[domain][subdomain])

    suggestions.append("✔️ Use strong action verbs (Led, Built, Achieved).")
    suggestions.append("✔️ Keep formatting consistent with bullet points and aligned dates.")
    return suggestions

# ---------- Section Validator ----------
def _validate_section_content(text: str, section_type: str) -> bool:
    if not text or not nlp:
        return True
    doc = nlp(text)
    if section_type == "education":
        action_verbs = {'led', 'managed', 'developed', 'created', 'implemented', 'achieved', 'designed', 'built'}
        found_verbs = sum(1 for token in doc if token.pos_ == "VERB" and token.lemma_.lower() in action_verbs)
        return found_verbs < 3
    elif section_type == "experience":
        action_verbs = {'led', 'managed', 'developed', 'created', 'implemented', 'achieved', 'designed', 'built', 'optimized', 'reduced'}
        found_verbs = sum(1 for token in doc if token.pos_ == "VERB" and token.lemma_.lower() in action_verbs)
        return found_verbs > 0
    return True


# ---------- Analyze Resume ----------
@st.cache_resource(show_spinner=False)
def _analyze_with_rules(text: str) -> Dict:
    """
    Encapsulates the entire rule-based analysis pipeline into a single function.
    This serves as the "first draft" analysis for the main orchestrator.

    Args:
        text: The full resume text.

    Returns:
        Dict: A dictionary containing the complete rule-based analysis results.
    """
    """Internal function to run the complete rule-based analysis."""
    sections = extract_sections(text)
    contact_info = extract_contact_info(text)
    domain, subdomain = detect_domain_with_rules(text, sections)
    layout_val, layout_fb = layout_score(text)
    suggestions = suggest_improvements_with_rules(domain, subdomain, sections)
    score = layout_val + (20 if sections.get("education") else 0) + (25 if sections.get("experience") else 0)
    
    return {
        "score": min(score, 100), "layout_score": layout_val, "layout_breakdown": layout_fb,
        "domain": domain, "subdomain": subdomain,
        "education": sections.get("education", ""), "experience": sections.get("experience", ""),
        "skills": sections.get("skills", ""), "contact_info": contact_info,
        "word_count": len(text.split()), "suggestions": suggestions
    }

# --- Stage 2: LLM-Powered Refinement ---

def refine_analysis_with_gemini(initial_analysis: Dict, full_text: str) -> Dict:
    """
    Takes the rule-based analysis and enhances it with the Gemini LLM.
    This function acts as an "expert reviewer," validating the initial findings
    and adding new qualitative insights.

    Args:
        initial_analysis: The dictionary output from the `_analyze_with_rules` function.
        full_text: The complete resume text.

    Returns:
        Dict: A dictionary with the LLM's refined analysis and new insights.
    """    
    
    if not gemini_model: return {}
    
    # Create a copy to avoid sending the full suggestion list, which can be large
    analysis_for_prompt = initial_analysis.copy()
    analysis_for_prompt['suggestions'] = analysis_for_prompt['suggestions'][:2] # Send only first 2 for context

    initial_analysis_json = json.dumps(analysis_for_prompt, indent=2)
    
    prompt = f"""
    You are an expert career coach reviewing a resume analysis. An automated system performed a preliminary analysis. Your task is to review, validate, and enhance it.

    PRELIMINARY ANALYSIS (JSON):
    ---
    {initial_analysis_json}
    ---

    FULL RESUME TEXT:
    ---
    {full_text[:4000]}
    ---

    YOUR TASKS:

    1.  **Validate Domain:** Review the detected `subdomain`. Is it accurate? If not, provide the correct one, make sure its a specific subdomiain rather than just a general domain.
    2.  **Qualitative Feedback:** Write a paragraph long qualitative summary of the resume's strengths and weaknesses.
    3.  **Enhance Suggestions:** Review the preliminary `suggestions`. Rewrite them to be more impactful and add 3 new, highly personalized suggestions that the automated system missed for correctly identified domain.
   

    INSTRUCTIONS:
    You must not mention if about the detected domain if it is mis-identified, if the rule-based domain detection makes a mistake, use your intelligence to make everything about correct domain.
    You MUST respond with ONLY a valid JSON object with the following keys: "validated_subdomain" (string), "qualitative_summary" (string), "enhanced_suggestions" (list of strings).
    """

    try:
        response = gemini_model.generate_content(prompt)
        json_response = response.text.strip().replace("```json", "").replace("```", "")
        return json.loads(json_response)
    except Exception as e:
        print(f"Error during Gemini refinement: {e}")
        return {}


# --- Main Orchestrator ---
@st.cache_resource(show_spinner=False)
def analyze_resume(text: str) -> Dict:
    """
    Orchestrates the full "Analysis and Refinement" pipeline.
    
    This function controls the flow of the analysis:
    1. Runs the fast, local rule-based analysis.
    2. Passes those results to the Gemini LLM for expert review and enhancement.
    3. Integrates the results into a final, comprehensive output.

    Args:
        text: The raw resume text.

    Returns:
        Dict: The final, hybrid analysis result.
    """    
    
    if not text: return {}

    # Stage 1: Perform initial rule-based analysis.
    st.write("⚙️ Stage 1: Performing initial rule-based analysis...")
    initial_result = _analyze_with_rules(text)

    # Stage 2: Engage LLM for expert review and enhancement.
    st.write("🧠 Stage 2: Engaging LLM for expert review and enhancement...")
    gemini_refinement = refine_analysis_with_gemini(initial_result, text)


    # Stage 3: Integrate the results, prioritizing the LLM's refinements.
    final_result = initial_result.copy()
    if gemini_refinement:
        st.write(" Integration complete!")
        st.markdown("---")
        final_result['subdomain'] = gemini_refinement.get('validated_subdomain', initial_result['subdomain'])
        final_result['suggestions'] = gemini_refinement.get('enhanced_suggestions', initial_result['suggestions'])
        final_result['qualitative_summary'] = gemini_refinement.get('qualitative_summary', "")
    else:
        st.write("⚠️ LLM refinement not available. Displaying rule-based results.")

    return final_result