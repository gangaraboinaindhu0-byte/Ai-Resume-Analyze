
import streamlit as st
import os
import json
import re
from dotenv import load_dotenv
from google import genai
from pypdf import PdfReader
from docx import Document
import io
import pandas as pd

# ----------------------------------
# 1. LOAD ENVIRONMENT VARIABLES
# ----------------------------------

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")

# ----------------------------------
# 2. PAGE CONFIGURATION
# ----------------------------------

st.set_page_config(
    page_title="AI Resume Analyzer",
    page_icon="📄",
    layout="wide"
)

# ----------------------------------
# 3. CUSTOM DESIGN
# ----------------------------------

st.markdown("""
<style>
.main {
    background-color: #f7f9fc;
}
h1 {
    color: #243b64;
}
h2, h3 {
    color: #315b91;
}
.stButton>button {
    background-color: #315b91;
    color: white;
    border-radius: 8px;
    width: 100%;
}
</style>
""", unsafe_allow_html=True)

# ----------------------------------
# 4. APPLICATION HEADER
# ----------------------------------

st.title("📄 AI Resume Analyzer")

st.subheader(
    "Smart Resume Analysis and Career Recommendation System"
)

st.write("""
Upload your resume and let Google Gemini AI analyze
your skills, qualifications, experience, projects,
and job opportunities.
""")

st.divider()

# ----------------------------------
# 5. SIDEBAR DETAILS
# ----------------------------------

st.sidebar.title("🎯 Career Preferences")

opportunity = st.sidebar.selectbox(
    "Select Opportunity Type",
    ["Internship", "Full-Time Job", "Both"]
)

role = st.sidebar.selectbox(
    "Select Target Job Role",
    [
        "Software Developer",
        "Python Developer",
        "Java Developer",
        "Web Developer",
        "Frontend Developer",
        "Backend Developer",
        "Full Stack Developer",
        "AI / ML Engineer",
        "Data Analyst",
        "Data Scientist",
        "Cloud Engineer",
        "Cybersecurity Analyst",
        "Database Administrator",
        "Other"
    ]
)

if role == "Other":
    role = st.sidebar.text_input(
        "Enter your preferred job role"
    )

experience = st.sidebar.selectbox(
    "Experience Level",
    [
        "Fresher",
        "Student",
        "0-1 Years",
        "1-3 Years",
        "3-5 Years",
        "5+ Years"
    ]
)

location = st.sidebar.text_input(
    "Preferred Job Location",
    placeholder="Example: Hyderabad"
)

job_description = st.sidebar.text_area(
    "Paste Job Description (Optional)",
    placeholder="Paste the internship or job requirements here..."
)

st.sidebar.divider()

st.sidebar.info(
    "AI-powered resume analysis using Google Gemini."
)

# ----------------------------------
# 6. RESUME UPLOAD
# ----------------------------------

st.header("📤 Upload Your Resume")

uploaded_file = st.file_uploader(
    "Choose your resume",
    type=["pdf", "docx"]
)

# ----------------------------------
# 7. EXTRACT RESUME TEXT
# ----------------------------------

def extract_resume_text(file):

    try:
        if file.name.lower().endswith(".pdf"):

            reader = PdfReader(io.BytesIO(file.getvalue()))

            text = ""

            for page in reader.pages:
                text += page.extract_text() or ""

            return text

        elif file.name.lower().endswith(".docx"):

            document = Document(
                io.BytesIO(file.getvalue())
            )

            text = "\n".join(
                paragraph.text
                for paragraph in document.paragraphs
            )

            return text

    except Exception as error:
        st.error(f"Resume reading error: {error}")
        return ""

    return ""

# ----------------------------------
# 8. GEMINI RESUME ANALYSIS
# ----------------------------------

def analyze_resume(resume_text, opportunity,
                   role, experience, location,
                   job_description):

    client = genai.Client(api_key=API_KEY)

    prompt = f"""
You are an expert ATS resume evaluator,
technical recruiter and career guidance assistant.

Analyze the following resume carefully.

CANDIDATE PREFERENCES:

Opportunity Type: {opportunity}
Target Role: {role}
Experience Level: {experience}
Preferred Location: {location}

JOB DESCRIPTION:
{job_description if job_description else "No specific job description supplied."}

RESUME CONTENT:
{resume_text}

Evaluate the candidate fairly.
Do not invent skills, qualifications, experience,
projects or certifications.

Give extra consideration to students and freshers.
Do not penalize students for lacking professional experience
when evaluating internship opportunities.

Return ONLY valid JSON in this exact structure:

{{
  "candidate_summary": "Short candidate profile",
  "resume_score": 75,
  "ats_score": 70,
  "job_match_score": 65,

  "eligibility": {{
    "internship": "Suitable / Partially Suitable / Not Suitable",
    "full_time_job": "Suitable / Partially Suitable / Not Suitable",
    "reason": "Explanation"
  }},

  "personal_information": {{
    "name": "Extracted name or Not Mentioned",
    "email": "Extracted email or Not Mentioned",
    "phone": "Extracted phone or Not Mentioned",
    "location": "Extracted location or Not Mentioned"
  }},

  "education": [
    {{
      "qualification": "Degree",
      "institution": "Institution",
      "details": "Year, CGPA or percentage if available"
    }}
  ],

  "technical_skills": [
    "Python",
    "Java"
  ],

  "soft_skills": [
    "Communication"
  ],

  "missing_skills": [
    "Skills relevant to the target role but not found in resume"
  ],

  "projects_analysis": [
    {{
      "project_name": "Project name",
      "strength": "What is good",
      "improvement": "What can be improved"
    }}
  ],

  "certifications": [
    "Certification names"
  ],

  "experience_analysis": "Experience evaluation",

  "strengths": [
    "Strength 1"
  ],

  "weaknesses": [
    "Weakness 1"
  ],

  "recommended_internships": [
    {{
      "role": "Internship title",
      "reason": "Why this matches",
      "skills_needed": ["Python", "SQL"]
    }}
  ],

  "recommended_jobs": [
    {{
      "role": "Job title",
      "reason": "Why this matches",
      "skills_needed": ["Python", "SQL"]
    }}
  ],

  "ats_feedback": [
    "ATS improvement suggestion"
  ],

  "resume_improvements": [
    "Improvement 1"
  ],

  "learning_roadmap": [
    {{
      "skill": "Skill to learn",
      "priority": "High",
      "reason": "Why it matters"
    }}
  ],

  "interview_questions": [
    "Question 1"
  ],

  "final_recommendation": "Overall career recommendation"
}}

SCORING:

Resume score: Overall resume quality out of 100.
ATS score: Formatting and keyword compatibility out of 100.
Job match score: Match with the selected role and
provided job description out of 100.

Use evidence from the resume.
Do not assume missing information.
If a section is absent, return an empty list
or explain that it is not mentioned.
Scores are estimates, not actual employer ATS results.
"""

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt
    )

    result_text = response.text.strip()

    # Remove JSON markdown if Gemini adds it

    result_text = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        result_text,
        flags=re.IGNORECASE
    )

    return json.loads(result_text)


# ----------------------------------
# 9. DISPLAY LIST INFORMATION
# ----------------------------------

def show_list(title, items):

    st.subheader(title)

    if items:

        for item in items:

            if isinstance(item, dict):
                st.write(item)
            else:
                st.markdown(f"- {item}")

    else:
        st.info("No information found in the resume.")


# ----------------------------------
# 10. ANALYZE BUTTON
# ----------------------------------

if uploaded_file is not None:

    st.success(
        f"Uploaded successfully: {uploaded_file.name}"
    )

    if st.button(
        "🚀 Analyze My Resume",
        type="primary"
    ):

        if not API_KEY:

            st.error(
                "Gemini API key not found. "
                "Please check your .env file."
            )

        elif not role.strip():

            st.warning("Please enter a target job role.")

        else:

            with st.spinner(
                "Gemini AI is analyzing your resume..."
            ):

                resume_text = extract_resume_text(
                    uploaded_file
                )

                if not resume_text.strip():

                    st.error(
                        "Could not extract text. "
                        "Please upload a text-based PDF or DOCX."
                    )

                else:

                    try:

                        result = analyze_resume(
                            resume_text,
                            opportunity,
                            role,
                            experience,
                            location,
                            job_description
                        )

                        st.session_state["analysis"] = result

                        st.session_state["resume_name"] = (
                            uploaded_file.name
                        )

                        st.success(
                            "Resume analysis completed successfully!"
                        )

                    except json.JSONDecodeError:

                        st.error(
                            "Gemini returned an invalid response. "
                            "Please try again."
                        )

                    except Exception as error:

                        st.error(
                            f"Analysis failed: {error}"
                        )

# ----------------------------------
# 11. DISPLAY ANALYSIS RESULTS
# ----------------------------------

if "analysis" in st.session_state:

    result = st.session_state["analysis"]

    st.divider()

    st.header("📊 Resume Analysis Dashboard")

    st.caption(
        f"Analyzed file: {st.session_state['resume_name']}"
    )

    # SCORE CARDS

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Resume Score",
            f"{result.get('resume_score', 0)}/100"
        )

    with col2:

        st.metric(
            "ATS Compatibility",
            f"{result.get('ats_score', 0)}/100"
        )

    with col3:

        st.metric(
            "Job Match Score",
            f"{result.get('job_match_score', 0)}/100"
        )

    st.progress(
        max(0, min(
            100,
            int(result.get("resume_score", 0))
        )) / 100
    )

    st.subheader("👤 Candidate Summary")

    st.write(
        result.get("candidate_summary", "Not available")
    )

    # TABS

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "Profile",
        "Skills",
        "Education & Projects",
        "Job Opportunities",
        "ATS & Improvements",
        "Interview Preparation"
    ])

    # PROFILE TAB

    with tab1:

        st.subheader("Personal Information")

        st.json(
            result.get("personal_information", {})
        )

        st.subheader("Eligibility Analysis")

        st.json(
            result.get("eligibility", {})
        )

        st.subheader("Experience Analysis")

        st.write(
            result.get(
                "experience_analysis",
                "Not available"
            )
        )

    # SKILLS TAB

    with tab2:

        col1, col2 = st.columns(2)

        with col1:

            show_list(
                "💻 Technical Skills",
                result.get("technical_skills", [])
            )

        with col2:

            show_list(
                "🤝 Soft Skills",
                result.get("soft_skills", [])
            )

        show_list(
            "📌 Missing Skills",
            result.get("missing_skills", [])
        )

        show_list(
            "⭐ Strengths",
            result.get("strengths", [])
        )

        show_list(
            "⚠️ Weaknesses",
            result.get("weaknesses", [])
        )

    # EDUCATION AND PROJECTS TAB

    with tab3:

        show_list(
            "🎓 Education",
            result.get("education", [])
        )

        show_list(
            "🛠️ Projects Analysis",
            result.get("projects_analysis", [])
        )

        show_list(
            "📜 Certifications",
            result.get("certifications", [])
        )

    # JOB OPPORTUNITIES TAB

    with tab4:

        st.subheader("🎓 Recommended Internships")

        show_list(
            "Internship Opportunities",
            result.get("recommended_internships", [])
        )

        st.divider()

        st.subheader("💼 Recommended Jobs")

        show_list(
            "Job Opportunities",
            result.get("recommended_jobs", [])
        )

    # ATS AND IMPROVEMENTS TAB

    with tab5:

        show_list(
            "📋 ATS Feedback",
            result.get("ats_feedback", [])
        )

        show_list(
            "📝 Resume Improvements",
            result.get("resume_improvements", [])
        )

        st.subheader("📚 Learning Roadmap")

        roadmap = result.get(
            "learning_roadmap", []
        )

        if roadmap:

            roadmap_df = pd.DataFrame(roadmap)

            st.dataframe(
                roadmap_df,
                use_container_width=True,
                hide_index=True
            )

        else:

            st.info("No learning roadmap available.")

    # INTERVIEW TAB

    with tab6:

        show_list(
            "🎤 Suggested Interview Questions",
            result.get("interview_questions", [])
        )

    # FINAL RECOMMENDATION

    st.divider()

    st.header("🏆 Final Career Recommendation")

    st.success(
        result.get(
            "final_recommendation",
            "No recommendation available."
        )
    )

    # DOWNLOAD REPORT

    st.divider()

    st.subheader("📥 Download Analysis Report")

    report = json.dumps(
        result,
        indent=4,
        ensure_ascii=False
    )

    st.download_button(
        label="Download Full Analysis (JSON)",
        data=report,
        file_name="resume_analysis_report.json",
        mime="application/json"
    )

    st.caption(
        "AI-generated scores and recommendations are "
        "estimates. Verify job eligibility and requirements "
        "with the employer."
    )

# ----------------------------------
# 12. FOOTER
# ----------------------------------

st.divider()

st.caption(
    "AI Resume Analyzer | Developed using Python, "
    "Streamlit and Google Gemini API"
)
