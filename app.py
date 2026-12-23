import json
import os
from typing import Annotated, TypedDict

import streamlit as st
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

# ==============================================================================
# 1. PROFILE KNOWLEDGE BASE (Synced with China-Mohsin-CV.pdf + Ibex Update)
# ==============================================================================
PROFILE = {
    "personal": {
        "name": "Muhammad Mohsin",
        "headline": "Electrical Engineer | AI Research Engineer (Medical Imaging & Deep Learning) | Service Desk Analyst",
        "location": "Lahore, Pakistan",
        "email": "mohsin.ieece@gmail.com",
        "phone": "(+92) 3104874557",
        "linkedin": "https://www.linkedin.com/in/mohsin-ee/",
        "github": "https://github.com/Mohsin-424",
        "portfolio": "https://mohsin-424.github.io/io/",
        "summary": (
            "Electrical Engineer from a leading Asian research institution with expertise in Deep Learning, "
            "Computer Vision, Signal Processing, and Mathematics. Experienced in AI-driven medical imaging "
            "research, focusing on feature extraction, segmentation, MRI, X-ray, and CT scan analysis, pattern "
            "recognition, object detection, and disease diagnosis using PyTorch and TensorFlow. Also experienced "
            "in IT Service Desk support at Ibex Global Solutions, full-stack web development, and IoT systems."
        ),
    },
    "experience": [
        {
            "role": "Service Desk Analyst",
            "company": "Ibex Global Solutions",
            "period": "Feb 2025 – Present",
            "location": "Lahore, Pakistan",
            "highlights": [
                "Provided technical support, troubleshooting, and incident resolution as a Service Desk Analyst.",
                "Managed client-facing service requests and maintained operational quality and responsiveness.",
            ],
        },
        {
            "role": "AI Research Engineer",
            "company": "SABAC - Arid Institute of Management Sciences",
            "period": "Dec 2023 – Present",
            "location": "Pakistan",
            "highlights": [
                "Cardiac Segmentation using UNet architectures on medical imaging data.",
                "Alzheimer's disease detection using ResNet on MRI images.",
                "Deep Face feature extraction research and implementation.",
            ],
        },
        {
            "role": "Associate Software Developer | Summer Intern",
            "company": "Rex Technologies",
            "period": "Aug 2023 – Nov 2023",
            "location": "Pakistan",
            "highlights": [
                "Developed web applications using Angular, Flask, and MySQL with clean, user-friendly interfaces.",
            ],
        },
        {
            "role": "IoT Research Engineer",
            "company": "Elektronik2000",
            "period": "Sep 2021 – Oct 2022",
            "location": "Pakistan",
            "highlights": [
                "Gained hands-on experience using ESP8266 and Arduino (Uno + Mega) for IoT prototypes and research.",
            ],
        },
    ],
    "projects": [
        {
            "name": "Ortho Synergy | Multimodal Orthopedic Health Assessment",
            "category": "Computer Vision & Deep Learning (BSc Thesis)",
            "tech_stack": ["Deep Learning", "Computer Vision", "Instrumentation", "Python"],
            "live_url": "https://mohsin-424.github.io/io/",
            "repo_url": "https://github.com/Mohsin-424",
            "description": (
                "Multimodal Orthopedic Health Assessment through Computer Vision, Instrumentation, and Deep Learning. "
                "Covers human posture and body angle estimation, facial pain recognition, and plantar pressure measurement."
            ),
        },
        {
            "name": "Cardiac Segmentation",
            "category": "Medical Imaging / Deep Learning",
            "tech_stack": ["PyTorch / TensorFlow", "UNet", "Cardiac MRI", "Computer Vision"],
            "live_url": "",
            "repo_url": "https://github.com/Mohsin-424",
            "description": (
                "Built a UNet model for segmentation of LV (left ventricle), RV (right ventricle), "
                "and Myocardium from Cardiac MRI images."
            ),
        },
        {
            "name": "Liver Tumor Prediction",
            "category": "Machine Learning / Healthcare",
            "tech_stack": ["Python", "CatBoost", "XGBoost", "LightGBM", "Clinical Data"],
            "live_url": "",
            "repo_url": "https://github.com/Mohsin-424",
            "description": (
                "Developed predictive machine learning models (CatBoost, XGBoost, LightGBM) on clinical data "
                "and achieved 92% accuracy."
            ),
        },
    ],
    "publications": [
        {
            "title": "Advancing Liver Disease Diagnosis: A Benchmark Predictive Model Using Machine Learning on Comprehensive Clinical Data",
            "venue": "Applied Nanoscience, Springer Nature",
        },
        {
            "title": "Enhancing IoT Intrusion Detection Using ML, DNN and RNN: A Comparative Study",
            "venue": "International Conference on Advancements in Engineering Science",
        },
    ],
    "education": [
        {
            "degree": "BSc. Electrical Engineering (CGPA: 3/4)",
            "institution": "University of the Punjab",
            "period": "2020 – 2024",
            "details": "Thesis: Multimodal Orthopedic Health Assessment through Computer Vision, Instrumentation and Deep Learning (https://mohsin-424.github.io/io/)",
        }
    ],
    "certifications": [
        {"title": "Deep Learning Fundamentals and GenAI with Diffusion Models", "issuer": "NVIDIA"},
        {"title": "AI in Healthcare Specialization", "issuer": "Stanford University"},
        {"title": "Programming the Internet of Things", "issuer": "University of California, Irvine (UCI)"},
        {"title": "Industrial Automation", "issuer": "National Vocational and Technical Training Commission (NAVTTC)"},
    ],
    "skills": {
        "AI, Deep Learning & Medical Imaging": [
            "PyTorch",
            "TensorFlow",
            "Computer Vision",
            "Signal Processing",
            "UNet / Segmentation",
            "ResNet",
            "Feature Extraction",
            "MRI / X-ray / CT Analysis",
            "Object Detection",
            "Pattern Recognition",
            "CatBoost",
            "XGBoost",
            "LightGBM",
        ],
        "Software, Web & IoT": [
            "Python",
            "Angular",
            "Flask",
            "MySQL",
            "ESP8266",
            "Arduino (Uno & Mega)",
            "Git & GitHub",
        ],
        "IT Support & Service Desk": [
            "Service Desk Analysis",
            "Technical Troubleshooting",
            "Incident Resolution",
            "Customer & Client Support",
        ],
    },
    "volunteering": [
        "Society of Engineering Excellence — SEECON Volunteer",
        "Artificial Intelligence in Medical Images — Paani",
        "Amal Alumni — Amal Ambassador",
        "The Citizens Foundation — Rahbar",
    ],
    "languages": [
        {"language": "Punjabi", "level": "Mother tongue"},
        {"language": "English", "level": "Listening C2, Reading C2, Writing C2, Spoken Production C1, Spoken Interaction C2"},
        {"language": "Urdu", "level": "Listening C2, Reading C2, Writing C2, Spoken Production C2, Spoken Interaction C2"},
        {"language": "Chinese", "level": "Listening A1, Spoken Interaction A1"},
    ],
    "recommendations": [
        {
            "name": "Dr. Aminullah",
            "title": "Assistant Professor, University of Central Punjab",
            "email": "Amin.ullah@ucp.edu.pk",
        },
        {
            "name": "Engr. Dr. Danish Arif",
            "title": "Assistant Professor, Institute of Electrical, Electronics & Computer Engineering, University of the Punjab",
            "email": "danish.ee@pu.edu.pk",
        },
    ],
}


# ==============================================================================
# 2. LANGGRAPH PORTFOLIO TOOLS
# ==============================================================================
@tool
def get_profile_overview() -> str:
    """Return Muhammad Mohsin's headline, summary, location, email, phone, LinkedIn, GitHub, and portfolio website links."""
    return json.dumps(PROFILE["personal"], indent=2)


@tool
def get_experience_and_skills(topic: str = "all") -> str:
    """Retrieve Muhammad Mohsin's work experience (including Service Desk Analyst at Ibex Global Solutions,
    AI Research Engineer at SABAC, Rex Technologies, and Elektronik2000) and technical skills."""
    return json.dumps(
        {
            "experience": PROFILE["experience"],
            "skills": PROFILE["skills"],
            "filter_requested": topic,
        },
        indent=2,
    )


@tool
def get_projects_and_publications(category: str = "all") -> str:
    """Retrieve Muhammad Mohsin's AI, medical imaging, ML, and orthopedic thesis projects as well as peer-reviewed publications."""
    projects = PROFILE["projects"]
    if category and category.lower() != "all":
        cat = category.lower()
        filtered = [
            proj
            for proj in projects
            if cat in proj["category"].lower()
            or cat in proj["name"].lower()
            or any(cat in t.lower() for t in proj["tech_stack"])
        ]
        if filtered:
            projects = filtered
    return json.dumps(
        {"projects": projects, "publications": PROFILE["publications"]},
        indent=2,
    )


@tool
def get_education_certifications_and_more() -> str:
    """Retrieve Muhammad Mohsin's education, certifications, volunteering, language proficiency, and academic recommendations."""
    return json.dumps(
        {
            "education": PROFILE["education"],
            "certifications": PROFILE["certifications"],
            "volunteering": PROFILE["volunteering"],
            "languages": PROFILE["languages"],
            "recommendations": PROFILE["recommendations"],
        },
        indent=2,
    )


@tool
def prepare_role_fit_brief(target_role: str) -> str:
    """Gather all relevant experience, projects, publications, skills, education, and certifications to evaluate Muhammad Mohsin's fit for a specific job role."""
    return json.dumps(
        {
            "target_role": target_role,
            "summary": PROFILE["personal"]["summary"],
            "experience": PROFILE["experience"],
            "projects": PROFILE["projects"],
            "publications": PROFILE["publications"],
            "skills": PROFILE["skills"],
            "education": PROFILE["education"],
            "certifications": PROFILE["certifications"],
        },
        indent=2,
    )


TOOLS = [
    get_profile_overview,
    get_experience_and_skills,
    get_projects_and_publications,
    get_education_certifications_and_more,
    prepare_role_fit_brief,
]


# ==============================================================================
# 3. LANGGRAPH STATE MACHINE
# ==============================================================================
class PortfolioState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    visitor_mode: str


def _get_groq_api_key() -> str:
    try:
        if "GROQ_API_KEY" in st.secrets:
            return st.secrets["GROQ_API_KEY"]
    except Exception:
        pass
    key = os.getenv("GROQ_API_KEY", "")
    if not key:
        raise KeyError("GROQ_API_KEY not found in Streamlit Secrets or environment variables.")
    return key


def portfolio_agent_node(state: PortfolioState):
    api_key = _get_groq_api_key()
    llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0.2, api_key=api_key)
    llm_with_tools = llm.bind_tools(TOOLS)

    mode = state.get("visitor_mode", "Recruiter / Hiring Manager")
    mode_instructions = {
        "Recruiter / Hiring Manager": (
            "Highlight measurable results (like 92% accuracy in liver tumor prediction), current Service Desk Analyst "
            "role at Ibex Global Solutions and AI Research Engineer work, publications, certifications, and direct links. "
            "Keep answers concise, structured with bullet points, and easy to scan."
        ),
        "Technical Interviewer": (
            "Emphasize architectural and research depth (UNet cardiac MRI segmentation, ResNet Alzheimer's MRI detection, "
            "Ortho Synergy multimodal CV + instrumentation, CatBoost/XGBoost/LightGBM clinical modeling, Angular/Flask/MySQL, "
            "ESP8266/Arduino IoT, and IoT intrusion detection with ML/DNN/RNN)."
        ),
        "General Visitor": (
            "Be warm, approachable, and clear. Summarize Muhammad Mohsin's background, medical AI research, "
            "publications, volunteering (Paani, TCF Rahbar, Amal Academy, SEECON), and contact links without heavy jargon."
        ),
    }.get(mode, "Be helpful, concise, and accurate.")

    sys_prompt = (
        "You are the official AI Portfolio Agent representing Muhammad Mohsin. "
        "Your job is to answer questions about his CV, work experience, publications, projects, education, "
        "certifications, volunteering, languages, recommendations, and links using ONLY facts retrieved from your "
        "portfolio tools. Never invent employers, dates, degrees, or metrics not present in the tool outputs. "
        "If a visitor asks for something not listed in the profile, state honestly that it isn't in his current "
        "portfolio data and invite them to reach out directly via mohsin.ieece@gmail.com or LinkedIn. "
        f"Active visitor persona: {mode}. Style guidance: {mode_instructions}"
    )

    messages = [SystemMessage(content=sys_prompt)] + state["messages"]
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}


@st.cache_resource
def build_portfolio_graph():
    workflow = StateGraph(PortfolioState)
    workflow.add_node("agent", portfolio_agent_node)
    workflow.add_node("tools", ToolNode(TOOLS))
    workflow.add_edge(START, "agent")
    workflow.add_conditional_edges("agent", tools_condition)
    workflow.add_edge("tools", "agent")
    return workflow.compile()


portfolio_graph = build_portfolio_graph()


# ==============================================================================
# 4. HELPER: PLAIN-TEXT CV EXPORT
# ==============================================================================
def build_plain_cv_text(profile: dict) -> str:
    p = profile["personal"]
    lines = [
        p["name"].upper(),
        p["headline"],
        f"{p['location']} | {p['email']} | {p['phone']}",
        f"LinkedIn: {p['linkedin']} | GitHub: {p['github']} | Portfolio: {p['portfolio']}",
        "",
        "ABOUT ME",
        p["summary"],
        "",
        "WORK EXPERIENCE",
    ]
    for exp in profile["experience"]:
        lines.append(f"- {exp['role']} | {exp['company']} ({exp['period']}, {exp['location']})")
        for h in exp["highlights"]:
            lines.append(f"    * {h}")
    lines.append("")
    lines.append("PUBLICATIONS")
    for pub in profile["publications"]:
        lines.append(f"- {pub['title']} — {pub['venue']}")
    lines.append("")
    lines.append("PROJECTS")
    for proj in profile["projects"]:
        lines.append(f"- {proj['name']} [{proj['category']}]")
        lines.append(f"    Tech: {', '.join(proj['tech_stack'])}")
        lines.append(f"    {proj['description']}")
    lines.append("")
    lines.append("EDUCATION")
    for edu in profile["education"]:
        lines.append(f"- {edu['degree']} — {edu['institution']} ({edu['period']})")
        lines.append(f"    {edu['details']}")
    lines.append("")
    lines.append("CERTIFICATIONS")
    for cert in profile["certifications"]:
        lines.append(f"- {cert['title']} — {cert['issuer']}")
    lines.append("")
    lines.append("SKILLS")
    for cat, items in profile["skills"].items():
        lines.append(f"- {cat}: {', '.join(items)}")
    lines.append("")
    lines.append("VOLUNTEERING")
    for v in profile["volunteering"]:
        lines.append(f"- {v}")
    lines.append("")
    lines.append("LANGUAGES")
    for lang in profile["languages"]:
        lines.append(f"- {lang['language']}: {lang['level']}")
    lines.append("")
    lines.append("RECOMMENDATIONS")
    for rec in profile["recommendations"]:
        lines.append(f"- {rec['name']} | {rec['title']} ({rec['email']})")
    return "\n".join(lines)


# ==============================================================================
# 5. STREAMLIT USER INTERFACE
# ==============================================================================
st.set_page_config(
    page_title="Muhammad Mohsin | AI Portfolio Agent",
    page_icon="🤖",
    layout="wide",
)

p = PROFILE["personal"]

with st.sidebar:
    st.title("🤖 Mohsin's AI Agent")
    st.caption(p["headline"])
    visitor_mode = st.radio(
        "I am viewing as a:",
        ["Recruiter / Hiring Manager", "Technical Interviewer", "General Visitor"],
    )
    st.divider()
    st.markdown("**Quick Links**")
    st.markdown(f"- 🔗 [LinkedIn Profile]({p['linkedin']})")
    st.markdown(f"- 💻 [GitHub Portfolio]({p['github']})")
    st.markdown(f"- 🌐 [Personal Portfolio Site]({p['portfolio']})")
    st.markdown(f"- 📧 [{p['email']}](mailto:{p['email']})")
    st.divider()
    st.download_button(
        label="📄 Download CV Summary (.txt)",
        data=build_plain_cv_text(PROFILE),
        file_name="Muhammad_Mohsin_CV_Summary.txt",
        mime="text/plain",
        use_container_width=True,
    )
    if st.button("🔄 Reset Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

st.title(p["name"])
st.markdown(f"**{p['headline']}**  \n📍 {p['location']}")

tab_chat, tab_cv = st.tabs(["💬 Chat with AI Portfolio Agent", "📋 Interactive CV, Publications & Projects"])

with tab_chat:
    st.caption(
        f"Mode: **{visitor_mode}** | Powered by LangGraph & Groq (`openai/gpt-oss-120b`) — "
        "Ask anything about Mohsin's experience, medical AI research, publications, or role fit."
    )

    quick_prompts = [
        "Summarize Mohsin's medical imaging & AI research projects",
        "Tell me about his Service Desk Analyst & engineering experience",
        "List his publications, education, and certifications",
        "Why is Mohsin a strong fit for an AI / ML Engineer role?",
    ]
    cols = st.columns(2)
    selected_prompt = None
    for idx, qp in enumerate(quick_prompts):
        if cols[idx % 2].button(qp, use_container_width=True):
            selected_prompt = qp

    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": (
                    "Hi! I'm **Muhammad Mohsin's Portfolio AI Agent**. "
                    "Ask me about his **AI medical imaging research**, **publications**, "
                    "**Service Desk Analyst role at Ibex Global Solutions**, **education & certifications**, "
                    "or paste a **job description** to check role fit!"
                ),
            }
        ]

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_input = st.chat_input("Ask about Mohsin's CV, publications, projects, or role fit...")
    prompt = selected_prompt or user_input

    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Consulting Mohsin's portfolio knowledge tools..."):
                try:
                    history = [
                        HumanMessage(content=m["content"])
                        if m["role"] == "user"
                        else AIMessage(content=m["content"])
                        for m in st.session_state.messages
                    ]
                    result = portfolio_graph.invoke(
                        {"messages": history, "visitor_mode": visitor_mode}
                    )
                    final_msg = result["messages"][-1]
                    answer = final_msg.content if isinstance(final_msg, AIMessage) else str(final_msg)
                except Exception as exc:
                    answer = f"⚠️ Could not reach the portfolio agent: `{exc}`. Check that `GROQ_API_KEY` is configured in Streamlit Secrets."
                st.markdown(answer)

        st.session_state.messages.append({"role": "assistant", "content": answer})
        if selected_prompt:
            st.rerun()

with tab_cv:
    st.subheader("About Me")
    st.write(p["summary"])

    st.subheader("Featured Projects")
    for proj in PROFILE["projects"]:
        with st.container(border=True):
            st.markdown(f"### {proj['name']}")
            st.caption(f"{proj['category']} | Tech: {', '.join(proj['tech_stack'])}")
            st.write(proj["description"])
            links = []
            if proj.get("live_url"):
                links.append(f"[🌐 Portfolio Site]({proj['live_url']})")
            if proj.get("repo_url"):
                links.append(f"[💻 GitHub]({proj['repo_url']})")
            if links:
                st.markdown(" • ".join(links))

    st.subheader("Publications")
    for pub in PROFILE["publications"]:
        st.markdown(f"- **{pub['title']}**  \n  *{pub['venue']}*")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Work Experience")
        for exp in PROFILE["experience"]:
            st.markdown(f"**{exp['role']}** — *{exp['company']}*  \n{exp['period']} | {exp['location']}")
            for h in exp["highlights"]:
                st.markdown(f"- {h}")

        st.subheader("Education & Training")
        for edu in PROFILE["education"]:
            st.markdown(f"**{edu['degree']}**  \n{edu['institution']} ({edu['period']})  \n*{edu['details']}*")

    with col2:
        st.subheader("Skills")
        for cat, items in PROFILE["skills"].items():
            st.markdown(f"**{cat}:** " + ", ".join(f"`{i}`" for i in items))

        st.subheader("Certifications")
        for cert in PROFILE["certifications"]:
            st.markdown(f"- **{cert['title']}** — {cert['issuer']}")

        st.subheader("Volunteering")
        for v in PROFILE["volunteering"]:
            st.markdown(f"- {v}")

        st.subheader("Languages")
        for lang in PROFILE["languages"]:
            st.markdown(f"- **{lang['language']}:** {lang['level']}")

    st.subheader("Recommendations")
    rec_cols = st.columns(len(PROFILE["recommendations"]))
    for idx, rec in enumerate(PROFILE["recommendations"]):
        with rec_cols[idx]:
            with st.container(border=True):
                st.markdown(f"**{rec['name']}**")
                st.caption(rec["title"])
                st.markdown(f"📧 [{rec['email']}](mailto:{rec['email']})")
