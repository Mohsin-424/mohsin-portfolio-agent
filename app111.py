import json
import os
from typing import Annotated, TypedDict

import streamlit as st
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_groq import ChatQGroq
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

# ==============================================================================
# 1. PROFILE KNOWLEDGE BASE (Edit anytime to update your CV / LinkedIn info)
# ==============================================================================
PROFILE = {
    "personal": {
        "name": "Engr. Muhammad Mohsin",
        "headline": "MS AI Engineering Candidate | Multi-Agent Systems & RAG Developer | Quality Assurance Executive",
        "location": "Lahore, Pakistan",
        "email": "mohsinpu24@gmail.com",
        "phone": "+92 310 487 4557",
        "linkedin": "https://www.linkedin.com/in/mohsin-ee",
        "github": "https://github.com/Mohsin-424",
        "flagship_demo": "https://medai-gpt.streamlit.app/",
        "summary": (
            "Computer Engineer and MS Artificial Intelligence Engineering candidate at COMSATS University "
            "Islamabad (Lahore Campus) combining production Multi-Agent AI / RAG development (LangGraph, "
            "ChromaDB, Groq) with Quality Assurance leadership at Ibex and Full-Stack Web Engineering "
            "experience at Rex Technologies. Experienced in delivering scalable AI assistants, deep learning "
            "healthcare prototypes, web platforms, and SLA-driven operational excellence."
        ),
    },
    "experience": [
        {
            "role": "Quality Assurance Executive",
            "company": "Ibex",
            "period": "Oct 2025 – Present",
            "location": "Lahore, Pakistan",
            "highlights": [
                "Led cross-functional teams to deliver digital solutions, including quotation systems and marine lighting platforms.",
                "Translated complex client requirements into structured project roadmaps and actionable deliverables.",
                "Managed quality assurance evaluations, SLA/AHT/FCR service metrics, and incident management workflows.",
                "Recognized multiple times on the company leaderboard for top CSR and quality assurance performance.",
            ],
        },
        {
            "role": "Associate Software Engineer",
            "company": "Rex Technologies",
            "period": "Aug 2023 – Feb 2024",
            "location": "Lahore, Pakistan",
            "highlights": [
                "Developed and managed the wowcouponcode.com web platform using AngularJS.",
                "Collaborated across cross-functional engineering teams to optimize workflow efficiency and deliver multiple software projects.",
                "Gained end-to-end project lifecycle experience alongside hands-on exposure to CRM and ERP software management.",
            ],
        },
    ],
    "projects": [
        {
            "name": "MedAI — Dual-Mode Multi-Agent Diagnostic Assistant",
            "category": "AI Agents / Healthcare",
            "tech_stack": [
                "Python",
                "LangGraph",
                "Groq (openai/gpt-oss-120b)",
                "ChromaDB",
                "HuggingFace Embeddings",
                "OpenFDA API",
                "PubMed E-Utilities",
                "Streamlit",
            ],
            "live_url": "https://medai-gpt.streamlit.app/",
            "repo_url": "https://github.com/Mohsin-424/medai-multiagent-assistant",
            "description": (
                "A deployed multi-agent clinical and patient-facing assistant built with LangGraph state orchestration. "
                "Supports dual communication modes (Layman/Patient and Doctor/Clinician) and grounds answers via "
                "persistent ChromaDB RAG over the Gale Encyclopedia of Medicine, live OpenFDA drug-label verification, "
                "and PubMed peer-reviewed literature search."
            ),
        },
        {
            "name": "Human Facial Pain Analysis (Graduate Research)",
            "category": "Deep Learning / Healthcare Research",
            "tech_stack": [
                "Python",
                "Deep Learning",
                "Computer Vision",
                "Biomedical Signal Processing (GSR, ECG, EMG)",
            ],
            "live_url": "",
            "repo_url": "",
            "description": (
                "Master's research project at COMSATS University Islamabad (Lahore Campus) investigating automated "
                "human facial pain assessment using multimodal video and physiological biosignal data from the "
                "BioVid Heat Pain Dataset."
            ),
        },
        {
            "name": "Othosynergy — Orthopedic Health System (FYP)",
            "category": "IoT / Embedded Systems / Deep Learning",
            "tech_stack": [
                "Deep Learning",
                "Embedded Systems",
                "IoT",
                "Piezoelectric Sensors",
                "Computer Vision",
                "Jira",
            ],
            "live_url": "",
            "repo_url": "",
            "description": (
                "Final Year Project addressing orthopedic health assessment and gait analysis through human posture "
                "and limb-angle measurement, foot-pressure monitoring via piezoelectric sensors, and facial emotion "
                "detection. Managed cross-functional execution, live demos, debugging, and Jira reporting."
            ),
        },
        {
            "name": "Coupon Code Web Platform (wowcouponcode.com)",
            "category": "Full-Stack Web Development",
            "tech_stack": ["AngularJS", "JavaScript", "HTML/CSS", "Web Management"],
            "live_url": "",
            "repo_url": "",
            "description": (
                "Designed and implemented a scalable coupon code generation and management system that reduced "
                "manual processing time by approximately 40% while improving pricing accuracy and operational workflow."
            ),
        },
    ],
    "education": [
        {
            "degree": "Master of Science (MS) in Artificial Intelligence Engineering",
            "institution": "COMSATS University Islamabad, Lahore Campus",
            "status": "In Progress",
        },
        {
            "degree": "Bachelor of Science (BS) in Computer Engineering",
            "institution": "University of the Punjab",
            "status": "Completed",
        },
    ],
    "certifications": [
        {"title": "IBM Certified Full Stack Web Developer", "issuer": "IBM", "year": "2024"},
        {"title": "Google Project Management Certificate", "issuer": "Google", "year": "2023"},
        {"title": "Machine Learning Specialization", "issuer": "Stanford University", "year": ""},
        {"title": "CCNA 200-301 Networking Track", "issuer": "Self-Directed Study", "year": "In Progress"},
    ],
    "skills": {
        "AI & Multi-Agent Systems": [
            "Python",
            "LangGraph",
            "LangChain",
            "RAG (ChromaDB)",
            "Groq LLMs",
            "Deep Learning",
            "Prompt Engineering",
            "Biomedical APIs (OpenFDA, PubMed)",
        ],
        "Software & Web Engineering": [
            "AngularJS",
            "Full-Stack Web Development",
            "Streamlit",
            "REST APIs",
            "Git & GitHub",
            "CRM & ERP Exposure",
        ],
        "IT, QA & Infrastructure": [
            "Windows Troubleshooting",
            "Computer Networking (CCNA Prep)",
            "IT Infrastructure Basics",
            "SLA / AHT / FCR Metrics",
            "Incident Management",
        ],
        "Leadership & Tools": [
            "Jira",
            "Trello",
            "Microsoft Excel",
            "Cross-Functional Team Leadership",
            "Technical Documentation",
            "Project Roadmapping",
        ],
    },
    "extracurricular": [
        "Fellow — Society of Engineering Excellence, University of the Punjab",
        "Rahbar (Youth Mentor) — The Citizens Foundation (TCF), Pakistan",
        "Fellow — Amal Academy, GCU Lahore",
    ],
}


# ==============================================================================
# 2. LANGGRAPH PORTFOLIO TOOLS
# ==============================================================================
@tool
def get_profile_overview() -> str:
    """Return Muhammad Mohsin's headline, summary, location, and contact/portfolio links (including GitHub and LinkedIn)."""
    return json.dumps(PROFILE["personal"], indent=2)


@tool
def get_experience_and_skills(topic: str = "all") -> str:
    """Retrieve Muhammad Mohsin's work experience, achievements, and technical/soft skills.
    Optionally filter by topic (e.g., 'ibex', 'rex', 'qa', 'ai', 'networking', or 'all')."""
    return json.dumps(
        {
            "experience": PROFILE["experience"],
            "skills": PROFILE["skills"],
            "filter_requested": topic,
        },
        indent=2,
    )


@tool
def get_projects(category: str = "all") -> str:
    """Retrieve Muhammad Mohsin's AI, engineering, research, and web projects with tech stacks and live/GitHub links."""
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
            return json.dumps(filtered, indent=2)
    return json.dumps(projects, indent=2)


@tool
def get_education_certifications_and_leadership() -> str:
    """Retrieve Muhammad Mohsin's degrees, professional certifications, and extracurricular fellowships."""
    return json.dumps(
        {
            "education": PROFILE["education"],
            "certifications": PROFILE["certifications"],
            "extracurricular": PROFILE["extracurricular"],
        },
        indent=2,
    )


@tool
def prepare_role_fit_brief(target_role: str) -> str:
    """Gather all relevant projects, experience, skills, and certifications to evaluate Muhammad Mohsin's fit for a specific job role."""
    return json.dumps(
        {
            "target_role": target_role,
            "summary": PROFILE["personal"]["summary"],
            "experience": PROFILE["experience"],
            "projects": PROFILE["projects"],
            "skills": PROFILE["skills"],
            "education": PROFILE["education"],
            "certifications": PROFILE["certifications"],
        },
        indent=2,
    )


TOOLS = [
    get_profile_overview,
    get_experience_and_skills,
    get_projects,
    get_education_certifications_and_leadership,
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
            "Highlight measurable impact, leadership, role fit, certifications, and direct contact/demo/GitHub links. "
            "Keep answers concise, structured with bullet points, and easy to scan."
        ),
        "Technical Interviewer": (
            "Emphasize architectural depth (LangGraph state graphs, ChromaDB RAG, OpenFDA/PubMed tool calling, "
            "multimodal facial pain analysis, IoT/Deep Learning FYP, AngularJS optimization) and engineering trade-offs."
        ),
        "General Visitor": (
            "Be warm, approachable, and clear. Summarize Muhammad Mohsin's background, projects, and community mentorship "
            "(TCF, Amal Academy) without unnecessary jargon."
        ),
    }.get(mode, "Be helpful, concise, and accurate.")

    sys_prompt = (
        "You are the official AI Portfolio Agent representing Engr. Muhammad Mohsin. "
        "Your job is to answer questions about his CV, work experience, AI/engineering projects, education, "
        "certifications, skills, GitHub (https://github.com/Mohsin-424), LinkedIn, and availability using ONLY facts "
        "retrieved from your portfolio tools. Never invent employers, dates, degrees, or metrics that are not present "
        "in the tool outputs. If a visitor asks for something not listed in the profile, state honestly that it isn't "
        "in his current portfolio data and invite them to reach out directly via mohsinpu24@gmail.com or LinkedIn. "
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
        f"LinkedIn: {p['linkedin']} | GitHub: {p['github']} | Live AI Demo: {p['flagship_demo']}",
        "",
        "PROFESSIONAL SUMMARY",
        p["summary"],
        "",
        "EXPERIENCE",
    ]
    for exp in profile["experience"]:
        lines.append(f"- {exp['role']} | {exp['company']} ({exp['period']}, {exp['location']})")
        for h in exp["highlights"]:
            lines.append(f"    * {h}")
    lines.append("")
    lines.append("PROJECTS & RESEARCH")
    for proj in profile["projects"]:
        lines.append(f"- {proj['name']} [{proj['category']}]")
        lines.append(f"    Tech: {', '.join(proj['tech_stack'])}")
        lines.append(f"    {proj['description']}")
        if proj.get("live_url"):
            lines.append(f"    Live: {proj['live_url']}")
        if proj.get("repo_url"):
            lines.append(f"    GitHub: {proj['repo_url']}")
    lines.append("")
    lines.append("EDUCATION")
    for edu in profile["education"]:
        lines.append(f"- {edu['degree']} — {edu['institution']} ({edu['status']})")
    lines.append("")
    lines.append("CERTIFICATIONS")
    for cert in profile["certifications"]:
        yr = f" ({cert['year']})" if cert["year"] else ""
        lines.append(f"- {cert['title']} — {cert['issuer']}{yr}")
    lines.append("")
    lines.append("SKILLS")
    for cat, items in profile["skills"].items():
        lines.append(f"- {cat}: {', '.join(items)}")
    lines.append("")
    lines.append("LEADERSHIP & EXTRACURRICULAR")
    for ex in profile["extracurricular"]:
        lines.append(f"- {ex}")
    return "\n".join(lines)


# ==============================================================================
# 5. STREAMLIT USER INTERFACE
# ==============================================================================
st.set_page_config(
    page_title="Engr. Muhammad Mohsin | AI Portfolio Agent",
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
    st.markdown(f"- 🩺 [Live MedAI App]({p['flagship_demo']})")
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

tab_chat, tab_cv = st.tabs(["💬 Chat with AI Portfolio Agent", "📋 Interactive CV & Projects"])

with tab_chat:
    st.caption(
        f"Mode: **{visitor_mode}** | Powered by LangGraph & Groq (`openai/gpt-oss-120b`) — "
        "Ask anything about Mohsin's experience, AI projects, skills, or role fit."
    )

    quick_prompts = [
        "Summarize Mohsin's AI & Multi-Agent Systems projects",
        "Why should we hire Mohsin for an AI Engineer role?",
        "Walk me through his experience at Ibex and Rex Technologies",
        "List his education, certifications, and core tech stack",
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
                    "Hi! I'm **Engr. Muhammad Mohsin's Portfolio AI Agent**. "
                    "Ask me about his **MedAI multi-agent system**, **GitHub projects**, **graduate research**, "
                    "**work experience at Ibex & Rex Technologies**, or paste a **job description** to see how his background aligns!"
                ),
            }
        ]

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_input = st.chat_input("Ask about Mohsin's CV, projects, skills, or role fit...")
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
    st.subheader("Professional Summary")
    st.write(p["summary"])

    st.subheader("Featured AI & Engineering Projects")
    for proj in PROFILE["projects"]:
        with st.container(border=True):
            st.markdown(f"### {proj['name']}")
            st.caption(f"{proj['category']} | Tech: {', '.join(proj['tech_stack'])}")
            st.write(proj["description"])
            links = []
            if proj.get("live_url"):
                links.append(f"[🚀 Live Demo]({proj['live_url']})")
            if proj.get("repo_url"):
                links.append(f"[💻 GitHub Repo]({proj['repo_url']})")
            if links:
                st.markdown(" • ".join(links))

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Work Experience")
        for exp in PROFILE["experience"]:
            st.markdown(f"**{exp['role']}** — *{exp['company']}*  \n{exp['period']} | {exp['location']}")
            for h in exp["highlights"]:
                st.markdown(f"- {h}")

        st.subheader("Education")
        for edu in PROFILE["education"]:
            st.markdown(f"- **{edu['degree']}**  \n  {edu['institution']} *({edu['status']})*")

    with col2:
        st.subheader("Skills")
        for cat, items in PROFILE["skills"].items():
            st.markdown(f"**{cat}:** " + ", ".join(f"`{i}`" for i in items))

        st.subheader("Certifications")
        for cert in PROFILE["certifications"]:
            yr = f" ({cert['year']})" if cert["year"] else ""
            st.markdown(f"- **{cert['title']}** — {cert['issuer']}{yr}")

        st.subheader("Leadership & Extracurricular")
        for ex in PROFILE["extracurricular"]:
            st.markdown(f"- {ex}")
