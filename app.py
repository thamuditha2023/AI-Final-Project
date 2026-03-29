import gradio as gr
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import sqlite3
import hashlib
import os

from ml_model import AdaptiveLearningModel, SUBJECTS
from study_plan import generate_study_plan, get_tips_for_subject

# ── Subject definitions ───────────────────────────────────────────────────────
STUDENT_TYPES = ["O/L Student", "A/L Student", "Campus Student"]

AL_STREAMS = [
    "Science Stream",
    "Commerce Stream",
    "Arts Stream",
    "Technology Stream",
]

CORE_SUBJECTS = {
    "O/L Student": [
        "Mathematics", "Science", "English", "Sinhala",
        "History", "Religion", "Health & Physical Education"
    ],
    "A/L - Science Stream": [
        "Physics", None, None  # Subject 2 & 3 selected dynamically
    ],
    "A/L - Commerce Stream": [
        "Economics", "Accounting", "Business Studies", "Combined Mathematics"
    ],
    "A/L - Arts Stream": [
        "History", "Geography", "Political Science", "Logic & Scientific Method"
    ],
    "A/L - Technology Stream": [
        "Engineering Technology", "Bio-systems Technology",
        "Science for Technology", "ICT"
    ],
    "Campus Student": [
        "Mathematics", "English", "ICT", "Research Methods"
    ],
}

OPTIONAL_SUBJECTS = {
    "O/L Student": [
        "None", "ICT", "Art", "Music", "Dancing", "Drama",
        "Tamil", "French", "Commerce", "Agriculture",
        "Home Economics", "Engineering Technology",
    ],
    "A/L - Science Stream": [
        "None", "Higher Mathematics", "General Information Technology",
        "General English", "General Knowledge",
    ],
    "A/L - Commerce Stream": [
        "None", "General English", "General Information Technology",
        "General Knowledge", "Higher Mathematics",
    ],
    "A/L - Arts Stream": [
        "None", "General English", "General Information Technology",
        "General Knowledge", "Economics",
    ],
    "A/L - Technology Stream": [
        "None", "General English", "General Information Technology",
        "General Knowledge", "Combined Mathematics",
    ],
    "Campus Student": [
        "None", "Statistics", "Economics", "Management",
        "Marketing", "Finance", "Law", "Psychology",
        "Data Science", "Artificial Intelligence",
        "Software Engineering", "Networking",
    ],
}

# ── Database ──────────────────────────────────────────────────────────────────
def init_db():
    conn = sqlite3.connect("users.db")
    c = conn.cursor()
    c.execute("""CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE NOT NULL,
        password TEXT NOT NULL,
        full_name TEXT,
        student_type TEXT,
        al_stream TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)""")
    c.execute("""CREATE TABLE IF NOT EXISTS results (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT, student_type TEXT,
        subject1 TEXT, mark1 REAL, subject2 TEXT, mark2 REAL,
        subject3 TEXT, mark3 REAL, subject4 TEXT, mark4 REAL,
        subject5 TEXT, mark5 REAL, subject6 TEXT, mark6 REAL,
        subject7 TEXT, mark7 REAL,
        extra1_subject TEXT, extra1_mark REAL,
        extra2_subject TEXT, extra2_mark REAL,
        extra3_subject TEXT, extra3_mark REAL,
        avg_mark REAL, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)""")
    conn.commit()
    conn.close()

init_db()

def hash_password(p):
    return hashlib.sha256(p.encode()).hexdigest()

def register_user(username, password, confirm, full_name, student_type, al_stream):
    if not username or not password or not full_name:
        return "❌ Please fill all fields!", False
    if password != confirm:
        return "❌ Passwords do not match!", False
    if len(password) < 6:
        return "❌ Password must be at least 6 characters!", False
    stream = al_stream if student_type == "A/L Student" else ""
    try:
        conn = sqlite3.connect("users.db")
        c = conn.cursor()
        c.execute(
            "INSERT INTO users (username,password,full_name,student_type,al_stream) VALUES (?,?,?,?,?)",
            (username, hash_password(password), full_name, student_type, stream))
        conn.commit()
        conn.close()
        return "✅ Registration successful! Please login.", True
    except sqlite3.IntegrityError:
        return "❌ Username already exists!", False

def login_user(username, password):
    if not username or not password:
        return "❌ Please enter username and password!", False, "", "", ""
    conn = sqlite3.connect("users.db")
    c = conn.cursor()
    c.execute(
        "SELECT full_name, student_type, al_stream FROM users WHERE username=? AND password=?",
        (username, hash_password(password)))
    user = c.fetchone()
    conn.close()
    if user:
        return f"✅ Welcome, {user[0]}!", True, user[0], user[1], user[2]
    return "❌ Invalid username or password!", False, "", "", ""

def get_user_type_key(student_type, al_stream):
    if student_type == "A/L Student":
        return f"A/L - {al_stream}" if al_stream else "A/L - Science Stream"
    return student_type

def save_result(username, student_type, marks, avg):
    conn = sqlite3.connect("users.db")
    c = conn.cursor()
    subjects = list(marks.keys())
    values   = list(marks.values())
    while len(subjects) < 10:
        subjects.append("")
        values.append(0)
    c.execute("""INSERT INTO results
        (username, student_type,
         subject1,mark1, subject2,mark2, subject3,mark3, subject4,mark4,
         subject5,mark5, subject6,mark6, subject7,mark7,
         extra1_subject,extra1_mark, extra2_subject,extra2_mark,
         extra3_subject,extra3_mark, avg_mark)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (username, student_type,
         subjects[0], values[0], subjects[1], values[1],
         subjects[2], values[2], subjects[3], values[3],
         subjects[4], values[4], subjects[5], values[5],
         subjects[6], values[6],
         subjects[7], values[7], subjects[8], values[8],
         subjects[9], values[9], avg))
    conn.commit()
    conn.close()

def get_history(username):
    conn = sqlite3.connect("users.db")
    c = conn.cursor()
    c.execute("""SELECT created_at, student_type, subject1, mark1,
                 subject2, mark2, subject3, mark3, avg_mark
                 FROM results WHERE username=?
                 ORDER BY created_at DESC LIMIT 10""", (username,))
    rows = c.fetchall()
    conn.close()
    if not rows:
        return None
    return pd.DataFrame(rows, columns=[
        "Date", "Type", "Subject1", "Mark1",
        "Subject2", "Mark2", "Subject3", "Mark3", "Average"])

# ── ML ────────────────────────────────────────────────────────────────────────
df = pd.read_csv("data/students.csv")
model = AdaptiveLearningModel()
model.train(df)

# ── Charts ────────────────────────────────────────────────────────────────────
def make_radar_chart(marks_dict):
    subjects = list(marks_dict.keys())
    values   = list(marks_dict.values()) + [list(marks_dict.values())[0]]
    fig = go.Figure(go.Scatterpolar(
        r=values,
        theta=subjects + [subjects[0]],
        fill='toself',
        fillcolor='rgba(67,56,202,0.45)',
        line=dict(color='#4338ca', width=3),
        marker=dict(size=8, color='#4338ca'),
    ))
    fig.update_layout(
        polar=dict(
            bgcolor='rgba(224,231,255,0.6)',
            domain=dict(x=[0.15, 0.85], y=[0.15, 0.85]),
            radialaxis=dict(
                visible=True, range=[0, 100],
                tickfont=dict(size=10, color='#1e293b'),
                gridcolor='#a5b4fc', linecolor='#818cf8',
                tickvals=[20, 40, 60, 80, 100]),
            angularaxis=dict(
                tickfont=dict(size=12, color='#1e293b', family='Arial Black'),
                gridcolor='#a5b4fc', linecolor='#818cf8')),
        showlegend=False,
        paper_bgcolor='white', plot_bgcolor='white',
        margin=dict(t=180, b=180, l=180, r=180),
        height=450, autosize=True,
    )
    return fig

def make_bar_chart(marks_dict):
    subjects = list(marks_dict.keys())
    values   = list(marks_dict.values())
    colors   = ['#ef4444' if v < 50 else '#f59e0b' if v < 65 else '#22c55e' for v in values]
    n = len(subjects)
    fig = go.Figure(go.Bar(
        x=subjects, y=values,
        marker_color=colors,
        text=[f"{v}%" for v in values],
        textposition='outside',
        textfont=dict(size=12, color='#1e293b'),
        width=0.5,
    ))
    fig.add_hline(y=50, line_dash='dash', line_color='#ef4444',
                  annotation_text='Pass (50)', annotation_position='top right')
    fig.add_hline(y=65, line_dash='dash', line_color='#f59e0b',
                  annotation_text='Good (65)', annotation_position='top right')
    fig.update_layout(
        yaxis=dict(range=[0, 130], gridcolor='#e2e8f0', title='Marks (%)'),
        xaxis=dict(
            tickfont=dict(size=11, color='#1e293b'),
            tickangle=-15,
            range=[-0.5, n - 0.5]),
        paper_bgcolor='white', plot_bgcolor='white',
        margin=dict(t=50, b=80, l=60, r=40),
        width=max(520, n * 100),
        height=450, autosize=False, bargap=0.4,
    )
    return fig

def get_weak(marks_dict):
    weak = []
    for s, m in marks_dict.items():
        if m < 50:   weak.append((s, m, "🔴 Critical"))
        elif m < 65: weak.append((s, m, "🟡 Needs Attention"))
    return sorted(weak, key=lambda x: x[1])

def get_grade(avg):
    if avg >= 85: return "A", "🏆"
    elif avg >= 70: return "B", "⭐"
    elif avg >= 55: return "C", "📚"
    elif avg >= 40: return "D", "⚠️"
    else: return "F", "🔴"

# ── Analyze ───────────────────────────────────────────────────────────────────
def analyze_student(username, full_name, student_type, al_stream,
                    s1m, s2m, s3m, s4m, s5m, s6m, s7m,
                    sci_choice1, sci_choice2,
                    ex1, ex1m, ex2, ex2m, ex3, ex3m,
                    study_hours_day):

    type_key = get_user_type_key(student_type, al_stream)

    # Build marks dict based on student type
    if type_key == "A/L - Science Stream":
        # Physics is fixed, choices for subject 2 & 3
        subj2 = sci_choice1  # Chemistry or ICT
        subj3 = sci_choice2  # Biology or Combined Mathematics
        core  = ["Physics", subj2, subj3]
        vals  = [s1m, s2m, s3m]
    else:
        core = CORE_SUBJECTS.get(type_key, CORE_SUBJECTS["O/L Student"])
        vals = [s1m, s2m, s3m, s4m, s5m, s6m, s7m]

    marks = {}
    for i, subj in enumerate(core):
        if subj and i < len(vals):
            marks[subj] = vals[i]

    extras = []
    for subj, mark in [(ex1, ex1m), (ex2, ex2m), (ex3, ex3m)]:
        if subj and subj != "None" and subj not in marks:
            marks[subj] = mark
            extras.append((subj, mark))

    default_marks = {k: v for k, v in marks.items() if k in SUBJECTS}
    if not default_marks:
        default_marks = dict(list(marks.items())[:3])
    try:
        predicted = model.predict_marks(default_marks, study_hours_day)
    except:
        predicted = dict(marks)
    for subj, mark in extras:
        predicted[subj] = min(100, round(mark + 10, 1)) if mark < 65 else mark
    for s, m in marks.items():
        if s not in predicted:
            predicted[s] = m

    weak     = get_weak(marks)
    avg      = sum(marks.values()) / len(marks)
    pred_avg = sum(predicted.values()) / len(predicted)
    grade, emoji = get_grade(avg)
    save_result(username, type_key, marks, avg)

    type_colors = {
        "O/L Student": "#0ea5e9",
        "A/L - Science Stream": "#10b981",
        "A/L - Commerce Stream": "#f59e0b",
        "A/L - Arts Stream": "#8b5cf6",
        "A/L - Technology Stream": "#ef4444",
        "Campus Student": "#6366f1",
    }
    badge_color = type_colors.get(type_key, "#6366f1")

    summary_html = (
        f"<div style='background:linear-gradient(135deg,#6366f1,#8b5cf6);"
        f"border-radius:16px;padding:24px;color:white;margin-bottom:16px'>"
        f"<div style='display:flex;align-items:center;gap:12px;margin-bottom:8px'>"
        f"<h2 style='margin:0;font-size:1.6rem;color:white'>👤 {full_name}</h2>"
        f"<span style='background:{badge_color};border-radius:20px;padding:4px 14px;"
        f"font-size:.85rem;font-weight:700;color:white'>{type_key}</span></div>"
        f"<div style='display:flex;gap:32px;flex-wrap:wrap;margin-top:12px'>"
        f"<div><div style='font-size:2.2rem;font-weight:700;color:white'>{avg:.1f}%</div>"
        f"<div style='opacity:.85;color:white'>Current Average</div></div>"
        f"<div><div style='font-size:2.2rem;font-weight:700;color:white'>{pred_avg:.1f}%</div>"
        f"<div style='opacity:.85;color:white'>Predicted Average</div></div>"
        f"<div><div style='font-size:2.2rem;font-weight:700;color:white'>{emoji} {grade}</div>"
        f"<div style='opacity:.85;color:white'>Grade</div></div>"
        f"<div><div style='font-size:2.2rem;font-weight:700;color:white'>{len(weak)}</div>"
        f"<div style='opacity:.85;color:white'>Weak Subjects</div></div>"
        f"</div></div>"
    )

    if weak:
        weak_rows = "".join(
            f"<tr style='border-bottom:1px solid #e2e8f0'>"
            f"<td style='padding:10px 12px;color:#1e293b;font-weight:500'>{s}</td>"
            f"<td style='padding:10px 12px;color:#6366f1;font-weight:700'>{m}%</td>"
            f"<td style='padding:10px 12px;color:#1e293b'>{st}</td>"
            f"<td style='padding:10px 12px;color:#16a34a;font-weight:600'>"
            f"→ {predicted.get(s, m):.1f}%</td></tr>"
            for s, m, st in weak)
        weak_html = (
            "<div style='background:#ffffff;border-radius:12px;padding:20px;"
            "border-left:4px solid #ef4444;margin-bottom:16px;"
            "box-shadow:0 1px 4px rgba(0,0,0,0.08)'>"
            "<h3 style='color:#ef4444;margin:0 0 12px 0'>⚠️ Subjects Needing Attention</h3>"
            "<table style='width:100%;border-collapse:collapse;background:#ffffff'>"
            "<tr style='background:#f1f5f9'>"
            "<th style='padding:10px 12px;text-align:left;color:#1e293b'>Subject</th>"
            "<th style='padding:10px 12px;text-align:left;color:#1e293b'>Current</th>"
            "<th style='padding:10px 12px;text-align:left;color:#1e293b'>Status</th>"
            "<th style='padding:10px 12px;text-align:left;color:#1e293b'>Prediction</th>"
            f"</tr>{weak_rows}</table></div>")
    else:
        weak_html = (
            "<div style='background:#f0fdf4;border-radius:12px;padding:16px;"
            "border-left:4px solid #22c55e;margin-bottom:16px'>"
            "<h3 style='color:#16a34a;margin:0'>"
            "✅ Great Job! No critical weak subjects found.</h3></div>")

    weekly_plan, _ = generate_study_plan(dict(marks), study_hours_day)
    plan_rows = ""
    for day, info in weekly_plan.items():
        if day == "Sunday":
            plan_rows += (
                "<tr style='background:#fef9c3'>"
                f"<td style='padding:10px 14px;font-weight:600;color:#1e293b'>{day}</td>"
                f"<td colspan='2' style='padding:10px 14px;color:#854d0e'>"
                f"📝 {info['focus']} ({info['hours']}h)</td></tr>")
        else:
            subj_str = " → ".join(
                f"<b style='color:#4f46e5'>{s}</b> "
                f"<span style='color:#374151'>({h}h)</span>"
                for s, h in info["subjects"])
            plan_rows += (
                "<tr style='border-bottom:1px solid #e2e8f0'>"
                f"<td style='padding:10px 14px;font-weight:600;color:#1e293b'>{day}</td>"
                f"<td style='padding:10px 14px;color:#374151'>{subj_str}</td>"
                f"<td style='padding:10px 14px;color:#6366f1;font-weight:600'>"
                f"{info['total_hours']}h total</td></tr>")

    plan_html = (
        "<div style='background:#ffffff;border-radius:12px;padding:20px;"
        "margin-bottom:16px;box-shadow:0 1px 4px rgba(0,0,0,0.08)'>"
        "<h3 style='color:#1e293b;margin:0 0 14px 0'>📅 Personalized Weekly Study Plan</h3>"
        "<table style='width:100%;border-collapse:collapse;background:#ffffff'>"
        "<tr style='background:#6366f1;color:white;font-weight:600'>"
        "<th style='padding:10px 14px;text-align:left;color:white'>Day</th>"
        "<th style='padding:10px 14px;text-align:left;color:white'>Schedule</th>"
        "<th style='padding:10px 14px;text-align:left;color:white'>Duration</th>"
        f"</tr>{plan_rows}</table></div>")

    tip_subjects = weak if weak else [(s, marks[s]) for s in list(marks.keys())[:3]]
    tips_cards = ""
    for item in tip_subjects:
        subj, mark = item[0], item[1]
        tips = get_tips_for_subject(subj, mark) if subj in SUBJECTS else [
            "📖 Review your notes regularly",
            "✍️ Practice past papers",
            "🎯 Focus on weak areas first",
            "👥 Study with a group"]
        tips_li = "".join(
            f"<li style='margin:6px 0;color:#374151'>{t}</li>" for t in tips)
        tips_cards += (
            "<div style='background:#f8fafc;border-radius:10px;padding:16px;"
            "flex:1;min-width:220px;border:1px solid #e2e8f0'>"
            f"<h4 style='color:#6366f1;margin:0 0 10px 0'>{subj} ({mark}%)</h4>"
            f"<ul style='margin:0;padding-left:18px;font-size:.9rem'>{tips_li}</ul></div>")

    tips_html = (
        "<div style='background:#ffffff;border-radius:12px;padding:20px;"
        "box-shadow:0 1px 4px rgba(0,0,0,0.08)'>"
        "<h3 style='color:#1e293b;margin:0 0 14px 0'>💡 Study Tips</h3>"
        f"<div style='display:flex;gap:12px;flex-wrap:wrap'>{tips_cards}</div></div>")

    user_subjects = list(marks.keys())
    pred_df = pd.DataFrame({
        "Subject":       user_subjects,
        "Current (%)":   [marks[s] for s in user_subjects],
        "Predicted (%)": [round(predicted.get(s, marks[s]), 1) for s in user_subjects],
        "Change":        [f"+{predicted.get(s, marks[s]) - marks[s]:.1f}%"
                          for s in user_subjects],
    })

    return (
        summary_html + weak_html + plan_html + tips_html,
        make_radar_chart(marks),
        make_bar_chart(marks),
        pred_df
    )

# ── UI Constants ──────────────────────────────────────────────────────────────
SC = ("background:linear-gradient(135deg,#6366f1,#818cf8);border-radius:14px;"
      "padding:14px 20px;box-shadow:0 2px 8px rgba(99,102,241,0.25);margin-bottom:4px;")
SL = "font-size:.95rem;font-weight:700;color:white;letter-spacing:0.05em;"

custom_css = """
.gradio-container { max-width: 1000px !important; }
footer { display: none !important; }
"""

with gr.Blocks(
    theme=gr.themes.Soft(primary_hue="indigo", neutral_hue="slate"),
    title="AI Adaptive Learning System",
    css=custom_css,
) as app:

    logged_in      = gr.State(False)
    current_user   = gr.State("")
    current_name   = gr.State("")
    current_stype  = gr.State("")
    current_stream = gr.State("")

    gr.HTML(
        "<div style='text-align:center;padding:28px 0 18px;"
        "background:linear-gradient(135deg,#6366f1,#8b5cf6);"
        "border-radius:16px;margin-bottom:24px;'>"
        "<h1 style='margin:0;font-size:2rem;color:white'>"
        "🎓 AI-Powered Adaptive Learning System</h1>"
        "<p style='margin:8px 0 0;opacity:.9;font-size:1rem;color:white'>"
        "Personalized study plans powered by AI</p></div>"
    )

    # ── AUTH ──────────────────────────────────────────────────────────────────
    with gr.Group(visible=True) as auth_section:
        with gr.Tabs():
            with gr.Tab("🔐 Login"):
                gr.HTML("<div style='text-align:center;margin:16px 0 20px'>"
                        "<h2 style='color:#6366f1;margin:0'>Welcome Back!</h2>"
                        "<p style='color:#64748b;margin:6px 0 0'>"
                        "Login to your account</p></div>")
                login_username = gr.Textbox(
                    label="👤 Username", placeholder="Enter your username")
                login_password = gr.Textbox(
                    label="🔒 Password", placeholder="Enter your password",
                    type="password")
                login_btn = gr.Button("Login →", variant="primary", size="lg")
                login_msg = gr.HTML()

            with gr.Tab("📝 Register"):
                gr.HTML("<div style='text-align:center;margin:16px 0 20px'>"
                        "<h2 style='color:#6366f1;margin:0'>Create Account</h2>"
                        "<p style='color:#64748b;margin:6px 0 0'>"
                        "Join to get started</p></div>")
                reg_fullname = gr.Textbox(
                    label="👤 Full Name", placeholder="Enter your full name")
                reg_username = gr.Textbox(
                    label="🆔 Username", placeholder="Choose a username")
                reg_password = gr.Textbox(
                    label="🔒 Password", placeholder="Min 6 characters",
                    type="password")
                reg_confirm = gr.Textbox(
                    label="🔒 Confirm Password", placeholder="Repeat password",
                    type="password")
                with gr.Row():
                    with gr.Column():
                        reg_stype = gr.Dropdown(
                            choices=STUDENT_TYPES, value="O/L Student",
                            label="🎓 Student Type", interactive=True)
                    with gr.Column():
                        reg_stream = gr.Dropdown(
                            choices=AL_STREAMS, value="Science Stream",
                            label="📚 A/L Stream (A/L students only)",
                            interactive=True, visible=False)
                reg_btn = gr.Button("Register →", variant="primary", size="lg")
                reg_msg = gr.HTML()

                def toggle_stream(stype):
                    return gr.update(visible=(stype == "A/L Student"))
                reg_stype.change(
                    fn=toggle_stream, inputs=[reg_stype], outputs=[reg_stream])

    # ── MAIN ──────────────────────────────────────────────────────────────────
    with gr.Group(visible=False) as main_section:
        welcome_bar = gr.HTML()

        with gr.Tabs():

            # ── Analyze Tab ───────────────────────────────────────────────────
            with gr.Tab("📊 Analyze"):
                with gr.Row():
                    with gr.Column():
                        gr.HTML(
                            "<div style='font-size:.8rem;font-weight:700;color:#6366f1;"
                            "text-transform:uppercase;letter-spacing:.07em;margin-bottom:6px'>"
                            "⏰ Available Study Hours per Day</div>")
                        study_hours_day = gr.Slider(
                            1, 24, value=6, step=0.5,
                            show_label=False, container=False)

                gr.HTML("<div style='height:12px'></div>")
                gr.HTML(
                    "<div style='font-size:1rem;font-weight:700;color:#6366f1;"
                    "margin:4px 0 12px 0'>📊 Enter Your Subject Marks</div>")

                # ── Science Stream choice dropdowns (hidden by default) ────────
                with gr.Row(visible=False) as science_choices_row:
                    with gr.Column():
                        gr.HTML(
                            "<div style='font-size:.85rem;font-weight:600;color:#10b981;"
                            "margin-bottom:6px'>🔬 Select Subject 2</div>")
                        sci_choice1 = gr.Radio(
                            choices=["Chemistry", "ICT"],
                            value="Chemistry",
                            label="Chemistry or ICT",
                            interactive=True)
                    with gr.Column():
                        gr.HTML(
                            "<div style='font-size:.85rem;font-weight:600;color:#10b981;"
                            "margin-bottom:6px'>🔬 Select Subject 3</div>")
                        sci_choice2 = gr.Radio(
                            choices=["Biology", "Combined Mathematics"],
                            value="Biology",
                            label="Biology or Combined Mathematics",
                            interactive=True)

                gr.HTML("<div style='height:8px'></div>")

                with gr.Row(equal_height=True):
                    with gr.Column():
                        lbl1 = gr.HTML(
                            f"<div style='{SC}'><span style='{SL}'>Subject 1</span></div>")
                        s1m = gr.Slider(0, 100, value=65, step=1, label="Subject 1 (%)")
                    with gr.Column():
                        lbl2 = gr.HTML(
                            f"<div style='{SC}'><span style='{SL}'>Subject 2</span></div>")
                        s2m = gr.Slider(0, 100, value=65, step=1, label="Subject 2 (%)")
                    with gr.Column():
                        lbl3 = gr.HTML(
                            f"<div style='{SC}'><span style='{SL}'>Subject 3</span></div>")
                        s3m = gr.Slider(0, 100, value=65, step=1, label="Subject 3 (%)")

                gr.HTML("<div style='height:8px'></div>")

                with gr.Row(equal_height=True):
                    with gr.Column():
                        lbl4 = gr.HTML(
                            f"<div style='{SC}'><span style='{SL}'>Subject 4</span></div>")
                        s4m = gr.Slider(0, 100, value=65, step=1, label="Subject 4 (%)")
                    with gr.Column():
                        lbl5 = gr.HTML(
                            f"<div style='{SC}'><span style='{SL}'>Subject 5</span></div>")
                        s5m = gr.Slider(0, 100, value=65, step=1, label="Subject 5 (%)")
                    with gr.Column():
                        lbl6 = gr.HTML(
                            f"<div style='{SC}'><span style='{SL}'>Subject 6</span></div>")
                        s6m = gr.Slider(0, 100, value=65, step=1, label="Subject 6 (%)")

                gr.HTML("<div style='height:8px'></div>")

                with gr.Row():
                    with gr.Column(scale=1):
                        lbl7 = gr.HTML(
                            f"<div style='{SC}'><span style='{SL}'>Subject 7</span></div>")
                        s7m = gr.Slider(0, 100, value=65, step=1, label="Subject 7 (%)")
                    with gr.Column(scale=2):
                        gr.HTML("<div style='height:8px'></div>")

                gr.HTML("<div style='height:16px'></div>")
                gr.HTML(
                    "<div style='font-size:1rem;font-weight:700;color:#0ea5e9;"
                    "margin:4px 0 12px 0'>➕ Add Extra Subjects (Optional)</div>")

                with gr.Row():
                    with gr.Column():
                        ex1 = gr.Dropdown(
                            choices=["None"], value="None",
                            label="📚 Extra Subject 1", interactive=True)
                        ex1m = gr.Slider(0, 100, value=65, step=1, label="Marks (%)")
                    with gr.Column():
                        ex2 = gr.Dropdown(
                            choices=["None"], value="None",
                            label="📚 Extra Subject 2", interactive=True)
                        ex2m = gr.Slider(0, 100, value=65, step=1, label="Marks (%)")
                    with gr.Column():
                        ex3 = gr.Dropdown(
                            choices=["None"], value="None",
                            label="📚 Extra Subject 3", interactive=True)
                        ex3m = gr.Slider(0, 100, value=65, step=1, label="Marks (%)")

                gr.HTML("<div style='height:12px'></div>")
                analyze_btn = gr.Button(
                    "🚀 Analyze & Generate Study Plan",
                    variant="primary", size="lg")

                with gr.Tabs():
                    with gr.Tab("📊 Dashboard"):
                        result_html = gr.HTML()
                    with gr.Tab("📈 Performance Charts"):
                        with gr.Row():
                            with gr.Column(scale=1):
                                radar_chart = gr.Plot(label="Subject Performance Radar")
                            with gr.Column(scale=1):
                                bar_chart = gr.Plot(label="Marks vs Benchmarks")
                    with gr.Tab("🔮 Predictions"):
                        pred_table = gr.Dataframe(
                            label="AI Predicted Future Marks", interactive=False)

            # History Tab
            with gr.Tab("📜 My History"):
                history_btn   = gr.Button("🔄 Load My Results", variant="secondary")
                history_table = gr.Dataframe(
                    label="My Previous Results", interactive=False)

            # Settings Tab
            with gr.Tab("⚙️ Settings"):
                gr.HTML(
                    "<div style='background:linear-gradient(135deg,#6366f1,#8b5cf6);"
                    "border-radius:14px;padding:20px;margin-bottom:20px'>"
                    "<h2 style='color:white;margin:0;font-size:1.4rem'>"
                    "🎓 AI-Powered Adaptive Learning System</h2>"
                    "<p style='color:rgba(255,255,255,0.9);margin:6px 0 0'>"
                    "Version 1.0.0</p></div>")
                gr.HTML(
                    "<div style='background:#ffffff;border-radius:12px;padding:20px;"
                    "margin-bottom:16px;box-shadow:0 1px 4px rgba(0,0,0,0.08);"
                    "border:1px solid #e2e8f0'>"
                    "<h3 style='color:#1e293b;margin:0 0 10px 0'>📋 About This System</h3>"
                    "<p style='color:#374151;margin:0;line-height:1.6'>"
                    "This AI-powered system helps students identify weak subjects and manage "
                    "study time effectively using Machine Learning. It analyzes your marks "
                    "and generates a personalized weekly study plan.</p></div>")
                gr.HTML(
                    "<div style='background:#ffffff;border-radius:12px;padding:20px;"
                    "margin-bottom:16px;box-shadow:0 1px 4px rgba(0,0,0,0.08);"
                    "border:1px solid #e2e8f0'>"
                    "<h3 style='color:#1e293b;margin:0 0 16px 0'>🤖 AI Technology Used</h3>"
                    "<table style='width:100%;border-collapse:collapse'>"
                    "<tr style='border-bottom:1px solid #f1f5f9'><td style='padding:10px 0;color:#6366f1;font-weight:600;width:180px'>Algorithm</td><td style='padding:10px 0;color:#1e293b'>Random Forest (Supervised ML)</td></tr>"
                    "<tr style='border-bottom:1px solid #f1f5f9'><td style='padding:10px 0;color:#6366f1;font-weight:600'>Regression</td><td style='padding:10px 0;color:#1e293b'>Score Prediction</td></tr>"
                    "<tr style='border-bottom:1px solid #f1f5f9'><td style='padding:10px 0;color:#6366f1;font-weight:600'>Classification</td><td style='padding:10px 0;color:#1e293b'>Weak Subject Detection</td></tr>"
                    "<tr style='border-bottom:1px solid #f1f5f9'><td style='padding:10px 0;color:#6366f1;font-weight:600'>Machine Learning</td><td style='padding:10px 0;color:#1e293b'>Scikit-learn</td></tr>"
                    "<tr style='border-bottom:1px solid #f1f5f9'><td style='padding:10px 0;color:#6366f1;font-weight:600'>Data Processing</td><td style='padding:10px 0;color:#1e293b'>Pandas, NumPy</td></tr>"
                    "<tr style='border-bottom:1px solid #f1f5f9'><td style='padding:10px 0;color:#6366f1;font-weight:600'>Visualization</td><td style='padding:10px 0;color:#1e293b'>Plotly</td></tr>"
                    "<tr style='border-bottom:1px solid #f1f5f9'><td style='padding:10px 0;color:#6366f1;font-weight:600'>Web Framework</td><td style='padding:10px 0;color:#1e293b'>Gradio</td></tr>"
                    "<tr><td style='padding:10px 0;color:#6366f1;font-weight:600'>Database</td><td style='padding:10px 0;color:#1e293b'>SQLite</td></tr>"
                    "</table></div>")
                gr.HTML(
                    "<div style='background:#ffffff;border-radius:12px;padding:20px;"
                    "box-shadow:0 1px 4px rgba(0,0,0,0.08);border:1px solid #e2e8f0'>"
                    "<h3 style='color:#1e293b;margin:0 0 14px 0'>👨‍💻 Developer</h3>"
                    "<table style='width:100%;border-collapse:collapse'>"
                    "<tr style='border-bottom:1px solid #f1f5f9'><td style='padding:10px 0;color:#6366f1;font-weight:600;width:120px'>Name</td><td style='padding:10px 0;color:#1e293b'>Thamuditha Sandeepa</td></tr>"
                    "<tr style='border-bottom:1px solid #f1f5f9'><td style='padding:10px 0;color:#6366f1;font-weight:600'>Project</td><td style='padding:10px 0;color:#1e293b'>AI-Powered Adaptive Learning &amp; Performance Prediction System</td></tr>"
                    "<tr><td style='padding:10px 0;color:#6366f1;font-weight:600'>Course</td><td style='padding:10px 0;color:#1e293b'>Final Year AI Course Project</td></tr>"
                    "</table></div>")

        logout_btn = gr.Button("🚪 Logout", variant="secondary")

    gr.HTML(
        "<div style='text-align:center;padding:16px;color:#94a3b8;font-size:.85rem'>"
        "Built with by Thamuditha Sandeepa | "
        "AI-Powered Adaptive Learning System</div>")

    # ── Helpers ───────────────────────────────────────────────────────────────
    def build_subject_labels(stype, stream):
        key  = get_user_type_key(stype, stream)
        opts = OPTIONAL_SUBJECTS.get(key, ["None"])
        icons = ["📐", "📖", "📝", "🌍", "💡", "🎨", "🏃"]

        if key == "A/L - Science Stream":
            # Physics fixed, others chosen via radio
            lbls = []
            lbls.append(gr.update(
                value=f"<div style='{SC}'><span style='{SL}'>🔬 Physics</span></div>",
                visible=True))
            lbls.append(gr.update(
                value=f"<div style='{SC}'><span style='{SL}'>🧪 Subject 2 (Selected Above)</span></div>",
                visible=True))
            lbls.append(gr.update(
                value=f"<div style='{SC}'><span style='{SL}'>🧬 Subject 3 (Selected Above)</span></div>",
                visible=True))
            for i in range(3, 7):
                lbls.append(gr.update(visible=False))

            slider_updates = []
            for i in range(3):
                slider_updates.append(gr.update(
                    label=f"Subject {i+1} (%)", visible=True))
            for i in range(3, 7):
                slider_updates.append(gr.update(visible=False))

            return (
                lbls +
                slider_updates +
                [gr.update(choices=opts, value="None")] * 3 +
                [gr.update(visible=True)]  # show science choices row
            )
        else:
            core = CORE_SUBJECTS.get(key, CORE_SUBJECTS["O/L Student"])
            lbls = []
            for i in range(7):
                name    = core[i] if i < len(core) else f"Subject {i+1}"
                ico     = icons[i] if i < len(icons) else "📚"
                visible = i < len(core)
                lbls.append(gr.update(
                    value=f"<div style='{SC}'><span style='{SL}'>{ico} {name}</span></div>",
                    visible=visible))

            slider_updates = []
            for i in range(7):
                name    = core[i] if i < len(core) else f"Subject {i+1}"
                visible = i < len(core)
                slider_updates.append(gr.update(label=f"{name} (%)", visible=visible))

            return (
                lbls +
                slider_updates +
                [gr.update(choices=opts, value="None")] * 3 +
                [gr.update(visible=False)]  # hide science choices row
            )

    # ── Login ─────────────────────────────────────────────────────────────────
    def handle_login(username, password):
        msg, success, full_name, stype, stream = login_user(username, password)
        if success:
            key = get_user_type_key(stype, stream)
            badge_colors = {
                "O/L Student": "#0ea5e9",
                "A/L - Science Stream": "#10b981",
                "A/L - Commerce Stream": "#f59e0b",
                "A/L - Arts Stream": "#8b5cf6",
                "A/L - Technology Stream": "#ef4444",
                "Campus Student": "#6366f1",
            }
            bc = badge_colors.get(key, "#6366f1")
            welcome = (
                f"<div style='background:linear-gradient(135deg,#6366f1,#8b5cf6);"
                f"border-radius:12px;padding:14px 20px;color:white;margin-bottom:16px;"
                f"display:flex;justify-content:space-between;align-items:center'>"
                f"<span style='font-size:1.1rem;font-weight:600;color:white'>"
                f"👋 Welcome, {full_name}!</span>"
                f"<span style='background:{bc};border-radius:20px;padding:3px 12px;"
                f"font-size:.82rem;font-weight:700;color:white'>{key}</span></div>")

            updates = build_subject_labels(stype, stream)
            return (
                gr.update(value=f"<p style='color:green'>{msg}</p>"),
                gr.update(visible=False),
                gr.update(visible=True),
                True, username, full_name, stype, stream,
                gr.update(value=welcome),
                *updates)
        return (
            gr.update(value=f"<p style='color:red'>{msg}</p>"),
            gr.update(visible=True),
            gr.update(visible=False),
            False, "", "", "", "",
            gr.update(value=""),
            *([gr.update()] * 18))

    login_btn.click(
        fn=handle_login,
        inputs=[login_username, login_password],
        outputs=[login_msg, auth_section, main_section,
                 logged_in, current_user, current_name,
                 current_stype, current_stream, welcome_bar,
                 lbl1, lbl2, lbl3, lbl4, lbl5, lbl6, lbl7,
                 s1m, s2m, s3m, s4m, s5m, s6m, s7m,
                 ex1, ex2, ex3,
                 science_choices_row])

    # ── Register ──────────────────────────────────────────────────────────────
    def handle_register(full_name, username, password, confirm, stype, stream):
        msg, ok = register_user(username, password, confirm, full_name, stype, stream)
        return gr.update(value=f"<p style='color:{'green' if ok else 'red'}'>{msg}</p>")

    reg_btn.click(
        fn=handle_register,
        inputs=[reg_fullname, reg_username, reg_password,
                reg_confirm, reg_stype, reg_stream],
        outputs=[reg_msg])

    # ── Analyze ───────────────────────────────────────────────────────────────
    analyze_btn.click(
        fn=analyze_student,
        inputs=[current_user, current_name, current_stype, current_stream,
                s1m, s2m, s3m, s4m, s5m, s6m, s7m,
                sci_choice1, sci_choice2,
                ex1, ex1m, ex2, ex2m, ex3, ex3m,
                study_hours_day],
        outputs=[result_html, radar_chart, bar_chart, pred_table])

    # ── History ───────────────────────────────────────────────────────────────
    def handle_history(username):
        result = get_history(username)
        if result is None:
            return pd.DataFrame({"Message": ["No results found yet!"]})
        return result

    history_btn.click(
        fn=handle_history,
        inputs=[current_user],
        outputs=[history_table])

    # ── Logout ────────────────────────────────────────────────────────────────
    def handle_logout():
        return (
            gr.update(visible=True),
            gr.update(visible=False),
            False, "", "", "", "",
            gr.update(value=""))

    logout_btn.click(
        fn=handle_logout,
        outputs=[auth_section, main_section,
                 logged_in, current_user, current_name,
                 current_stype, current_stream, welcome_bar])

if __name__ == "__main__":
    app.launch(share=False, server_port=7860)