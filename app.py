"""Student Academic Performance Dashboard
Faculty-facing prototype (Electronics and Communication Engineering).
Inspired by the Karunya portal style - NOT an official Karunya EduServe application.
All data is fictional demo data. Run with:  streamlit run app.py
"""
from __future__ import annotations

import html
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

try:
    import pdfplumber
except ImportError:  # PDF support is optional
    pdfplumber = None

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------
BASE = Path(__file__).parent
DATA_DIR = BASE / "data"
LOGO_PATH = BASE / "assets" / "karunya_logo.png"
STAFF = "Diana Andhrusia"
DEPT = "Electronics and Communication Engineering"
IA_MAX = 40
IA_COLS = ["IA1", "IA2", "IA3"]

PAGES = ["Dashboard", "Individual Student Analysis", "Whole-Class Analysis"]
CATS = ["MAINTAIN", "PRACTICE", "NEEDS ATTENTION", "HIGH PRIORITY"]
INCOMPLETE = "INCOMPLETE"
CAT_COLORS = {"MAINTAIN": "#43a047", "PRACTICE": "#2f80ed", "NEEDS ATTENTION": "#fbbc04",
              "HIGH PRIORITY": "#e53935", INCOMPLETE: "#8895ad"}
CAT_RANGES = {"MAINTAIN": "90 - 100%", "PRACTICE": "70 - <90%",
              "NEEDS ATTENTION": "50 - <70%", "HIGH PRIORITY": "< 50%"}
CAT_ADVICE = {
    "MAINTAIN": "Performance is strong. Continue the current study approach.",
    "PRACTICE": "Continue practising to improve consistency and accuracy.",
    "NEEDS ATTENTION": "Revise important concepts and practise more questions.",
    "HIGH PRIORITY": "Prioritise this subject and create a focused improvement plan.",
    INCOMPLETE: "One or more IA marks are missing - recommendation not assigned.",
}

ALIASES = {
    "register_no": ["register_no", "reg_no", "regno", "register_number", "registration_no",
                    "registration_number", "roll_no", "rollno"],
    "student_name": ["student_name", "name", "student", "studentname"],
    "subject": ["subject", "subject_name", "course", "course_name"],
    "subject_code": ["subject_code", "course_code", "code"],
    "marks_obtained": ["marks_obtained", "marks", "obtained_marks", "mark", "score"],
    "max_marks": ["max_marks", "maximum_marks", "max", "total_marks", "out_of"],
    "IA1": ["ia1", "ia_1", "internal_1", "ia1_marks"],
    "IA2": ["ia2", "ia_2", "internal_2", "ia2_marks"],
    "IA3": ["ia3", "ia_3", "internal_3", "ia3_marks"],
}


# ----------------------------------------------------------------------------
# Core calculations (single source of truth for thresholds)
# ----------------------------------------------------------------------------
def classify(pct) -> str:
    """90-100 MAINTAIN | 70-<90 PRACTICE | 50-<70 NEEDS ATTENTION | <50 HIGH PRIORITY."""
    if pct is None or pd.isna(pct):
        return INCOMPLETE
    p = round(float(pct), 6)  # protects exact boundaries from float noise
    if p >= 90:
        return "MAINTAIN"
    if p >= 70:
        return "PRACTICE"
    if p >= 50:
        return "NEEDS ATTENTION"
    return "HIGH PRIORITY"


def add_ia_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Adds Average Marks, Average % and Recommendation. Incomplete rows are never treated as zero."""
    df = df.copy()
    ia = df[IA_COLS].apply(pd.to_numeric, errors="coerce")
    df[IA_COLS] = ia
    complete = ia.notna().all(axis=1)
    mean = ia.mean(axis=1)
    df["Average Marks"] = mean.where(complete).round(2)
    df["Average %"] = (mean / IA_MAX * 100).where(complete).round(6)
    df["Recommendation"] = df["Average %"].map(classify)
    return df


def category_counts(series: pd.Series) -> dict:
    vc = series.value_counts()
    return {c: int(vc.get(c, 0)) for c in CATS}


def fmt_pct(v) -> str:
    return "N/A" if pd.isna(v) else f"{v:.1f}%"


def fmt_mark(v) -> str:
    return "Missing" if pd.isna(v) else f"{v:g}"


# ----------------------------------------------------------------------------
# Data loading
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_data():
    required = {
        "demo_students": ["register_no", "student_name", "department", "semester"],
        "demo_marks": ["register_no", "subject_code", "subject"] + IA_COLS,
        "demo_attendance": ["register_no", "subject_code", "classes_attended", "classes_held"],
    }
    frames, errors, warns = {}, [], []
    for name, cols in required.items():
        path = DATA_DIR / f"{name}.csv"
        if not path.exists():
            errors.append(f"Missing data file: data/{name}.csv")
            continue
        try:
            df = pd.read_csv(path, dtype=str).apply(lambda c: c.str.strip())
        except Exception as exc:  # noqa: BLE001
            errors.append(f"Could not read data/{name}.csv: {exc}")
            continue
        missing = [c for c in cols if c not in df.columns]
        if missing:
            errors.append(f"data/{name}.csv is missing column(s): {', '.join(missing)}")
            continue
        frames[name] = df
    if errors:
        return None, None, None, errors, warns

    students, marks, att = frames["demo_students"], frames["demo_marks"], frames["demo_attendance"]
    if students["register_no"].duplicated().any():
        warns.append("Duplicate register numbers in demo_students.csv - first occurrence kept.")
        students = students.drop_duplicates("register_no")
    marks[IA_COLS] = marks[IA_COLS].apply(pd.to_numeric, errors="coerce")
    bad = ((marks[IA_COLS] < 0) | (marks[IA_COLS] > IA_MAX)).any(axis=1)
    if bad.any():
        warns.append(f"{int(bad.sum())} marks row(s) had IA values outside 0-{IA_MAX}; those values were ignored.")
        for c in IA_COLS:
            marks.loc[(marks[c] < 0) | (marks[c] > IA_MAX), c] = np.nan
    if marks.duplicated(["register_no", "subject_code"]).any():
        warns.append("Duplicate student-subject rows in demo_marks.csv - first occurrence kept.")
        marks = marks.drop_duplicates(["register_no", "subject_code"])
    orphan = ~marks["register_no"].isin(students["register_no"])
    if orphan.any():
        warns.append(f"{int(orphan.sum())} marks row(s) have register numbers not in demo_students.csv.")
    for c in ["classes_attended", "classes_held"]:
        att[c] = pd.to_numeric(att[c], errors="coerce")
    att = att.drop_duplicates(["register_no", "subject_code"])
    return students.reset_index(drop=True), marks.reset_index(drop=True), att.reset_index(drop=True), errors, warns


def student_report(reg: str, marks: pd.DataFrame, att: pd.DataFrame) -> pd.DataFrame:
    """Merge on register_no + subject_code (never on names)."""
    m = marks[marks["register_no"] == reg]
    a = att[att["register_no"] == reg][["subject_code", "classes_attended", "classes_held"]]
    rep = m.merge(a, on="subject_code", how="left")
    rep = add_ia_metrics(rep)
    ok = rep["classes_held"].fillna(0) > 0
    rep["Attendance %"] = (rep["classes_attended"] / rep["classes_held"] * 100).where(ok).round(1)
    return rep


# ----------------------------------------------------------------------------
# UI helpers
# ----------------------------------------------------------------------------
def md(markup: str):
    """Render HTML safely through markdown (strips indentation so it is not read as a code block)."""
    st.markdown("".join(line.strip() for line in markup.splitlines()), unsafe_allow_html=True)


def esc(v) -> str:
    return html.escape(str(v))


def html_table(df: pd.DataFrame, badge_col: str | None = None) -> str:
    head = "".join(f"<th>{esc(c)}</th>" for c in df.columns)
    rows = []
    for _, r in df.iterrows():
        cells = []
        for c in df.columns:
            v = r[c]
            if c == badge_col:
                color = CAT_COLORS.get(v, "#8895ad")
                txt = "#1f2f4d" if v == "NEEDS ATTENTION" else "#fff"
                cells.append(f'<td><span class="badge" style="background:{color};color:{txt}">{esc(v)}</span></td>')
            else:
                cells.append(f"<td>{esc(v)}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return f'<div class="tbl-wrap"><table class="tbl"><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


def go(page: str):
    st.session_state["page"] = page


def inject_css():
    st.markdown("""<style>
.stApp{background:#eef3fa;font-family:"Inter","Segoe UI",Roboto,Arial,sans-serif;color:#1f2f4d}
#MainMenu,footer{visibility:hidden}
header[data-testid="stHeader"]{background:transparent}
.block-container{padding:1.2rem 2rem 2rem;max-width:1450px}
section[data-testid="stSidebar"]{background:#fff;border-right:1px solid #e2e8f2}
section[data-testid="stSidebar"] .block-container{padding-top:1rem}
.logo-fallback{font-size:1.9rem;font-weight:900;color:#c62828;letter-spacing:.5px;padding:6px 4px 14px}
.side-note{font-size:.75rem;color:#7a8bab;line-height:1.4;border-top:1px solid #e6ecf5;padding-top:12px;margin-top:18px}
/* buttons */
[data-testid="stBaseButton-primary"],[data-testid="stBaseButton-secondary"]{border-radius:10px;font-weight:600;width:100%}
[data-testid="stBaseButton-primary"]{background:#1d6fe8;border:1px solid #1d6fe8}
[data-testid="stBaseButton-primary"] p{color:#fff}
[data-testid="stBaseButton-primary"]:hover{background:#1559c2;border-color:#1559c2}
[data-testid="stBaseButton-secondary"]{background:#fff;border:1px solid #1d6fe8}
[data-testid="stBaseButton-secondary"] p{color:#1d6fe8}
section[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"]{background:transparent;border:1px solid transparent}
section[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] p{color:#0f2a5a}
section[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"]:hover{background:#eef4ff}
section[data-testid="stSidebar"] button{justify-content:flex-start;padding:.6rem .9rem;font-size:1rem}
/* header */
.hdr{background:linear-gradient(100deg,#d6e6fb 0%,#e9f2fd 55%,#cbdff7 100%);border:1px solid #d3e2f6;border-radius:16px;
padding:20px 28px;display:flex;justify-content:space-between;align-items:center;gap:16px;flex-wrap:wrap;margin-bottom:16px}
.hdr .t{font-size:1.7rem;font-weight:800;color:#0f2a5a;line-height:1.2}
.hdr .sub{color:#3f5b86;font-size:.95rem;margin-top:4px}
.hdr .staff{text-align:right;color:#3f5b86;font-size:.9rem}
.hdr .staff b{display:block;color:#0f2a5a;font-size:1.05rem}
/* stats */
.stat{background:#fff;border:1px solid #e3eaf5;border-radius:14px;padding:16px 22px;display:flex;align-items:center;gap:18px;
box-shadow:0 2px 8px rgba(30,64,120,.06);height:100%}
.ico{width:56px;height:56px;border-radius:50%;background:#e3efff;color:#1d6fe8;display:flex;align-items:center;justify-content:center;font-size:1.5rem;flex:none}
.stat .lbl{color:#5a6f92;font-size:.9rem}
.stat .num{color:#0f2a5a;font-size:2rem;font-weight:800;line-height:1.1}
.stat .sm{color:#6c80a0;font-size:.85rem}
/* cards */
[class*="st-key-card"]{background:#fff;border:1px solid #e3eaf5;border-radius:14px;padding:16px 18px;box-shadow:0 2px 8px rgba(30,64,120,.06)}
.ctitle{font-size:1.15rem;font-weight:800;color:#0f2a5a;margin:0 0 10px}
.muted{color:#6c80a0;font-size:.82rem}
.tbl-wrap{overflow-x:auto;border:1px solid #e3eaf5;border-radius:10px}
.tbl{width:100%;border-collapse:collapse;font-size:.92rem;color:#1f2f4d}
.tbl th{background:#e9f1fc;color:#0f2a5a;text-align:left;padding:9px 12px;font-weight:700;white-space:nowrap}
.tbl td{padding:9px 12px;border-top:1px solid #edf1f8}
.badge{display:inline-block;padding:3px 10px;border-radius:999px;font-size:.74rem;font-weight:700;white-space:nowrap}
.act{background:#eaf2ff;border:1px solid #d6e5fb;border-radius:12px;padding:14px 16px;display:flex;align-items:center;gap:16px;margin-bottom:6px}
.act .t{font-weight:800;color:#0f2a5a;font-size:1.05rem}
.act .d{color:#4a5f82;font-size:.88rem}
.arrow{width:34px;height:34px;border-radius:50%;background:#1d6fe8;color:#fff;display:flex;align-items:center;justify-content:center;flex:none;margin-left:auto}
.info-grid{display:flex;flex-wrap:wrap;gap:12px 36px}
.info-grid div span{display:block;color:#6c80a0;font-size:.78rem}
.info-grid div b{color:#0f2a5a;font-size:1.02rem}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin:6px 0 4px}
.tile{background:#fff;border:1px solid #e3eaf5;border-top:4px solid;border-radius:12px;padding:12px 14px}
.tile b{font-size:1.6rem;color:#0f2a5a;display:block;line-height:1.1}
.tile span{font-size:.8rem;color:#5a6f92}
</style>""", unsafe_allow_html=True)


def sidebar():
    with st.sidebar:
        if LOGO_PATH.exists():
            st.image(str(LOGO_PATH), width=190)
        else:
            md('<div class="logo-fallback">KARUNYA</div>')
        for i, p in enumerate(PAGES):
            active = st.session_state["page"] == p
            st.button(p, key=f"nav_{i}", type="primary" if active else "secondary", on_click=go, args=(p,))
        md('<div class="side-note">Demo prototype using fictional data. Inspired by the Karunya portal style; '
           'not an official Karunya EduServe application and not connected to any university system.</div>')


def header(sub: str):
    md(f'<div class="hdr"><div><div class="t">Student Academic Performance Dashboard</div>'
       f'<div class="sub">{esc(sub)}</div></div>'
       f'<div class="staff"><b>{esc(STAFF)}</b>Faculty &middot; {esc(DEPT)}</div></div>')


def category_chart(counts: dict, height: int = 300) -> go.Figure:
    labels = [f"{c.title()}<br>({CAT_RANGES[c]})" for c in CATS]
    vals = [counts[c] for c in CATS]
    fig = go.Figure(go.Bar(x=labels, y=vals, text=vals, textposition="outside", cliponaxis=False,
                           marker_color=[CAT_COLORS[c] for c in CATS], hovertemplate="%{x}: %{y} students<extra></extra>"))
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=20, b=10), showlegend=False,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      yaxis=dict(title="No. of Students", range=[0, max(max(vals), 1) * 1.25], gridcolor="#e8eef7", rangemode="tozero"),
                      xaxis=dict(tickangle=0, tickfont=dict(size=11)), font=dict(color="#1f2f4d"))
    return fig


def tiles(counts: dict):
    md('<div class="tiles">' + "".join(
        f'<div class="tile" style="border-top-color:{CAT_COLORS[c]}"><b>{counts[c]}</b><span>{c.title()} ({CAT_RANGES[c]})</span></div>'
        for c in CATS) + "</div>")


# ----------------------------------------------------------------------------
# Page 1 - Dashboard
# ----------------------------------------------------------------------------
def page_dashboard(students, marks, att):
    header("Faculty dashboard - ECE internal assessment overview")
    n_students = students["register_no"].nunique()
    subjects = marks[["subject_code", "subject"]].drop_duplicates("subject_code").reset_index(drop=True)
    stats = [("&#128101;", "Assigned Students", n_students, "Students"),
             ("&#128214;", "Subjects Managed", len(subjects), "Subjects"),
             ("&#128196;", "Total Records", len(marks), f"IA Marks ({n_students} &times; {len(subjects)} subjects)")]
    for col, (icon, lbl, num, sm) in zip(st.columns(3), stats):
        with col:
            md(f'<div class="stat"><div class="ico">{icon}</div><div><div class="lbl">{lbl}</div>'
               f'<div class="num">{num}</div><div class="sm">{sm}</div></div></div>')
    st.write("")

    left, right = st.columns([1.15, 1])
    with left:
        with st.container(key="card_subjects"):
            md(f'<div class="ctitle">Subjects ({len(subjects)})</div>')
            t = pd.DataFrame({"S. No.": range(1, len(subjects) + 1), "Subject Code": subjects["subject_code"],
                              "Subject Name": subjects["subject"]})
            md(html_table(t))
    with right:
        with st.container(key="card_actions"):
            md('<div class="ctitle">Quick Actions</div>')
            for icon, title, desc, page in [
                ("&#128100;", "Individual Student Analysis",
                 "Search for a student and view subject-wise IA marks, performance and recommendations.", PAGES[1]),
                ("&#128101;", "Whole-Class Analysis",
                 "Upload class marks and analyse overall performance with recommendations.", PAGES[2])]:
                md(f'<div class="act"><div class="ico">{icon}</div><div><div class="t">{title}</div>'
                   f'<div class="d">{desc}</div></div><div class="arrow">&rarr;</div></div>')
                st.button(f"Open {title}", key=f"qa_{page}", type="primary", on_click=go, args=(page,))

    st.write("")
    left, right = st.columns([1, 1.1])
    with left:
        with st.container(key="card_recent"):
            md('<div class="ctitle">Recent Analysis</div>')
            regs = students["register_no"].tolist()
            sample = pd.DataFrame([
                ("15 Sep 2026 06:12 PM", "Class Analysis", f"{subjects.subject[0]} ({subjects.subject_code[0]})"),
                ("15 Sep 2026 05:48 PM", "Student Analysis", regs[min(33, len(regs) - 1)]),
                ("14 Sep 2026 11:30 AM", "Class Analysis", f"{subjects.subject[4]} ({subjects.subject_code[4]})"),
                ("14 Sep 2026 10:15 AM", "Student Analysis", regs[min(11, len(regs) - 1)]),
            ], columns=["Date & Time", "Type", "Details"])
            md(html_table(sample))
            md('<div class="muted" style="margin-top:8px">Sample demonstration entries - not real system activity.</div>')
    with right:
        with st.container(key="card_chart"):
            c1, c2 = st.columns([1.2, 1])
            with c1:
                md('<div class="ctitle" style="margin-top:8px">Class Performance Overview</div>')
            with c2:
                label = dict(zip(subjects["subject_code"], subjects["subject_code"] + " - " + subjects["subject"]))
                code = st.selectbox("Select Subject", subjects["subject_code"].tolist(), format_func=label.get)
            sub = add_ia_metrics(marks[marks["subject_code"] == code])
            counts = category_counts(sub["Recommendation"])
            st.plotly_chart(category_chart(counts, 300), config={"displayModeBar": False}, key="dash_chart")
            inc = int((sub["Recommendation"] == INCOMPLETE).sum())
            if inc:
                st.caption(f"{inc} record(s) with missing IA marks are excluded from the chart.")


# ----------------------------------------------------------------------------
# Page 2 - Individual Student Analysis
# ----------------------------------------------------------------------------
def page_student(students, marks, att):
    header("Individual Student Analysis - search a student and review IA performance")
    with st.container(key="card_search"):
        q = st.text_input("Search by student name or register number", placeholder="e.g. URK23EC6034 or Anita").strip()
    if not q:
        st.info("Enter a name or register number. Partial text and any letter case are accepted.")
        return
    mask = (students["student_name"].str.contains(q, case=False, regex=False, na=False)
            | students["register_no"].str.contains(q, case=False, regex=False, na=False))
    found = students[mask]
    if found.empty:
        st.warning(f'No student found for "{q}". Check the spelling or register number.')
        return
    exact = found[found["register_no"].str.lower() == q.lower()]
    if len(exact) == 1:
        found = exact
    if len(found) > 1:
        labels = dict(zip(found["register_no"], found["register_no"] + " - " + found["student_name"]))
        st.write(f"**{len(found)} students match.** Select the correct student:")
        reg = st.selectbox("Select student", found["register_no"].tolist(), format_func=labels.get)
    else:
        reg = found.iloc[0]["register_no"]
    stu = students[students["register_no"] == reg].iloc[0]
    na = lambda v: "N/A" if pd.isna(v) or str(v).strip() == "" else v  # noqa: E731
    md(f'<div class="info-grid" style="background:#fff;border:1px solid #e3eaf5;border-radius:14px;padding:16px 20px;margin:12px 0">'
       f'<div><span>Student Name</span><b>{esc(na(stu.student_name))}</b></div>'
       f'<div><span>Register No.</span><b>{esc(stu.register_no)}</b></div>'
       f'<div><span>Department</span><b>{esc(na(stu.department))}</b></div>'
       f'<div><span>Semester</span><b>{esc(na(stu.semester))}</b></div></div>')

    rep = student_report(reg, marks, att)
    if rep.empty:
        st.warning("No marks records exist for this student.")
        return
    show = pd.DataFrame({
        "Subject Code": rep["subject_code"], "Subject Name": rep["subject"],
        "IA1": rep["IA1"].map(fmt_mark), "IA2": rep["IA2"].map(fmt_mark), "IA3": rep["IA3"].map(fmt_mark),
        "Average %": rep["Average %"].map(fmt_pct), "Study Recommendation": rep["Recommendation"],
        "Attendance %": rep["Attendance %"].map(fmt_pct)})
    with st.container(key="card_report"):
        md('<div class="ctitle">Subject-wise Assessment (IA marks out of 40)</div>')
        md(html_table(show, badge_col="Study Recommendation"))
        if (rep["Recommendation"] == INCOMPLETE).any():
            st.warning("Some subjects have missing IA marks. They are shown as 'Missing' and no recommendation is assigned.")
        md('<div class="muted" style="margin-top:8px">Recommendation is based only on average IA %. '
           'Attendance is shown separately and never changes the recommendation.</div>')
        with st.expander("Recommendation guide"):
            for c in CATS:
                md(f'<span class="badge" style="background:{CAT_COLORS[c]};color:{"#1f2f4d" if c == "NEEDS ATTENTION" else "#fff"}">{c}</span>'
                   f' &nbsp;<b>{CAT_RANGES[c]}</b> - {CAT_ADVICE[c]}<br>')
    out = pd.DataFrame({"Register No": stu.register_no, "Student Name": stu.student_name,
                        "Department": stu.department, "Semester": stu.semester}, index=rep.index)
    out = pd.concat([out, show.assign(**{"Average %": rep["Average %"].round(1),
                                         "Attendance %": rep["Attendance %"].map(fmt_pct)})], axis=1)
    st.download_button("Download student report (CSV)", out.to_csv(index=False).encode("utf-8"),
                       file_name=f"{stu.register_no}_report.csv", mime="text/csv")


# ----------------------------------------------------------------------------
# Page 3 - Whole-Class Analysis
# ----------------------------------------------------------------------------
def norm_name(c) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(c).strip().lower()).strip("_")


def read_upload(file) -> pd.DataFrame:
    name = file.name.lower()
    try:
        if name.endswith(".csv"):
            return pd.read_csv(file, dtype=str)
        if name.endswith((".xlsx", ".xls")):
            return pd.read_excel(file, dtype=str)  # first sheet
        if name.endswith(".pdf"):
            if pdfplumber is None:
                raise ValueError("PDF support needs the 'pdfplumber' package (pip install pdfplumber).")
            rows = []
            try:
                with pdfplumber.open(file) as pdf:
                    for page in pdf.pages:
                        for table in page.extract_tables():
                            rows.extend(table)
            except Exception as exc:  # noqa: BLE001
                raise ValueError(f"The PDF could not be read ({exc}). It may be corrupted or password protected.") from exc
            if not rows:
                raise ValueError("No extractable table was found in this PDF. It is probably scanned (image-only). "
                                 "Please upload a text-based PDF, or a CSV/Excel file.")
            header = [str(h or "").strip() for h in rows[0]]
            body = [r for r in rows[1:] if [str(x or "").strip() for x in r] != header and len(r) == len(header)]
            return pd.DataFrame(body, columns=header)
    except pd.errors.EmptyDataError as exc:
        raise ValueError("The file is empty.") from exc
    except ValueError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"The file could not be read: {exc}") from exc
    raise ValueError("Unsupported file type. Upload a CSV, Excel (.xlsx) or PDF file.")


def clean_cell(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return np.nan
    s = str(v).strip()
    return np.nan if s == "" or s.lower() in ("nan", "none") else s


def process_class(raw: pd.DataFrame):
    """Returns (results, rejected, errors, warnings)."""
    errors, warns = [], []
    if raw is None or raw.empty or raw.dropna(how="all").empty:
        return None, None, ["The file contains no data rows."], warns
    lookup = {a: canon for canon, names in ALIASES.items() for a in names}
    new_cols = [lookup.get(norm_name(c), str(c).strip()) for c in raw.columns]
    dups = sorted({c for c in new_cols if new_cols.count(c) > 1 and c in ALIASES})
    if dups:
        errors.append(f"Ambiguous/duplicate columns after normalising names: {', '.join(dups)}.")
    d = raw.copy()
    d.columns = new_cols
    if "register_no" not in d:
        errors.append("Missing required column: register_no (or an alias such as reg_no).")
    if "subject" not in d and "subject_code" not in d:
        errors.append("Missing required column: subject (or subject_code).")
    ia_mode = all(c in d for c in IA_COLS)
    marks_mode = all(c in d for c in ["marks_obtained", "max_marks"])
    if not ia_mode and not marks_mode:
        errors.append("Marks columns not found. Provide either IA1, IA2, IA3 or marks_obtained and max_marks.")
    if errors:
        return None, None, errors, warns
    d = d.reset_index(drop=True).apply(lambda col: col.map(clean_cell))
    file_row = d.index + 2  # header is row 1
    if "subject" not in d:
        d["subject"] = d["subject_code"]
    if "student_name" not in d:
        d["student_name"] = np.nan
        warns.append("No student_name column found - names shown as 'Name not provided'.")

    reasons = [[] for _ in range(len(d))]

    def flag(mask, msg):
        for i in np.flatnonzero(np.asarray(mask)):
            reasons[i].append(msg)

    flag(d["register_no"].isna(), "Missing register number")
    flag(d["subject"].isna(), "Missing subject")
    if ia_mode:
        for c in IA_COLS:
            num = pd.to_numeric(d[c], errors="coerce")
            d[c] = num
            flag(num.isna(), f"{c} missing or not numeric")
            flag((num < 0) | (num > IA_MAX), f"{c} outside 0-{IA_MAX}")
    else:
        m = pd.to_numeric(d["marks_obtained"], errors="coerce")
        mx = pd.to_numeric(d["max_marks"], errors="coerce")
        flag(m.isna(), "marks_obtained missing or not numeric")
        flag(mx.isna(), "max_marks missing or not numeric")
        flag(mx <= 0, "max_marks is zero or negative")
        flag(m < 0, "Negative marks")
        flag((m > mx) & (mx > 0), "Marks exceed maximum marks")
    keys = [c for c in ["register_no", "subject_code" if "subject_code" in d else "subject"]]
    ok_idx = [i for i, r in enumerate(reasons) if not r]
    dup = d.iloc[ok_idx].duplicated(keys, keep="first").to_numpy()
    dup_mask = np.zeros(len(d), dtype=bool)
    dup_mask[np.array(ok_idx, dtype=int)[dup]] = True
    flag(dup_mask, "Duplicate record (same register number and subject)")

    ok = np.array([not r for r in reasons])
    rejected = d[~ok].copy()
    rejected.insert(0, "File Row", file_row[~ok])
    rejected["Reason"] = ["; ".join(r) for r, k in zip(reasons, ok) if not k]
    good = d[ok].copy()
    if good.empty:
        return None, rejected, ["No valid records remain after validation. See the rejected rows below."], warns
    if ia_mode:
        good = add_ia_metrics(good)
    else:
        good["Marks Obtained"] = m[ok].values
        good["Max Marks"] = mx[ok].values
        good["Average %"] = (good["Marks Obtained"] / good["Max Marks"] * 100).round(6)
        good["Recommendation"] = good["Average %"].map(classify)
    missing_names = int(good["student_name"].isna().sum())
    if missing_names:
        warns.append(f"{missing_names} record(s) had no student name - shown as 'Name not provided'.")
    good["student_name"] = good["student_name"].fillna("Name not provided")
    cols = {"register_no": "Register No", "student_name": "Student Name", "subject_code": "Subject Code",
            "subject": "Subject Name"}
    keep = [c for c in cols if c in good] + (IA_COLS if ia_mode else ["Marks Obtained", "Max Marks"]) \
        + ["Average %", "Recommendation"]
    res = good[keep].rename(columns=cols)
    res["Average %"] = res["Average %"].round(1)
    return res.reset_index(drop=True), rejected.reset_index(drop=True), errors, warns


def page_class():
    header("Whole-Class Analysis - upload class marks and review overall performance")
    with st.container(key="card_upload"):
        md('<div class="ctitle">Upload class marks</div>')
        md('<div class="muted" style="margin-bottom:8px">Accepted columns: <b>register_no, student_name, subject, marks_obtained, max_marks</b> '
           'or <b>register_no, student_name, subject, IA1, IA2, IA3</b> (optional subject_code). CSV, Excel or text-based PDF. '
           'IA marks are out of 40. A ready-to-use file is in <code>data/sample_class_upload.csv</code>.</div>')
        file = st.file_uploader("Class marks file", type=["csv", "xlsx", "xls", "pdf"], label_visibility="collapsed")
    if file is None:
        st.info("Upload a file to begin.")
        return
    try:
        raw = read_upload(file)
    except ValueError as exc:
        st.error(str(exc))
        return
    res, rejected, errors, warns = process_class(raw)
    for e in errors:
        st.error(e)
    for w in warns:
        st.warning(w)
    if rejected is not None and not rejected.empty:
        st.warning(f"{len(rejected)} row(s) were NOT included in the analysis. Review and fix them in your file.")
        with st.expander("Rejected rows and reasons", expanded=res is None):
            st.dataframe(rejected, hide_index=True)
            st.download_button("Download rejected rows (CSV)", rejected.to_csv(index=False).encode("utf-8"),
                               file_name="rejected_rows.csv", mime="text/csv", key="dl_rej")
    if res is None:
        return

    subject_names = sorted(res["Subject Name"].unique())
    pick = "All subjects"
    if len(subject_names) > 1:
        pick = st.selectbox("Subject", ["All subjects"] + subject_names)
    view = res if pick == "All subjects" else res[res["Subject Name"] == pick]
    counts = category_counts(view["Recommendation"])
    st.success(f"Processed {len(view)} valid record(s) - {view['Register No'].nunique()} student(s).")
    tiles(counts)
    left, right = st.columns([1, 1.4])
    with left:
        with st.container(key="card_class_chart"):
            md('<div class="ctitle">Category distribution</div>')
            st.plotly_chart(category_chart(counts, 320), config={"displayModeBar": False}, key="class_chart")
    with right:
        with st.container(key="card_class_table"):
            md('<div class="ctitle">Processed results</div>')
            st.dataframe(view, hide_index=True)
    st.write("**Downloads**" + (f" (view: {pick})" if pick != "All subjects" else ""))
    st.download_button("Download complete class report (CSV)", view.to_csv(index=False).encode("utf-8"),
                       file_name="class_report.csv", mime="text/csv", key="dl_all")
    for col, c in zip(st.columns(4), CATS):
        sub = view[view["Recommendation"] == c]
        with col:
            st.download_button(f"{c.title()} ({len(sub)})", sub.to_csv(index=False).encode("utf-8"),
                               file_name=f"{c.lower().replace(' ', '_')}.csv", mime="text/csv",
                               key=f"dl_{c}", disabled=sub.empty)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    st.set_page_config(page_title="Student Academic Performance Dashboard", page_icon="🎓", layout="wide")
    inject_css()
    st.session_state.setdefault("page", PAGES[0])
    sidebar()
    students, marks, att, errors, warns = load_data()
    if errors:
        header("Data files could not be loaded")
        for e in errors:
            st.error(e)
        st.info("Make sure the data/ folder contains demo_students.csv, demo_marks.csv and demo_attendance.csv.")
        st.stop()
    page = st.session_state["page"]
    if page == PAGES[1]:
        page_student(students, marks, att)
    elif page == PAGES[2]:
        page_class()
    else:
        page_dashboard(students, marks, att)
    for w in warns:
        st.caption(f"Data note: {w}")


main()
