"""Visual theme: dark navy + deep purple, glassmorphism cards, gradients, smooth animations.

Fonts are loaded from Google Fonts when the browser can reach them and fall back to the system UI
font otherwise, so the app never breaks offline.
"""
from __future__ import annotations

NAVY = "#070b1f"
PURPLE = "#1a0f3d"
VIOLET = "#8b5cf6"
LAVENDER = "#c4b5fd"
CYAN = "#22d3ee"
PINK = "#f472b6"
AMBER = "#fbbf24"
GREEN = "#34d399"
RED = "#fb7185"
TEXT = "#e8e9f8"
MUTED = "#9aa0c8"

METRIC_COLORS = {"aqi": AMBER, "temperature": PINK, "precipitation": CYAN, "rain_probability": "#60a5fa",
                 "humidity": "#38bdf8", "uv_index": "#fb923c", "wind_speed": GREEN, "wind_direction": LAVENDER}
AQI_BANDS = [(0, 50, "#34d399", "Good"), (51, 100, "#fbbf24", "Moderate"),
             (101, 150, "#fb923c", "Unhealthy for sensitive groups"), (151, 200, "#f87171", "Unhealthy"),
             (201, 300, "#c084fc", "Very unhealthy"), (301, 500, "#be123c", "Hazardous")]
LEVEL_COLORS = {"watch": AMBER, "warning": "#fb923c", "severe": RED, "extreme": "#e11d48"}


def aqi_color(v: float) -> str:
    for lo, hi, c, _ in AQI_BANDS:
        if v <= hi:
            return c
    return AQI_BANDS[-1][2]


CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Poppins:wght@500;600;700&display=swap');
:root {{ --navy:{NAVY}; --purple:{PURPLE}; --violet:{VIOLET}; --text:{TEXT}; --muted:{MUTED}; }}
html, body, [class*="css"], .stApp {{ font-family:'Inter',system-ui,-apple-system,'Segoe UI',sans-serif; color:var(--text); }}
.stApp {{ background: radial-gradient(1200px 600px at 12% -10%, rgba(139,92,246,.32), transparent 60%),
          radial-gradient(900px 500px at 95% 5%, rgba(34,211,238,.14), transparent 55%),
          linear-gradient(160deg, {NAVY} 0%, #0d1033 45%, {PURPLE} 100%); background-attachment: fixed; }}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1280px; }}
h1,h2,h3,h4 {{ font-family:'Poppins','Inter',sans-serif; letter-spacing:-.01em; color:#fff; }}
section[data-testid="stSidebar"] {{ background: linear-gradient(180deg, rgba(14,16,52,.92), rgba(30,16,70,.92));
          border-right: 1px solid rgba(255,255,255,.08); backdrop-filter: blur(18px); }}
section[data-testid="stSidebar"] * {{ color: var(--text); }}

/* glass cards */
.glass {{ background: rgba(255,255,255,.055); border:1px solid rgba(255,255,255,.12); border-radius:18px;
          padding:1.05rem 1.2rem; backdrop-filter: blur(14px); -webkit-backdrop-filter: blur(14px);
          box-shadow: 0 10px 34px rgba(3,4,20,.45), inset 0 1px 0 rgba(255,255,255,.08);
          animation: riseIn .55s cubic-bezier(.2,.8,.2,1) both; transition: transform .25s ease, border-color .25s ease, box-shadow .25s ease; }}
.glass:hover {{ transform: translateY(-3px); border-color: rgba(196,181,253,.45); box-shadow: 0 16px 40px rgba(76,29,149,.35); }}
.metric {{ position:relative; overflow:hidden; min-height:128px; }}
.metric::after {{ content:""; position:absolute; inset:auto -30% -55% auto; width:140px; height:140px; border-radius:50%;
          background: radial-gradient(circle, var(--accent) 0%, transparent 70%); opacity:.28; }}
.m-label {{ font-size:.78rem; letter-spacing:.09em; text-transform:uppercase; color:var(--muted); font-weight:600; }}
.m-value {{ font-family:'Poppins',sans-serif; font-size:2.15rem; font-weight:700; line-height:1.15; margin-top:.25rem;
          background: linear-gradient(120deg,#fff,var(--accent)); -webkit-background-clip:text; background-clip:text; color:transparent; }}
.m-value span {{ font-size:1rem; font-weight:500; margin-left:.25rem; color:var(--muted); -webkit-text-fill-color: var(--muted); }}
.m-sub {{ font-size:.82rem; color:var(--muted); margin-top:.3rem; }}
.pill {{ display:inline-block; padding:.18rem .65rem; border-radius:999px; font-size:.74rem; font-weight:600; border:1px solid rgba(255,255,255,.18);
          background: rgba(255,255,255,.07); margin-right:.35rem; }}
.hero {{ border-radius:22px; padding:1.5rem 1.7rem; border:1px solid rgba(255,255,255,.14);
          background: linear-gradient(120deg, rgba(139,92,246,.38), rgba(34,211,238,.16) 60%, rgba(244,114,182,.18));
          backdrop-filter: blur(16px); animation: riseIn .5s both; }}
.hero h1 {{ margin:0; font-size:2rem; }}
.hero p {{ margin:.25rem 0 0; color:#d6d8f5; }}
.demo-banner {{ border-radius:14px; padding:.7rem 1rem; margin-bottom:1rem; font-weight:600; color:#fff7d6;
          background: linear-gradient(90deg, rgba(251,191,36,.28), rgba(251,113,133,.22)); border:1px solid rgba(251,191,36,.55);
          animation: pulseGlow 2.6s ease-in-out infinite; }}
.alert-card {{ border-left:4px solid var(--lvl); }}
.alert-card h4 {{ margin:.1rem 0 .3rem; font-size:1.02rem; }}
.alert-card .aud {{ font-size:.86rem; color:#d6d8f5; margin:.15rem 0; }}
.alert-card .aud b {{ color:#fff; }}
.report {{ font-size:1.02rem; line-height:1.65; white-space:pre-wrap; }}
.status-ok {{ color:{GREEN}; font-weight:600; }} .status-bad {{ color:{RED}; font-weight:600; }} .status-skip {{ color:{AMBER}; font-weight:600; }}
.sidebar-brand {{ font-family:'Poppins'; font-size:1.35rem; font-weight:700; background:linear-gradient(120deg,#fff,{LAVENDER},{CYAN});
          -webkit-background-clip:text; background-clip:text; color:transparent; margin-bottom:.1rem; }}
.small-muted {{ color:var(--muted); font-size:.82rem; }}

/* streamlit widgets */
.stButton>button {{ border-radius:12px; border:1px solid rgba(196,181,253,.45); color:#fff;
          background: linear-gradient(120deg, rgba(139,92,246,.75), rgba(99,102,241,.6)); transition: all .25s ease; font-weight:600; }}
.stButton>button:hover {{ transform: translateY(-2px); box-shadow:0 8px 24px rgba(139,92,246,.45); border-color:#fff; }}
div[data-baseweb="select"]>div, .stTextInput input {{ background: rgba(255,255,255,.07)!important; border-radius:12px!important; border-color: rgba(255,255,255,.18)!important; color:#fff!important; }}
div[data-baseweb="select"] {{ background: rgba(255,255,255,.08)!important; border:1px solid rgba(255,255,255,.2); border-radius:12px; }}
div[data-baseweb="select"] div {{ background-color: transparent!important; }}
[data-testid="stWidgetLabel"] *, label p {{ color:#c9ccee!important; }}
[role="tab"], [role="tab"] * {{ color:#dfe1fb!important; opacity:1!important; }}
[role="tab"][aria-selected="true"], [role="tab"][aria-selected="true"] * {{ color:#fff!important; font-weight:700; }}
button[role="tab"] p {{ color:#dfe1fb!important; font-weight:500; }}
button[role="tab"][aria-selected="true"] p {{ color:#fff!important; font-weight:700; }}
[data-testid="stAlert"] {{ background: rgba(255,255,255,.06)!important; border:1px solid rgba(255,255,255,.16); border-radius:14px; backdrop-filter: blur(12px); }}
[data-testid="stAlertContainer"], [data-testid="stAlertContainer"] > div {{ background: transparent!important; }}
button[role="tab"] {{ opacity:1!important; }}
[data-testid="stAlert"] * {{ color:#e8e9f8!important; }}
[data-testid="stExpander"] {{ background: rgba(255,255,255,.04); border-radius:14px; border:1px solid rgba(255,255,255,.1); }}
[data-testid="stSelectbox"] div {{ background-color: transparent!important; }}
[data-testid="stSelectbox"] div:has(> input) {{ background-color: rgba(255,255,255,.09)!important; border:1px solid rgba(255,255,255,.22)!important; border-radius:12px!important; }}
[data-testid="stSelectbox"] *:not(label):not(label *) {{ color:#fff!important; -webkit-text-fill-color:#fff!important; }}
[data-testid="stSelectbox"] svg {{ fill:#c4b5fd!important; }}
div[data-baseweb="select"] *, div[data-baseweb="select"] input {{ color:#fff!important; -webkit-text-fill-color:#fff!important; }}
div[data-baseweb="select"] svg {{ fill:#c4b5fd; }}
ul[role="listbox"], div[data-baseweb="popover"] > div {{ background:#171147!important; }}
ul[role="listbox"] li {{ color:#fff!important; }}
.stButton>button *, .stFormSubmitButton>button *, .stDownloadButton>button * {{ color:#fff!important; }}
.stFormSubmitButton>button, .stDownloadButton>button {{ border-radius:12px; border:1px solid rgba(196,181,253,.45);
          background: linear-gradient(120deg, rgba(139,92,246,.75), rgba(99,102,241,.6)); font-weight:600; }}
[data-testid="stForm"] {{ background: rgba(255,255,255,.04); border:1px solid rgba(255,255,255,.1); border-radius:14px; }}
[data-testid="stMetricValue"] {{ color:#fff; }} [data-testid="stMetricLabel"] * {{ color:var(--muted); }}
.stTabs [data-baseweb="tab-list"] {{ gap:.4rem; }}
.stTabs [data-baseweb="tab"] {{ background: rgba(255,255,255,.05); border-radius:12px 12px 0 0; padding:.45rem 1rem; transition: background .25s; }}
.stTabs [aria-selected="true"] {{ background: rgba(139,92,246,.35)!important; }}
[data-testid="stDataFrame"] {{ border-radius:14px; overflow:hidden; border:1px solid rgba(255,255,255,.1); }}
div[role="radiogroup"] label {{ padding:.28rem .5rem; border-radius:10px; transition: background .2s; }}
div[role="radiogroup"] label:hover {{ background: rgba(139,92,246,.25); }}

@keyframes riseIn {{ from {{ opacity:0; transform: translateY(14px); }} to {{ opacity:1; transform:none; }} }}
@keyframes pulseGlow {{ 0%,100% {{ box-shadow:0 0 0 rgba(251,191,36,0); }} 50% {{ box-shadow:0 0 22px rgba(251,191,36,.35); }} }}
@media (prefers-reduced-motion: reduce) {{ .glass,.hero,.demo-banner {{ animation:none; transition:none; }} }}

/* responsive */
@media (max-width: 760px) {{
  .block-container {{ padding: .8rem .7rem 2rem; }}
  .hero {{ padding:1rem 1.1rem; }} .hero h1 {{ font-size:1.45rem; }}
  .m-value {{ font-size:1.7rem; }} .metric {{ min-height:108px; }}
  h1 {{ font-size:1.6rem; }} h2 {{ font-size:1.3rem; }}
}}
</style>
"""

PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color=TEXT, family="Inter, system-ui, sans-serif"),
    colorway=[VIOLET, CYAN, PINK, AMBER, GREEN, "#60a5fa", "#fb923c"],
    margin=dict(l=10, r=10, t=70, b=10),
    xaxis=dict(gridcolor="rgba(255,255,255,.07)", zeroline=False, automargin=True),
    yaxis=dict(gridcolor="rgba(255,255,255,.07)", zeroline=False, automargin=True),
    legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", yanchor="bottom", y=1.0, x=0),
    hoverlabel=dict(bgcolor="#1b1550", font_color="#fff"),
    transition=dict(duration=400),
)
