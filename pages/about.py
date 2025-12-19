import streamlit as st
import base64
from pathlib import Path
# ==================================================
# PAGE CONFIG
# ==================================================
st.set_page_config(
    page_title="About Parkinson’s Disease",
    layout="wide"
)

# ==================================================
# BACKGROUND IMAGE
# ==================================================
def add_bg_image(image_path: str):
    image_file = Path(image_path)
    if not image_file.exists():
        return

    image_bytes = image_file.read_bytes()
    encoded = base64.b64encode(image_bytes).decode()

    st.markdown(
        f"""
        <style>
        html, body, [data-testid="stAppViewContainer"] {{
            background-image: url("data:image/png;base64,{encoded}");
            background-size: cover;
            background-position: center;
            background-repeat: no-repeat;
            background-attachment: fixed;
        }}
        </style>
        """,
        unsafe_allow_html=True
    ) 

add_bg_image("bg1.png")

# ==================================================
# GLOBAL STYLES
# ==================================================
st.markdown("""
<style>

/* Hide Streamlit chrome */
header, footer { visibility: hidden; }
[data-testid="stSidebar"], [data-testid="stSidebarNav"] { display: none; }

/* Base */
.block-container {
    background: transparent;
    padding-top: 0rem;
    padding-bottom: 0rem;
}

/* Navbar */
.navbar {
    width: 100%;
    background: white;
    padding: 16px 60px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 1px solid #e5e7eb;
}

.brand {
    display: flex;
    align-items: center;
    font-size: 20px;
    font-weight: 700;
}

.logo {
    background: transparent;
    color: white;
    border-radius: 10px;
    padding: 6px 10px;
    margin-right: 10px;
}

/* Navbar buttons */
.stButton > button {
    background: transparent;
    border: none;
    color: black;
    font-size: 16px;
    font-weight: 500;
    padding: 8px 14px;
    border-radius: 8px;
    cursor: pointer;
}

.stButton > button:hover {
    background-color: transparent;
    color: black;
    box-shadow: 0 2px 8px rgba(0,0,0,0.08);
}

.stButton > button:focus {
    outline: none;
    box-shadow: none;
}

/* Hero */
.hero {
    border-radius : 8px;
    padding: 80px 80px;
    color : black:
    background: rgba(244, 251, 251, 0.85);
    backdrop-filter: blur(6px);
    border-radius: 16px;
);
}

.hero h1 {
    color : black;
    font-size: 65px;
    line-height: 1.2;
}

.hero span {
    color: black; /*#00b3b3;*/
    font-size: 65px;
}

.hero p {
    font-size: 25px;
    color: white;
    max-width: 700px;
    margin-top: 20px;
}

/* Sections */
.section {
    padding: 70px 80px;
    border-radius:8px
}

.card {
    background: white;
    padding: 32px;
    border-radius: 18px;
    box-shadow: 0 8px 30px rgba(0,0,0,0.06);
}

.section-1{
    color:white;            
}            
.section-1 h2 {
    color:black;
    margin-bottom: 14px;
    font-size:32px
}
.section h2 {
    color:black;
    margin-bottom: 14px;
    font-size:32px
}

.section p {
    color: black;
    line-height: 1.7;
    font-size:18px
}

.section-subtitle {
    text-align: center;
    color: black;
    margin-bottom: 40px;
}

/* Footer */
.footer {
    padding: 20px 60px;
    display: flex;
    justify-content: space-between;
    color: black;
    border-top: 1px solid #eee;
}

</style>
""", unsafe_allow_html=True)

# ==================================================
# NAVBAR
# ==================================================
nav1, nav2, nav3 = st.columns([6, 1, 1])

with nav1:
    st.markdown("""
    <div class="brand">
        <div class="logo">🧠</div>
        Parkinson's <span style="color:#ffff;margin-left:4px;">Detector</span>
    </div>
    """, unsafe_allow_html=True)

with nav2:
    if st.button("Home"):
        st.switch_page("app.py")

with nav3:
    st.button("About Parkinson’s", disabled=True)

# ==================================================
# HERO
# ==================================================
st.markdown("""
<div class="hero">
    <h1>Understanding<br><span>Parkinson's Disease</span></h1>
    <p>
        Parkinson's disease is a progressive neurological disorder that affects movement.
        Early detection and proper management can significantly improve quality of life.
    </p>
</div>
""", unsafe_allow_html=True)

# ==================================================
# WHAT IS PARKINSON'S
# ==================================================
st.markdown("""
<div class="section-1">
    <div style="display:grid;grid-template-columns:1.2fr 1fr;gap:50px;align-items:center;color:white;">
        <div>
            <h2>What is Parkinson's Disease?</h2>
            <p>
                Parkinson's disease is a brain disorder that causes unintended or
                uncontrollable movements, such as shaking, stiffness, and difficulty
                with balance and coordination.
            </p>
            <p>
                Symptoms usually begin gradually and worsen over time. As the disease
                progresses, people may have difficulty walking and talking. Mental
                and behavioral changes may also occur.
            </p>
            <p>
                The disease occurs when nerve cells in the basal ganglia, an area
                of the brain that controls movement, become impaired or die.
            </p>
        </div>
        <div class="card" style="display:flex;justify-content:center;align-items:center;height:260px;">
            <span style="font-size:80px;color:#00b3b3;">🧠</span>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# ==================================================
# STAGES
# ==================================================
st.markdown("""
<div class="section" style="background:#f9fdfd;">
    <h2 style="text-align:center;color:black;">The Three Stages We Detect</h2>
    <p class="section-subtitle" style="color:black;">
        Our AI model classifies voice patterns into three distinct stages of Parkinson's disease
    </p>
    <div style="display:grid;grid-template-columns:repeat(3,1fr);color:black;gap:30px;">
        <div class="card" >
            <h4>Early Stage</h4>
            <p>Mild symptoms that don't interfere with daily activities.</p>
        </div>
        <div class="card" >
            <h4>Moderate Stage</h4>
            <p>Symptoms become bilateral and affect posture and gait.</p>
        </div>
        <div class="card" >
            <h4>Advanced Stage</h4>
            <p>Balance impairment increases and assistance is often needed.</p>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# ==================================================
# SYMPTOMS
# ==================================================
st.markdown("""
<div class="section">
    <h2 style="text-align:center;">Common Symptoms</h2>
    <p class="section-subtitle" style="color:white;">
        Recognizing early signs can lead to earlier diagnosis and better outcomes
    </p>
    <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:25px;color:black;">
        <div class="card"><b>Tremors</b><br>Shaking in hands, arms, legs</div>
        <div class="card"><b>Bradykinesia</b><br>Slowness of movement</div>
        <div class="card"><b>Rigidity</b><br>Muscle stiffness</div>
        <div class="card"><b>Postural Instability</b><br>Balance problems</div>
    </div>
</div>
""", unsafe_allow_html=True)

# ==================================================
# EFFECTS
# ==================================================
st.markdown("""
<div class="section" style="background:#f9fdfd;">
    <h2 style="text-align:center;color:black;">Effects on Daily Life</h2>
    <p class="section-subtitle">
        Parkinson's disease can affect many aspects of daily living
    </p>
    <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:30px;color:black;">
        <div class="card">
            <h4>Motor Effects</h4>
            <ul>
                <li>Freezing of gait</li>
                <li>Shuffling walk</li>
            </ul>
        </div>
        <div class="card">
            <h4>Non-Motor Effects</h4>
            <ul>
                <li>Sleep disturbances</li>
                <li>Depression and anxiety</li>
            </ul>
        </div>
        <div class="card">
            <h4>Speech Changes</h4>
            <ul>
                <li>Soft voice</li>
                <li>Monotone speech</li>
            </ul>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# ==================================================
# PRECAUTIONS
# ==================================================
st.markdown("""
<div class="section">
    <h2 style="text-align:center;">Precautions & Care</h2>
    <p class="section-subtitle" style="color:white;">
        Following these guidelines can help manage symptoms
    </p>
    <div style="display:grid;grid-template-columns:repeat(2,1fr);gap:30px;color:black;">
        <div class="card"><b>Regular Check-ups</b><br>Monitor disease progression</div>
        <div class="card"><b>Medication Adherence</b><br>Follow prescriptions strictly</div>
        <div class="card"><b>Physical Therapy</b><br>Maintain mobility</div>
        <div class="card"><b>Support Network</b><br>Family and caregivers</div>
    </div>
</div>
""", unsafe_allow_html=True)

# ==================================================
# FOOTER
# ==================================================
st.markdown("""
<div class="footer">
    <span>Parkinson's Disease Detection System</span>
    <span>Made with ❤️ for healthcare innovation</span>
</div>
""", unsafe_allow_html=True)
