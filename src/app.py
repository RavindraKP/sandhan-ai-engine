import streamlit as st
import pandas as pd
import yaml
import time
from gnn_engine import engine
from policy_engine import PolicyEngine
from onboard_new_student import get_user_vector
from inference import generate_report, get_trajectory_data

# Load Config
try:
    with open("deployment_config.yaml", "r") as f:
        config = yaml.safe_load(f)
except FileNotFoundError:
    st.error("Config file missing!")
    st.stop()

# --- THEME & CONFIG ---
st.set_page_config(page_title="Sandhan AI", layout="wide")
st.markdown("""
<style>
    .stApp { background-color: #0E1117; color: #FAFAFA; }
    .question-card { 
        background-color: #262730; 
        padding: 30px; 
        border-radius: 15px; 
        border-left: 8px solid #4CAF50;
        margin-bottom: 25px;
        font-family: 'Source Sans Pro', sans-serif;
        font-size: 1.15rem;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3);
    }
    .metric-container {
        display: flex;
        justify-content: space-around;
        background: #1F2937;
        padding: 15px;
        border-radius: 10px;
        margin-bottom: 20px;
    }
</style>
""", unsafe_allow_html=True)

# --- STATE MANAGEMENT ---
if 'history' not in st.session_state: st.session_state.history = []
if 'phase' not in st.session_state: st.session_state.phase = 'calibration'
# FIX: Store the current question in state so it doesn't vanish on reload
if 'current_question' not in st.session_state: st.session_state.current_question = None

@st.cache_data
def load_master_bank():
    return pd.read_csv(config['paths']['master_bank'])

df_master = load_master_bank()
policy = PolicyEngine()

# --- SIDEBAR INFO ---
with st.sidebar:
    st.header("Sandhan AI 🧠")
    st.caption("Adaptive Engine v2.3")
    st.markdown("---")
    st.write(f"**Current Phase:** {st.session_state.phase.title()}")
    st.write(f"**Questions Answered:** {len(st.session_state.history)}")
    if st.button("Reset Session"):
        st.session_state.history = []
        st.session_state.phase = 'calibration'
        st.session_state.current_question = None # Reset question buffer
        st.rerun()

# --- QUESTION GENERATION LOGIC ---
# Only fetch a NEW question if we don't have one stored in memory
if st.session_state.current_question is None:
    
    # Check if test is over
    pool = policy.filter(df_master, st.session_state.history)
    if pool.empty or len(st.session_state.history) >= 20:
        st.session_state.phase = 'report'
    
    # Fetch logic based on phase
    if st.session_state.phase == 'calibration':
        st.session_state.current_question = pool.sample(1).iloc[0]
        
    elif st.session_state.phase == 'adaptive':
        user_vec = get_user_vector(st.session_state.history)
        with st.spinner("🧠 Analyzing your cognitive vector..."):
            st.session_state.current_question = engine.recommend(user_vec, pool)

# --- DISPLAY LOGIC ---
if st.session_state.phase == 'report':
    st.title("🎓 Diagnostic Assessment Report")
    
    # 1. Text Report
    st.markdown(generate_report(st.session_state.history))
    
    # 2. Adaptive Trajectory Chart
    st.subheader("📈 Your Adaptive Path")
    traj_df = get_trajectory_data(st.session_state.history)
    
    if not traj_df.empty:
        st.line_chart(
            traj_df, 
            x='Question No', 
            y='difficulty',
            color='#4CAF50'
        )
        st.caption("This chart shows how the AI adjusted difficulty (Y-axis) based on your performance.")

    # 3. Detailed Table
    st.subheader("📝 Detailed Question Log")
    log_df = pd.DataFrame(st.session_state.history)
    
    display_cols = ['subject', 'topic', 'correct', 'difficulty']
    display_cols = [c for c in display_cols if c in log_df.columns]
    
    st.dataframe(
        log_df[display_cols].style.applymap(
            lambda x: 'color: green' if x else 'color: red', subset=['correct']
        ),
        use_container_width=True
    )
    st.stop()

# --- RENDER CURRENT QUESTION ---
# Retrieve the "frozen" question from state
current_q = st.session_state.current_question

if current_q is not None:
    if st.session_state.phase == 'calibration':
        st.title("Phase 1: Calibration Test")
        st.info("The AI is assessing your baseline across different subjects.")
    else:
        st.title("Phase 2: Adaptive Mode")

    # Header Info
    col1, col2, col3 = st.columns(3)
    with col1: st.markdown(f"**Subject:** {current_q.get('section_name', 'General')}")
    with col2: st.markdown(f"**Topic:** {current_q.get('topic_name', 'General')}")
    with col3: st.markdown(f"**Difficulty:** {current_q.get('difficulty', 0.5):.2f}")

    # Question Card
    st.markdown(f"<div class='question-card'>{current_q['question_text']}</div>", unsafe_allow_html=True)
    
    # Options
    opts = [current_q[f'option_{x}'] for x in ['a','b','c','d']]
    opts = [str(o) if pd.notna(o) else "N/A" for o in opts]
    
    # Radio Button
    # Note: We rely on Streamlit's own state management for the radio selection
    choice = st.radio("Select Answer:", opts, key=f"q_{current_q['qid']}")
    
    if st.button("Submit Answer", type="primary"):
        correct_char = str(current_q.get('answer', 'a')).lower().strip()
        try:
            user_idx = opts.index(choice)
            user_char = ['a','b','c','d'][user_idx]
        except:
            user_char = 'z'
            
        is_correct = (user_char == correct_char)
        
        # LOG HISTORY
        st.session_state.history.append({
            'qid': current_q['qid'],
            'subject': current_q.get('section_name', 'General'),
            'topic': current_q.get('topic_name', 'Unknown'),
            'difficulty': current_q.get('difficulty', 0.5),
            'correct': is_correct
        })
        
        # TRANSITION LOGIC
        # 1. Clear the current question so next rerun fetches a new one
        st.session_state.current_question = None
        
        # 2. Check Phase Change
        if len(st.session_state.history) >= 10 and st.session_state.phase == 'calibration':
            st.session_state.phase = 'adaptive'
        elif len(st.session_state.history) >= 20:
            st.session_state.phase = 'report'
            
        st.rerun()