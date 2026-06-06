"""
AI Resume Screening System - Streamlit Application
"""

import streamlit as st
import pandas as pd
import io
from screener import ResumeScreener

# Page configuration
st.set_page_config(
    page_title="AI Resume Screener",
    page_icon="📄",
    layout="wide"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 2rem;
    }
    .score-high {
        background-color: #4CAF50;
        color: white;
        padding: 0.2rem 0.5rem;
        border-radius: 0.3rem;
        font-weight: bold;
    }
    .score-medium {
        background-color: #FFC107;
        color: black;
        padding: 0.2rem 0.5rem;
        border-radius: 0.3rem;
        font-weight: bold;
    }
    .score-low {
        background-color: #F44336;
        color: white;
        padding: 0.2rem 0.5rem;
        border-radius: 0.3rem;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize session state
if 'screener' not in st.session_state:
    st.session_state.screener = ResumeScreener()
if 'results' not in st.session_state:
    st.session_state.results = None
if 'resumes_data' not in st.session_state:
    st.session_state.resumes_data = []

# Header
st.markdown('<div class="main-header">🤖 AI Resume Screening System</div>', 
            unsafe_allow_html=True)
st.markdown("---")

# Sidebar
with st.sidebar:
    st.header("📋 Instructions")
    st.markdown("""
    1. **Paste or upload** a job description
    2. **Upload** multiple resumes (PDF, DOCX, TXT)
    3. **Click** 'Screen Resumes'
    4. **View** ranked candidates with match scores
    5. **Click** on any candidate for detailed analysis
    """)
    
    st.header("⚙️ How It Works")
    st.markdown("""
    - Uses **semantic similarity** (BERT-based embeddings)
    - Extracts **skills** and **experience**
    - Combines semantic + keyword matching
    - Provides **explainable results**
    """)
    
    st.header("📊 Score Components")
    st.markdown("""
    - **70%** Semantic similarity (understanding context)
    - **30%** Skills match (keyword overlap)
    """)

# Main content area - Two columns
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📝 Job Description")
    
    # Option to upload or paste JD
    jd_source = st.radio("Select source:", ["Paste text", "Upload file"])
    
    job_description = ""
    if jd_source == "Paste text":
        job_description = st.text_area(
            "Paste the job description here:",
            height=300,
            placeholder="Example:\n\nWe are looking for a Data Scientist with 3+ years of experience in Python, SQL, and Machine Learning..."
        )
    else:
        jd_file = st.file_uploader("Upload job description (TXT)", type=['txt'])
        if jd_file:
            job_description = jd_file.read().decode('utf-8')
            st.text_area("Job Description:", job_description, height=300, disabled=True)
    
    # Display JD stats if available
    if job_description:
        st.info(f"📊 Job description length: {len(job_description.split())} words")

with col2:
    st.subheader("📎 Upload Resumes")
    
    resume_files = st.file_uploader(
        "Upload resumes (PDF, DOCX, TXT)",
        type=['pdf', 'docx', 'txt'],
        accept_multiple_files=True
    )
    
    if resume_files:
        st.success(f"✅ {len(resume_files)} resume(s) uploaded")
        
        # Process resumes
        if st.button("🔄 Process Resumes", type="primary"):
            with st.spinner("Processing resumes..."):
                st.session_state.resumes_data = []
                for file in resume_files:
                    file_type = file.name.split('.')[-1].lower()
                    file_bytes = file.read()
                    
                    resume_info = st.session_state.screener.process_resume(
                        file_bytes, file_type, file.name
                    )
                    if resume_info:
                        st.session_state.resumes_data.append(resume_info)
                        st.success(f"✅ Processed: {file.name}")
                    else:
                        st.warning(f"⚠️ Could not process: {file.name}")
        
        # Display processed resumes info
        if st.session_state.resumes_data:
            st.markdown("**Processed Resumes:**")
            for r in st.session_state.resumes_data:
                with st.expander(f"📄 {r['filename']}"):
                    st.write(f"**Skills found:** {', '.join(r['skills'][:10])}")
                    st.write(f"**Experience:** {r['experience_years']} years")
                    st.write(f"**Education:** {r['education'][0][:100] if r['education'] else 'Not found'}")

# Screen button and results
st.markdown("---")

if st.button("🎯 SCREEN RESUMES", type="primary", use_container_width=True):
    if not job_description:
        st.error("❌ Please provide a job description")
    elif not st.session_state.resumes_data:
        st.error("❌ Please upload and process resumes first")
    else:
        with st.spinner("Screening resumes with AI..."):
            results_df = st.session_state.screener.screen_resumes(
                job_description, 
                st.session_state.resumes_data
            )
            st.session_state.results = results_df
            st.success("✅ Screening complete!")

# Display results
if st.session_state.results is not None and not st.session_state.results.empty:
    st.markdown("## 📊 Screening Results")
    
    # Format results for display
    display_df = st.session_state.results.copy()
    display_df = display_df.drop(['Semantic Score', 'Skills Match'], axis=1)
    
    # Color code the match scores
    def color_score(val):
        if isinstance(val, str) and '%' in val:
            score = float(val.replace('%', ''))
            if score >= 70:
                return 'background-color: #4CAF50; color: white'
            elif score >= 40:
                return 'background-color: #FFC107; color: black'
            else:
                return 'background-color: #F44336; color: white'
        return ''
    
    # Display main results
    st.dataframe(
        display_df.style.applymap(color_score, subset=['Match Score']),
        use_container_width=True,
        height=400
    )
    
    # Detailed analysis section
    st.markdown("## 🔍 Detailed Candidate Analysis")
    
    # Let user select a candidate
    selected_candidate = st.selectbox(
        "Select a candidate for detailed analysis:",
        st.session_state.results['Candidate'].tolist()
    )
    
    if selected_candidate:
        # Find the selected resume data
        selected_resume = next(
            (r for r in st.session_state.resumes_data if r['filename'] == selected_candidate),
            None
        )
        
        if selected_resume:
            analysis = st.session_state.screener.get_detailed_analysis(
                job_description, selected_resume
            )
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                total_score = analysis['total_score'] * 100
                st.metric("Total Match Score", f"{total_score:.1f}%")
            with col2:
                st.metric("Semantic Similarity", f"{analysis['semantic_score']*100:.1f}%")
            with col3:
                st.metric("Skills Match", f"{analysis['skill_match_score']*100:.1f}%")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("✅ Matching Skills")
                if analysis['matching_skills']:
                    for skill in analysis['matching_skills'][:10]:
                        st.markdown(f"- {skill}")
                else:
                    st.info("No matching skills found")
                
                st.subheader("📚 Education")
                for edu in selected_resume['education'][:3]:
                    st.write(f"- {edu[:200]}")
            
            with col2:
                st.subheader("❌ Missing Skills")
                if analysis['missing_skills']:
                    for skill in analysis['missing_skills'][:10]:
                        st.markdown(f"- {skill}")
                else:
                    st.success("No missing key skills!")
                
                st.subheader("💼 Experience")
                st.write(f"{selected_resume['experience_years']} years")
            
            st.subheader("📌 Top Matching Sentences from Resume")
            for sent in analysis['top_matching_sentences']:
                st.info(f"\"{sent}...\"")

elif st.session_state.results is not None and st.session_state.results.empty:
    st.warning("No valid results to display. Please check your resume files.")

# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: gray;'>"
    "Built by Abhishek ❤️ using Sentence Transformers & Streamlit"
    "</div>",
    unsafe_allow_html=True
)