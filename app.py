

import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Job Skill Gap Finder",
    page_icon="🎯",
    layout="wide"
)

# ---------------- HEADER ----------------
st.title("🎯 Job Skill Gap Finder")
st.markdown("### AI-powered Career & Skill Analysis")
st.write("Discover suitable job roles and identify the skills you need to learn.")

st.divider()

# ---------------- LOAD DATA ----------------
jobs = pd.read_csv("jobs.csv")

# ---------------- USER INPUT ----------------
st.subheader("👩‍💻 Enter Your Skills")

user_skills = st.text_area(
    "Your current skills",
    placeholder="Example: Python, Excel, SQL, Statistics, Pandas",
    height=120
)

analyze = st.button(
    "🚀 Analyze My Skills",
    use_container_width=True
)

# ---------------- ANALYSIS ----------------
if analyze:

    if not user_skills.strip():

        st.warning("Please enter your skills first.")

    else:

        # ---------------- NLP MODEL ----------------
        vectorizer = TfidfVectorizer()

        job_text = (
            jobs["Skills"].fillna("") + " " +
            jobs["Description"].fillna("")
        )

        all_text = list(job_text) + [user_skills]

        vectors = vectorizer.fit_transform(all_text)

        user_vector = vectors[-1]
        job_vectors = vectors[:-1]

        scores = cosine_similarity(
            user_vector,
            job_vectors
        )[0]

        results = jobs.copy()

        results["Match Score"] = scores * 100

        results = results.sort_values(
            "Match Score",
            ascending=False
        ).reset_index(drop=True)

        # ---------------- SKILL MATCHING ----------------
        user_skill_list = [
            skill.strip().lower()
            for skill in user_skills.split(",")
            if skill.strip()
        ]

        results["Matching Skills"] = results["Skills"].apply(
            lambda x: [
                skill.strip()
                for skill in str(x).split(",")
                if skill.strip().lower() in user_skill_list
            ]
        )

        results["Missing Skills"] = results["Skills"].apply(
            lambda x: [
                skill.strip()
                for skill in str(x).split(",")
                if skill.strip().lower() not in user_skill_list
            ]
        )

        # ---------------- DASHBOARD ----------------
        st.divider()
        st.subheader("📊 Your Career Dashboard")

        best_job = results.iloc[0]

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "🏆 Best Job Match",
            best_job["Role"]
        )

        col2.metric(
            "🎯 Match Score",
            f'{best_job["Match Score"]:.2f}%'
        )

        col3.metric(
            "💼 Jobs Analyzed",
            len(results)
        )

        st.success(
            f"Your best matching role is **{best_job['Role']}**"
        )

        # ---------------- TOP CAREER MATCH ----------------
        st.divider()
        st.subheader("🌟 Top Career Recommendation")

        st.markdown(f"## {best_job['Role']}")

        st.progress(
            min(float(best_job["Match Score"]) / 100, 1.0)
        )

        st.write(
            f"**Similarity Score:** {best_job['Match Score']:.2f}%"
        )

        st.write("### ✅ Your Matching Skills")

        if best_job["Matching Skills"]:
            st.success(", ".join(best_job["Matching Skills"]))
        else:
            st.write("No matching skills found.")

        st.write("### 📚 Skills You Can Learn Next")

        if best_job["Missing Skills"]:
            st.warning(", ".join(best_job["Missing Skills"]))
        else:
            st.success("You have all the listed skills!")

        st.write("### 📝 Job Description")
        st.write(best_job["Description"])

        # ---------------- JOB COMPARISON ----------------
        st.divider()
        st.subheader("📈 Job Role Comparison")

        chart_data = results.set_index("Role")["Match Score"]

        st.bar_chart(chart_data)

        # ---------------- SUMMARY TABLE ----------------
        st.divider()
        st.subheader("📋 Summary Table")

        summary = results[
            ["Role", "Match Score", "Matching Skills", "Missing Skills"]
        ].copy()

        summary["Match Score"] = summary["Match Score"].round(2)

        st.dataframe(
            summary,
            use_container_width=True,
            hide_index=True
        )

        # ---------------- JOB SEARCH & FILTERS ----------------
        st.divider()
        st.subheader("🔎 Job Search & Filters")

        search_role = st.text_input(
            "Search Job Role",
            placeholder="Example: Data Analyst, Python Developer"
        )

        min_score = st.slider(
            "Minimum Match Score (%)",
            min_value=0,
            max_value=100,
            value=0
        )

        filtered_results = results[
            (results["Role"].str.contains(
                search_role,
                case=False,
                na=False
            )) &
            (results["Match Score"] >= min_score)
        ]

        st.write(f"Showing {len(filtered_results)} matching jobs")

        if filtered_results.empty:

            st.warning("No jobs found. Try changing your search or score.")

        else:

            for _, job in filtered_results.iterrows():

                with st.expander(
                    f'{job["Role"]} — {job["Match Score"]:.2f}% Match'
                ):

                    st.progress(
                        min(float(job["Match Score"]) / 100, 1.0)
                    )

                    st.write("**Matching Skills**")

                    if job["Matching Skills"]:
                        st.success(", ".join(job["Matching Skills"]))
                    else:
                        st.write("No matching skills found.")

                    st.write("**Skills to Learn**")

                    if job["Missing Skills"]:
                        st.warning(", ".join(job["Missing Skills"]))
                    else:
                        st.success("No missing skills.")

                    st.write("**Job Description**")
                    st.write(job["Description"])

       
    
        # ---------------- DOWNLOAD CAREER REPORT ----------------
        roadmap_skills = best_job["Missing Skills"]

        st.divider()
        st.subheader("📥 Download Your Career Report")

        report_text = f"""
JOB SKILL GAP FINDER - CAREER REPORT
======================================

Your Current Skills:
{user_skills}

Best Matching Job Role:
{best_job['Role']}

Match Score:
{best_job['Match Score']:.2f}%

Matching Skills:
{', '.join(best_job['Matching Skills'])}

Missing Skills:
{', '.join(best_job['Missing Skills'])}

TOP 5 RECOMMENDED JOBS:
{results[['Role', 'Match Score']].head(5).to_string(index=False)}

LEARNING ROADMAP:
{', '.join(roadmap_skills) if roadmap_skills else 'No missing skills'}

======================================
Generated by Job Skill Gap Finder
"""

        st.download_button(
            label="📄 Download My Career Report",
            data=report_text,
            file_name="My_Career_Report.txt",
            mime="text/plain"
        )
   

        # ---------------- LEARNING ROADMAP ----------------
        st.divider()
        st.subheader("🗺️ Your Skill Learning Roadmap")

        roadmap_skills = best_job["Missing Skills"]

        if roadmap_skills:

            st.write(
                f"Follow this roadmap to prepare for "
                f"**{best_job['Role']}**"
            )

            for i, skill in enumerate(roadmap_skills, start=1):

                st.markdown(f"### Step {i}: {skill}")

                priority = "High" if i == 1 else "Medium"

                learning_time = "1–2 weeks" if i == 1 else "1 week"

                st.write(f"📌 Priority: {priority}")

                st.write(f"⏳ Estimated learning time: {learning_time}")

                st.divider()

        else:

            st.success(
                "🎉 You already have all the listed skills for this role!"
            )

        # ---------------- SKILL PROGRESS TRACKER ----------------
        st.divider()
        st.subheader("📈 Skill Progress Tracker")

        if roadmap_skills:

            st.write("Mark the skills you have completed learning.")

            completed_skills = []

            for skill in roadmap_skills:

                completed = st.checkbox(
                    f"I have learned {skill}",
                    key=f"tracker_{best_job['Role']}_{skill}"
                )

                if completed:
                    completed_skills.append(skill)

            total_skills = len(roadmap_skills)

            completed_count = len(completed_skills)

            progress_percentage = (
                completed_count / total_skills * 100
            )

            st.progress(progress_percentage / 100)

            col1, col2 = st.columns(2)

            col1.metric(
                "Completed Skills",
                f"{completed_count}/{total_skills}"
            )

            col2.metric(
                "Learning Progress",
                f"{progress_percentage:.0f}%"
            )

            if progress_percentage == 100:

                st.success(
                    "🎉 Congratulations! You completed your learning roadmap!"
                )

            elif progress_percentage > 0:

                st.info(
                    "Great progress! Keep learning to reach your career goal."
                )

            else:

                st.info(
                    "Start learning and check off skills as you complete them."
                )

        else:

            st.success("No missing skills. Your roadmap is complete!")

        # ---------------- MODEL EXPLANATION ----------------
        st.divider()

        st.info(
            "Match scores are based on TF-IDF and Cosine Similarity. "
            "They represent text similarity and are not actual hiring probabilities."
        )

# ---------------- FOOTER ----------------
st.divider()

st.caption(
    "Developed using Python | NLP | TF-IDF | Cosine Similarity | Streamlit"
)
