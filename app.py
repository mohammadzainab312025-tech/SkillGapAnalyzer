import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
import streamlit as st

# Load datasets
interns = pd.read_csv("interns.csv")
jobs = pd.read_csv("jobs.csv")

st.title("AI Skill Gap Analyzer")

# Combine all skills
all_text = list(interns["Skills"]) + list(jobs["RequiredSkills"])

# TF-IDF Vectorization
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(all_text)

# Split matrices
intern_vectors = tfidf_matrix[:len(interns)]
job_vectors = tfidf_matrix[len(interns):]

# K-Means Clustering
kmeans = KMeans(n_clusters=2, random_state=42)
interns["Cluster"] = kmeans.fit_predict(intern_vectors)

st.subheader("Intern Clusters")
st.write(interns)

# Skill Gap Analysis
st.subheader("Skill Gap Results")

for i, intern in interns.iterrows():

    similarities = cosine_similarity(
        intern_vectors[i],
        job_vectors
    )

    best_match_index = similarities.argmax()

    matched_job = jobs.iloc[best_match_index]

    intern_skills = set(
        intern["Skills"].lower().split(", ")
    )

    required_skills = set(
        matched_job["RequiredSkills"].lower().split(", ")
    )

    missing_skills = required_skills - intern_skills

    st.write(f"### {intern['Intern']}")
    st.write(f"Best Matched Role: {matched_job['JobRole']}")
    st.write(f"Missing Skills: {', '.join(missing_skills)}")

    # Training Recommendations
    recommendations = {
        "react": "Frontend React Course",
        "deep learning": "Deep Learning Specialization",
        "power bi": "Power BI Dashboard Course",
        "sql": "SQL Bootcamp",
        "spring boot": "Spring Boot Masterclass"
    }

    suggested_courses = []

    for skill in missing_skills:
        if skill in recommendations:
            suggested_courses.append(
                recommendations[skill]
            )

    if suggested_courses:
        st.write("Suggested Training:")
        for course in suggested_courses:
            st.write(f"- {course}")

    st.write("---")