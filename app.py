from flask import Flask, render_template, request
import os
import PyPDF2
import spacy
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Load NLP model
nlp = spacy.load("en_core_web_sm")

# Load skills
with open("skills.txt", "r") as f:
    skills_list = f.read().splitlines()


# -----------------------------
# Extract text from PDF
# -----------------------------

def extract_text_from_pdf(file_path):
    text = ""

    with open(file_path, "rb") as file:
        reader = PyPDF2.PdfReader(file)

        for page in reader.pages:
            text += page.extract_text()

    return text


# -----------------------------
# Extract skills from resume
# -----------------------------

def extract_skills(text):

    text = text.lower()
    found_skills = []

    for skill in skills_list:
        if skill in text:
            found_skills.append(skill)

    return list(set(found_skills))


# -----------------------------
# Job Matching Function
# -----------------------------

def job_match(resume_text, job_description):

    documents = [resume_text, job_description]

    cv = CountVectorizer()
    matrix = cv.fit_transform(documents)

    similarity = cosine_similarity(matrix)[0][1]

    return round(similarity * 100, 2)


# -----------------------------
# Resume Score
# -----------------------------

def resume_score(skills):

    score = len(skills) * 5

    if score > 100:
        score = 100

    return score


# -----------------------------
# Routes
# -----------------------------

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/analyze", methods=["POST"])
def analyze():

    file = request.files["resume"]
    job_desc = request.form["jobdesc"]

    file_path = os.path.join(
        app.config["UPLOAD_FOLDER"],
        file.filename
    )

    file.save(file_path)

    # Extract text
    resume_text = extract_text_from_pdf(file_path)

    # Extract skills
    skills = extract_skills(resume_text)

    # Match job
    match_percent = job_match(
        resume_text,
        job_desc
    )

    # Score
    score = resume_score(skills)

    return render_template(
        "index.html",
        skills=skills,
        match=match_percent,
        score=score
    )


if __name__ == "__main__":
    app.run(debug=True)