# PaperMind — Presentation Split (3 speakers)

Three parts of about equal length (~7–8 min each), in the order the data flows through the system.

---

## Speaker 1: Problem, data and ingestion ("getting questions out of PDFs")

**Topics:** motivation, overall architecture, dataset, ingestion, Bloom's taxonomy, deployment.

**Important points**

- **Problem:** students ask for things like "a mid-sem paper for OS" or "a GATE mock". PaperMind generates a new paper based on what past papers actually asked.
- **Architecture:** four layers over one SQLite database.
  1. Ingestion
  2. NLP analysis
  3. GenAI generation
  4. Interaction (web UI, CLI, REST API, assistant)
  - Show the architecture figure from Chapter 3.
- **Corpus:** 31 GATE papers and 1,976 questions.
  - CS 2011–2026 and DA 2024–26.
  - 2025–26 papers come from the official sites (IIT Roorkee, IIT Guwahati).
  - 2011–24 papers come from a mirror. We checked it against the official 2025 files and they were identical.
- **Data-quality fixes:** this shows rigour.
  - The "2017 CS1" key was actually the EC key, so it is rejected automatically.
  - The 2013 PDF had four booklet copies of the same paper.
  - The 2014, 2015 and 2021 PDFs each bundled several sessions, which were split apart.
- **How ingestion works:**
  - It reads the PDF text layer first.
  - If the text is missing or garbled (more than 25% of lines are only 1–2 characters long), it falls back to on-device OCR (Apple Vision). OCR text boxes are rebuilt into lines.
  - **GATE parser:** regex finds `Q.n` and options (A)–(D), and handles three layout variants. Numbering is fixed to run 1..65 without going backwards. The official answer key supplies each question's type (MCQ/MSQ/NAT), marks and answer.
  - **Non-GATE papers:** Gemini splits them into questions and reports any new formats it sees, such as match-the-following.
  - **Interesting finding:** Gemini refuses to transcribe published GATE papers (its "recitation" filter), so we had to use local OCR.
- **Bloom's level:** assigned by verb-cue rules, checked from the highest level down. For example "design" means Create, "prove" means Analyze, "compute" means Apply. The default is Understand.
- **Deployment:**
  - FastAPI plus Docker on Render's free tier (512 MB).
  - The image ships only the database and the 7 MB classifier, with no torch.
  - Gemini model chains switch to the next model automatically when one runs out of its daily free-tier quota.

---

## Speaker 2: NLP analysis ("understanding the questions")

**Topics:** topic labelling (teacher–student distillation), text similarity, historical statistics, evaluation results.

**Important points**

- **Topic labelling in three stages:**
  1. **LLM teacher:** Gemini labels batches of 33 questions against the official syllabus. Its output is matched to the nearest valid syllabus name.
  2. **Zero-shot fallback:** MiniLM sentence embeddings with cosine similarity to the topic descriptions. Only 16 of 1,971 labels needed this; the teacher labelled 99.2%.
  3. **Student model:** TF-IDF (word 1–2 grams) plus logistic regression, trained on the teacher's labels. It labels new uploads on the server in milliseconds with no LLM call.
  - Ingesting the corpus always uses the teacher, so the student never learns from its own predictions.
- **Results** (2026 held out as unseen test data):
  - GATE CS reaches **77.7% topic accuracy** (macro-F1 0.731) and **88.5% subject accuracy**.
  - That is about 5 points above zero-shot and far above the majority-class baseline.
  - Trained on a single year of data it reached only 43.8%, which shows how much the data matters.
  - Be honest about DA: it has only 185 training questions, so it only ties zero-shot.
- **Similarity:**
  - TF-IDF over character 3–5-grams of the question stem plus options, compared with cosine similarity. Character grams cope with OCR noise.
  - Options are included because stems like "Which of the following is FALSE?" are generic.
  - Pairs from different years with similarity ≥ 0.55 count as recurring concepts. Example: SRTF scheduling in 2017 and again in 2019.
- **Statistics:**
  - Marks per unit per paper, and share of total marks.
  - **Trend:** the least-squares slope of marks against year. A slope above 0.5 means rising; below −0.5 means falling.
  - **Hot score:** each question contributes its marks × 0.8^(years ago), divided by the number of sessions that year. The result is normalised to 0–100. This combines marks, frequency and recency.

---

## Speaker 3: GenAI generation and study assistant ("making new papers")

**Topics:** the generation pipeline, answer verification, the assistant agent, live demo.

**Important points**

- **Request parsing:** text like "mid-sem paper for OS" becomes a structured `ExamRequest` (area, exam type, units, topics, difficulty).
  - Gemini fills it, then it is checked against the syllabus.
  - A regex parser with aliases (OS, DBMS, TOC) is the offline fallback.
- **Blueprint:**
  - A GATE mock has 65 questions and 100 marks.
  - The MCQ/MSQ/NAT mix comes from the historical average in the answer keys, rounded so the counts add up exactly.
  - A mid-sem paper has 5 two-mark questions and 5 five-mark questions (answer any four), for 30 marks.
- **Planning:**
  - Each slot's topic is sampled with probability ∝ hot score + 10. The +10 keeps topics that were never asked possible.
  - A chosen topic's weight is then halved to spread coverage.
  - Bloom levels are sampled from the corpus distribution.
- **RAG:**
  - Each prompt includes up to 3 real past questions on that topic as references.
  - The output must follow a JSON schema, with maths in LaTeX.
- **Validation:**
  - Format checks: exactly 4 options, and a valid answer key.
  - **Novelty:** any draft with similarity ≥ 0.8 to a past question is regenerated, with the rejected draft shown as a negative example.
  - **Blind verification:** a second Gemini call solves the question without seeing the key. If the answers disagree, the question is regenerated once; if it still fails, it is replaced with a real past question. This addresses LLM hallucination.
- **Offline mode:** without an API key, the same plan is filled with real past questions.
- **Study assistant:**
  - A Gemini function-calling agent in the ReAct style.
  - Its tools are the system's own functions: `syllabus_overview`, `hot_topics`, `search_past_questions`, `create_practice_set`, `get_answer`, `record_result`, `my_progress`.
  - Rules: it asks one question at a time and fetches the answer key only after the student replies.
  - **Priority** = (1 − smoothed accuracy) × (hot score + 10). Smoothed accuracy is (c+1)/(n+2), so one wrong answer doesn't mark a topic as completely unknown.
- **Demo** (end the talk with this): https://papermind-pmbz.onrender.com
  1. Generate a mid-sem paper.
  2. Show the answers.
  3. Ask the assistant to "quiz me on deadlock".
  - Open the site a minute early: the free tier sleeps and takes 30–60 s to wake up.

---

**Handover lines:**

- Speaker 1 to 2: "Now that we have 1,976 clean questions, what do they tell us?"
- Speaker 2 to 3: "Now that we know what's important, we use it to generate new papers."

If a fourth member presents, Speaker 3's part splits cleanly into generation and the assistant plus demo.
