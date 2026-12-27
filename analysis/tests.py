import json

from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase
from django.urls import reverse

from .models import Analysis
from .services.rag import analyze, answer_question, chunk_text, extract_skills

RESUME = (
    "Junior Python and Django developer. Built a Django blog and a REST API "
    "with Django REST Framework. Skills: Python, Django, DRF, Flask, SQL, "
    "SQLite, HTML, CSS, Git, GitHub, Postman, testing. Business Administration "
    "student with upper-intermediate English."
)
JOB = (
    "Junior Backend Developer: build REST APIs with Python and Django REST "
    "Framework, write SQL against PostgreSQL, ship with Git and Docker. "
    "Redis and Celery are a plus. English and communication required."
)


class RagServiceTests(TestCase):
    def test_chunking_overlaps_and_covers_text(self):
        chunks = chunk_text("Sentence one is here. " * 80)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(chunks))

    def test_skill_extraction(self):
        skills = extract_skills("I use Python, Django and PostgreSQL daily.")
        self.assertIn("Python", skills)
        self.assertIn("Django", skills)
        self.assertIn("PostgreSQL", skills)

    def test_analyze_scores_and_gaps(self):
        result = analyze(RESUME, JOB)
        self.assertGreater(result["score"], 40)
        self.assertIn("Python", result["matched_skills"])
        self.assertIn("Docker", result["missing_skills"])
        self.assertTrue(result["evidence"])
        self.assertTrue(result["interview_questions"])

    def test_answer_question_cites_sources(self):
        out = answer_question(RESUME, JOB, "Which database does the job require?")
        self.assertTrue(out["citations"])
        self.assertIn("PostgreSQL", out["answer"])


class ViewTests(TestCase):
    def test_home_loads(self):
        self.assertEqual(self.client.get(reverse("home")).status_code, 200)

    def test_create_analysis_from_text(self):
        response = self.client.post(reverse("create_analysis"), {
            "title": "Test role", "resume_text": RESUME, "job_text": JOB,
        })
        self.assertEqual(response.status_code, 302)
        analysis = Analysis.objects.get()
        self.assertGreater(analysis.result["score"], 0)
        detail = self.client.get(reverse("analysis_detail", args=[analysis.pk]))
        self.assertContains(detail, "Matched skills")

    def test_create_analysis_from_txt_upload(self):
        response = self.client.post(reverse("create_analysis"), {
            "resume_file": SimpleUploadedFile("resume.txt", RESUME.encode()),
            "job_file": SimpleUploadedFile("job.txt", JOB.encode()),
        })
        self.assertEqual(response.status_code, 302)
        self.assertEqual(Analysis.objects.count(), 1)

    def test_short_input_rejected(self):
        response = self.client.post(reverse("create_analysis"),
                                    {"resume_text": "hi", "job_text": "there"})
        self.assertEqual(response.status_code, 400)

    def test_ask_endpoint(self):
        analysis = Analysis.objects.create(
            title="t", resume_text=RESUME, job_text=JOB, result=analyze(RESUME, JOB))
        response = self.client.post(
            reverse("ask", args=[analysis.pk]),
            data=json.dumps({"question": "What Python experience is shown?"}),
            content_type="application/json",
        )
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["citations"])

    def test_api_analyze_and_ask(self):
        response = self.client.post(reverse("api_analyze"),
                                    data=json.dumps({"resume_text": RESUME, "job_text": JOB}),
                                    content_type="application/json")
        self.assertEqual(response.status_code, 201)
        pk = response.json()["id"]
        ask = self.client.post(reverse("api_ask", args=[pk]),
                               data=json.dumps({"question": "Is Docker required?"}),
                               content_type="application/json")
        self.assertEqual(ask.status_code, 200)
