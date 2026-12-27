import json

from django.http import JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.http import require_POST
from rest_framework import status
from rest_framework.decorators import api_view
from rest_framework.response import Response

from .models import Analysis
from .services.documents import extract_text
from .services.rag import analyze, answer_question

MIN_CHARS = 80


def _collect(request, prefix):
    """Return pasted text, or extracted text from an uploaded file."""
    uploaded = request.FILES.get(f"{prefix}_file")
    if uploaded:
        return extract_text(uploaded)
    return (request.POST.get(f"{prefix}_text") or "").strip()


def home(request):
    recent = Analysis.objects.all()[:6]
    return render(request, "analysis/home.html", {"recent": recent})


@require_POST
def create_analysis(request):
    try:
        resume_text = _collect(request, "resume")
        job_text = _collect(request, "job")
    except ValueError as exc:
        return render(request, "analysis/home.html",
                      {"error": str(exc), "recent": Analysis.objects.all()[:6]}, status=400)
    if len(resume_text) < MIN_CHARS or len(job_text) < MIN_CHARS:
        return render(request, "analysis/home.html", {
            "error": "Please provide a fuller resume and job description (upload a PDF/TXT or paste the text).",
            "recent": Analysis.objects.all()[:6],
        }, status=400)
    title = (request.POST.get("title") or "").strip() or "Resume vs job analysis"
    analysis = Analysis.objects.create(
        title=title[:200], resume_text=resume_text, job_text=job_text,
        result=analyze(resume_text, job_text),
    )
    return redirect("analysis_detail", pk=analysis.pk)


def analysis_detail(request, pk):
    analysis = get_object_or_404(Analysis, pk=pk)
    return render(request, "analysis/detail.html", {"analysis": analysis, "r": analysis.result})


@require_POST
def ask(request, pk):
    analysis = get_object_or_404(Analysis, pk=pk)
    try:
        question = (json.loads(request.body or "{}").get("question") or "").strip()
    except json.JSONDecodeError:
        question = (request.POST.get("question") or "").strip()
    if not question:
        return JsonResponse({"error": "Ask a question first."}, status=400)
    return JsonResponse(answer_question(analysis.resume_text, analysis.job_text, question))


# ---------------------------------------------------------------------------
# JSON API (Django REST Framework)
# ---------------------------------------------------------------------------

@api_view(["POST"])
def api_analyze(request):
    resume_text = (request.data.get("resume_text") or "").strip()
    job_text = (request.data.get("job_text") or "").strip()
    if len(resume_text) < MIN_CHARS or len(job_text) < MIN_CHARS:
        return Response({"error": "resume_text and job_text must each be at least 80 characters."},
                        status=status.HTTP_400_BAD_REQUEST)
    analysis = Analysis.objects.create(
        title=(request.data.get("title") or "Resume vs job analysis")[:200],
        resume_text=resume_text, job_text=job_text,
        result=analyze(resume_text, job_text),
    )
    return Response({"id": analysis.pk, "title": analysis.title, "result": analysis.result},
                    status=status.HTTP_201_CREATED)


@api_view(["POST"])
def api_ask(request, pk):
    analysis = get_object_or_404(Analysis, pk=pk)
    question = (request.data.get("question") or "").strip()
    if not question:
        return Response({"error": "question is required."}, status=status.HTTP_400_BAD_REQUEST)
    return Response(answer_question(analysis.resume_text, analysis.job_text, question))
