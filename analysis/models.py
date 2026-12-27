from django.db import models


class Analysis(models.Model):
    title = models.CharField(max_length=200, default="Untitled analysis")
    resume_text = models.TextField()
    job_text = models.TextField()
    result = models.JSONField(default=dict)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return f"{self.title} ({self.result.get('score', '?')}%)"
