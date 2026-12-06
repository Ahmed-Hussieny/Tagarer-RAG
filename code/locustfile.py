"""Locust load test for Tagarer AI Service.
Tests /health, /search, /qa/ask, /upload endpoints under load.

Auth: the service verifies JWTs issued by the main Tagarer app and no longer
has register/login endpoints (ISSUE-TEST-002 fix). Tokens are minted locally
with the shared secret. Load-test users are NOT seeded into the users table,
so credit-metered endpoints respond 402 — counted as success; seed rows via
scripts/seed_demo.py first if you need real credit-deduction paths.
"""
import os
import random
import uuid
from datetime import UTC, datetime, timedelta

import jwt
from locust import HttpUser, between, tag, task


def _mint_token(user_id: str) -> str:
    from app.core.config import settings

    return jwt.encode(
        {
            "sub": user_id,
            "email": f"{user_id}@loadtest.local",
            "role": "user",
            "type": "access",
            "exp": datetime.now(UTC) + timedelta(hours=2),
        },
        settings.JWT_SECRET_KEY,
        algorithm=settings.JWT_ALGORITHM,
    )


class TagarerUser(HttpUser):
    """Simulates a real Tagarer user doing searches and asking questions."""

    wait_time = between(1, 5)  # Realistic user think time

    def on_start(self):
        """Mint a main-app-style JWT (or use LOADTEST_TOKEN env override)."""
        token = os.environ.get("LOADTEST_TOKEN", "")
        if not token:
            token = _mint_token(f"loadtest_{uuid.uuid4().hex[:8]}")
        self.headers = {"Authorization": f"Bearer {token}"}

    @tag("health")
    @task(2)
    def health_check(self):
        """Check health endpoint — lightweight, high frequency."""
        self.client.get("/health")

    @tag("search")
    @task(5)
    def search_documents(self):
        """Search documents — main user flow."""
        queries = [
            "machine learning",
            "artificial intelligence",
            "data science",
            "الذكاء الاصطناعي",
            "تحليل البيانات",
            "deep learning",
            "natural language processing",
            "تعلم الآلة",
            "computer vision",
            "blockchain technology",
            "quantum computing",
            "cybersecurity trends",
            "cloud computing",
            "edge computing",
            "Internet of Things IoT",
        ]
        q = random.choice(queries)
        with self.client.get(
            f"/api/v1/search/?q={q}&top_k=5&mode=hybrid",
            headers=self.headers,
            catch_response=True,
            name="/api/v1/search/",
        ) as resp:
            if resp.status_code == 200:
                resp.success()
            elif resp.status_code == 402:
                # Out of credits — acceptable
                resp.success()
            elif resp.status_code == 429:
                # Rate limited — acceptable
                resp.success()
            else:
                resp.failure(f"Unexpected status: {resp.status_code}")

    @tag("qa")
    @task(3)
    def ask_question(self):
        """Ask a Q&A question — heavier, LLM call."""
        questions = [
            "What is machine learning?",
            "Explain neural networks",
            "ما هو الذكاء الاصطناعي",
            "How does deep learning work?",
            "What are transformers in NLP?",
            "Explain supervised vs unsupervised learning",
            "What is computer vision used for?",
            "How do recommendation systems work?",
            "What is natural language processing?",
            "Explain reinforcement learning",
        ]
        q = random.choice(questions)
        with self.client.post(
            "/api/v1/qa/ask",
            json={"query": q, "top_k": 5, "use_hybrid": True},
            headers=self.headers,
            catch_response=True,
            name="/api/v1/qa/ask",
        ) as resp:
            if resp.status_code == 200:
                resp.success()
            elif resp.status_code == 402:
                resp.success()
            elif resp.status_code == 429:
                resp.success()
            else:
                resp.failure(f"Unexpected status: {resp.status_code}")

    @tag("upload")
    @task(1)
    def upload_document(self):
        """Upload a document — less frequent, heavier."""
        import io
        content = f"""Load Test Document
        This is a test document for load testing the Tagarer AI platform.
        It contains various topics about artificial intelligence and machine learning.
        Machine learning is a subset of artificial intelligence.
        Deep learning uses neural networks with many layers.
        Natural language processing helps computers understand text.
        Computer vision enables machines to interpret images.
        Reinforcement learning trains agents through rewards.
        """
        files = {"file": ("loadtest_doc.txt", io.StringIO(content), "text/plain")}
        with self.client.post(
            "/api/v1/upload/",
            files=files,
            headers=self.headers,
            catch_response=True,
            name="/api/v1/upload/",
        ) as resp:
            if resp.status_code in (200, 201):
                resp.success()
            elif resp.status_code == 402:
                resp.success()
            elif resp.status_code == 429:
                resp.success()
            else:
                resp.failure(f"Unexpected status: {resp.status_code}")
