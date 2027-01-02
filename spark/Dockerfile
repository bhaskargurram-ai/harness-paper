# Client image: runs the experiment code (dh.probe) and talks to the vLLM server on localhost:8001.
FROM python:3.12-slim
RUN pip install --no-cache-dir "openai>=1.40" "anthropic>=1.0" "datasets>=2.19" "pyyaml>=6" "bm25s>=0.2" math-verify sympy
ENV PYTHONPATH=/work PYTHONUNBUFFERED=1
WORKDIR /work
