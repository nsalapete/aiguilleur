FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 HF_HOME=/cache/huggingface

# CPU build of PyTorch: keeps the image several gigabytes smaller.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN useradd --create-home app && mkdir -p /cache/huggingface /app/artifacts && chown -R app /cache /app
COPY --chown=app . .
USER app

# The TF-IDF router trains in seconds from the outcomes stored in the repository.
RUN python -m src.training --router tfidf

EXPOSE 8501 8000
HEALTHCHECK --interval=30s --start-period=40s CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8501/_stcore/health')"
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--browser.gatherUsageStats=false"]
