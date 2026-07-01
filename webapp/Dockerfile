# Hugging Face Spaces (Docker SDK) — runs the Flask app on port 7860
FROM python:3.11-slim

# Spaces runs containers as a non-root user (uid 1000)
RUN useradd -m -u 1000 user
WORKDIR /app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=user . .
RUN mkdir -p static/uploads && chown -R user:user /app

USER user
ENV PORT=7860
EXPOSE 7860

# gunicorn with 1 worker (the model is loaded once, in-process),
# generous timeout so the first request can load the 130MB model.
CMD ["gunicorn", "-b", "0.0.0.0:7860", "-w", "1", "--timeout", "300", "app:app"]
