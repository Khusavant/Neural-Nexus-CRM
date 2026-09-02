FROM python:3.11-slim

# Set work dir to backend directory (preserves path assumptions in seed.py)
WORKDIR /work/Frontend_BackEnd/backend

# Copy backend application code
COPY Frontend_BackEnd/backend/ /work/Frontend_BackEnd/backend/

# Copy ML model files and data (relative to project root /work)
COPY ./Supervised_Learning/ /work/Supervised_Learning/
COPY ./Unsupervised_Learning/ /work/Unsupervised_Learning/
COPY ./Deep_Learning/ /work/Deep_Learning/
COPY ./Explainable_AI/ /work/Explainable_AI/
COPY ./data/ /work/data/

# Install dependencies
COPY Frontend_BackEnd/backend/requirements.txt /tmp/req.txt
RUN pip install --no-cache-dir -r /tmp/req.txt && rm /tmp/req.txt

# Copy .env (can be overridden by docker-compose env_file)
COPY Frontend_BackEnd/backend/.env /work/Frontend_BackEnd/backend/.env

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
