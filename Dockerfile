FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# No API keys needed: the default backend is the deterministic mock LLM.
CMD ["python", "-m", "agent", "run", "What is 124 * 37?"]
