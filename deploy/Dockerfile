FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libstdc++6 && rm -rf /var/lib/apt/lists/*
COPY requirements*.txt ./
RUN pip install --no-cache-dir -r requirements-cloud.txt
COPY runtime/ runtime/
COPY readily/ readily/
COPY web/dist/ web/dist/
USER 65532:65532
RUN python -c "from agents import Agent, Runner, OpenAIResponsesModel; from readily import cloud_app, cloud_worker, agent_review, agent_tools, sdk_meter; from readily.minilm import MiniLM; MiniLM(__import__('pathlib').Path('runtime/models/minilm'))"
CMD ["python", "-m", "readily.cloud_app"]
