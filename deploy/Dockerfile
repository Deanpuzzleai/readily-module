FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1
WORKDIR /app
COPY requirements*.txt ./
RUN pip install --no-cache-dir -r requirements-cloud.txt
COPY readily/ readily/
COPY web/dist/ web/dist/
USER 65532:65532
RUN python -c "from agents import Agent, Runner, OpenAIResponsesModel; from readily import cloud_app, cloud_worker, agent_review, agent_tools, sdk_meter, google_rank"
CMD ["python", "-m", "readily.cloud_app"]
