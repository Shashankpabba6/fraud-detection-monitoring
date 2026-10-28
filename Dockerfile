FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 MPLCONFIGDIR=/tmp/mpl
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY fraud ./fraud
COPY tests ./tests
RUN useradd --create-home app && mkdir -p data reports/figures && chown -R app /app
USER app
CMD ["python", "-m", "fraud.train"]
