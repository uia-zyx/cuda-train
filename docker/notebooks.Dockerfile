# Independent CPU-first notebook environment; original CUDA Dockerfile untouched.
FROM python:3.11-slim
WORKDIR /course
COPY notebooks/requirements.txt /tmp/notebook-requirements.txt
RUN python -m pip install --no-cache-dir -r /tmp/notebook-requirements.txt
COPY notebooks/ /course/notebooks/
COPY MODELS_FROM_SCRATCH.md /course/
COPY scripts/run_model_notebooks.py /course/scripts/run_model_notebooks.py
RUN useradd --create-home --uid 1000 learner && chown -R learner:learner /course
USER learner
EXPOSE 8888
CMD ["python","-m","jupyterlab","--ip=0.0.0.0","--no-browser","--ServerApp.root_dir=/course/notebooks"]
