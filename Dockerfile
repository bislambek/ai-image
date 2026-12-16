FROM python:3.12-slim

# Create non-root user required by Hugging Face Spaces
RUN useradd -m -u 1000 user

ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface \
    PYTHONUNBUFFERED=1

WORKDIR $HOME/app

# Install lightweight CPU-only PyTorch first to keep build fast and RAM usage low
COPY --chown=user:user requirements-space.txt $HOME/app/requirements-space.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements-space.txt

# Copy source code, calibrated ensemble bundle, and Streamlit app
COPY --chown=user:user src $HOME/app/src
COPY --chown=user:user app $HOME/app/app
COPY --chown=user:user results/models $HOME/app/results/models
COPY --chown=user:user pyproject.toml $HOME/app/pyproject.toml

RUN mkdir -p $HF_HOME && chown -R user:user $HOME

USER user

EXPOSE 7860

CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port=7860", "--server.address=0.0.0.0", "--server.headless=true", "--server.enableCORS=false", "--server.enableXsrfProtection=false", "--browser.gatherUsageStats=false"]
