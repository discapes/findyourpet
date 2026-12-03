FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

WORKDIR /app

RUN pip install --no-cache-dir \
    timm \
    pillow \
    numpy \
    scikit-learn \
    fastapi \
    uvicorn \
    python-multipart \
    httpx

COPY augmentations.py model.py eval_benchmark.py serve.py /app/
COPY checkpoints/arctic_pet_reid_best.pt /app/checkpoints/arctic_pet_reid_best.pt
COPY results/benchmark_results.json /app/results/benchmark_results.json

ENV PET_REID_CHECKPOINT=/app/checkpoints/arctic_pet_reid_best.pt
ENV PET_REID_BENCHMARK=/app/results/benchmark_results.json

EXPOSE 8000
CMD ["uvicorn", "serve:app", "--host", "0.0.0.0", "--port", "8000"]
