FROM python:3.11-slim-bookworm AS photo-api

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 VRIKSHA_CPU_THREADS=2
WORKDIR /app

RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.6.0 torchvision==0.21.0
COPY pyproject.toml ./
COPY src/ src/
RUN pip install --no-cache-dir '.[foundation,encoder-study,serve]' && pip check

USER 10001:10001
EXPOSE 8765
HEALTHCHECK --interval=15s --timeout=3s --start-period=45s \
    CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8765/health', timeout=2).close()"]
ENTRYPOINT ["python", "-m", "vriksha.photo_api", "--server", "waitress", "--host", "0.0.0.0"]
CMD ["--bundle", "/model/teacher.pt"]

FROM public.ecr.aws/awsguru/aws-lambda-adapter@sha256:9d6b29a45b14a4a70f88d53c68b6d5bab1b22d75baca733958fee59308c509b8 AS lambda-adapter

FROM photo-api AS lambda-pilot
ENV AWS_LWA_PORT=8765 AWS_LWA_READINESS_CHECK_PATH=/health AWS_LWA_ASYNC_INIT=true \
    AWS_LWA_READINESS_CHECK_HEALTHY_STATUS=200 VRIKSHA_CPU_THREADS=1 \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=/app/src
USER root
RUN install -d -m 0755 /model
COPY src/ /app/src/
COPY --from=lambda-adapter /lambda-adapter /opt/extensions/lambda-adapter
COPY --from=checkpoint --chmod=0444 /dinov3-small.pt /model/pilot.pt
COPY --from=checkpoint --chmod=0444 /dinov3-license.md /model/dinov3-license.md
ARG MODEL_SHA256
USER 10001:10001
RUN printf '%s  /model/pilot.pt\n' "$MODEL_SHA256" | sha256sum -c -
CMD ["--model", "dinov3-small", "--bundle", "/model/pilot.pt", "--pilot-auth"]

FROM lambda-pilot AS lambda-public-photo
USER root
COPY --from=leaf_detector --chmod=0444 /tomato-leaf-ssdlite.pt /model/leaf-detector.pt
ARG LEAF_DETECTOR_SHA256
USER 10001:10001
RUN printf '%s  /model/leaf-detector.pt\n' "$LEAF_DETECTOR_SHA256" | sha256sum -c -
CMD ["--model", "dinov3-small", "--bundle", "/model/pilot.pt", "--pilot-auth", "--public-detector", "/model/leaf-detector.pt"]

FROM lambda-pilot AS lambda-research
ARG RESEARCH_SHA256
ENV VRIKSHA_RESEARCH_SHA256=$RESEARCH_SHA256
USER root
RUN install -d -m 0755 /model/research/base /model/research/large
COPY --from=research_bundle --chmod=0444 /models.json /training.json /dinov2-license.txt /model/research/
COPY --from=research_bundle --chmod=0444 /base/config.json /base/model.safetensors /model/research/base/
COPY --from=research_bundle --chmod=0444 /large/config.json /large/model.safetensors /model/research/large/
USER 10001:10001
RUN printf '%s  /model/research/models.json\n' "$VRIKSHA_RESEARCH_SHA256" | sha256sum -c -
CMD ["--model", "dinov3-small", "--bundle", "/model/pilot.pt", "--pilot-auth", "--research-manifest", "/model/research/models.json"]

FROM lambda-public-photo AS lambda-public-predictions
ENV HF_HOME=/tmp/huggingface
USER root
RUN install -d -m 0755 /model/research/base /model/research/large
COPY --from=research_bundle --chmod=0444 /models.json /training.json /dinov2-license.txt /model/research/
COPY --from=research_bundle --chmod=0444 /base/config.json /base/model.safetensors /model/research/base/
COPY --from=research_bundle --chmod=0444 /large/* /model/research/large/
USER 10001:10001
RUN python -c "from vriksha.public_predictions import BUNDLE_SHA256; from vriksha.research import ResearchModels; ResearchModels('/model/research/models.json', BUNDLE_SHA256)"
CMD ["--model", "dinov3-small", "--bundle", "/model/pilot.pt", "--pilot-auth", "--public-detector", "/model/leaf-detector.pt", "--public-models", "/model/research/models.json"]

FROM photo-api AS local
