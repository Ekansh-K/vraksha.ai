ARG PUBLIC_PHOTO_IMAGE=vriksha-photo-api:lambda-public-photo
ARG SEVEN_CROP_IMAGE=vriksha-photo-api:lambda-public-seven
FROM ${SEVEN_CROP_IMAGE} AS classifiers
FROM ${PUBLIC_PHOTO_IMAGE}

ENV HF_HOME=/tmp/huggingface
USER root
COPY --from=classifiers /model/research/ /model/research/
COPY src/vriksha/dinov3_pilot.py src/vriksha/photo_api.py src/vriksha/public_predictions.py src/vriksha/research.py /app/src/vriksha/
USER 10001:10001

RUN python -c "from vriksha.public_predictions import BUNDLE_SHA256; from vriksha.research import ResearchModels; ResearchModels('/model/research/models.json', BUNDLE_SHA256)"
CMD ["--model", "dinov3-small", "--bundle", "/model/pilot.pt", "--pilot-auth", "--public-detector", "/model/leaf-detector.pt", "--public-models", "/model/research/models.json"]
