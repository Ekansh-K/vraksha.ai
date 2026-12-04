# CPU photo-check container

The container uses the same API and saved model as the Android prototype. It runs CPU-only PyTorch and serves HTTP with Waitress. The process starts as a non-root user, loads the model once, and limits uploads to 3 MiB. Mount the trusted checkpoint read-only. The image build context contains the Python package and excludes checkpoints, datasets, and local project configuration.

## Run the container locally

Run from the repository root with Docker Desktop running. Replace the bundle path with the trusted checkpoint you want to test.

```powershell
docker build --platform linux/amd64 -t vriksha-photo-api:local ./vriksha
$bundle = (Resolve-Path 'scratch/teacher-setup-review/teacher.pt').Path
docker run --rm --name vriksha-photo-api --cpus 2 --memory 2g --read-only `
  --tmpfs '/tmp:size=32m' --publish 127.0.0.1:8765:8765 `
  --mount "type=bind,source=$bundle,target=/model/teacher.pt,readonly" `
  vriksha-photo-api:local
```

In a separate shell, check readiness and benchmark one or more approved test photos. The Android emulator can use the same loopback port as the development service.

```powershell
Invoke-RestMethod http://127.0.0.1:8765/health
python vriksha/scripts/benchmark_photo_api.py --requests 24 --concurrency 1 path/to/photo.jpg
python vriksha/scripts/benchmark_photo_api.py --requests 24 --concurrency 4 path/to/photo.jpg
```

Use separate runs for each concurrency level. Compare p50, p95, throughput, and the returned outcomes. Retakes skip inference, so include the outcome breakdown when you report capacity. The script checks that the model version matches the health response and that the research policy returns no condition. To compare a smaller configuration, use `--cpus 1 --env VRIKSHA_CPU_THREADS=1` with the same memory limit and fixtures.

## Local benchmark

Docker Desktop ran the Linux amd64 image with the saved teacher `adapt-dino-9c84e9d6d28c`, one HTTP worker, and a 2 GiB memory cap. Each run cycled through the same four PlantDoc development photos and measured 24 loopback uploads after three warmups. Every measured request ran inference and returned uncertain.

| CPU limit and PyTorch threads | Concurrent requests | p50 | p95 | Requests per second |
| --- | ---: | ---: | ---: | ---: |
| 1 | 1 | 657 ms | 714 ms | 1.50 |
| 1 | 4 | 2.59 s | 2.78 s | 1.53 |
| 2 | 1 | 396 ms | 435 ms | 2.54 |
| 2 | 4 | 1.53 s | 1.62 s | 2.57 |

The cached image became ready in about five seconds in both runs. Docker reported 466 MiB after the one-CPU run and 495 MiB after the two-CPU run. These are post-run readings. The test measures local service capacity and excludes AWS startup, the load balancer, and phone upload time.

## AWS deployment boundary

Treat this image as a candidate for a private CPU pilot. A deployment needs a private ECR repository, an approved way to supply the versioned checkpoint, and an HTTPS entry point restricted to pilot users. Point service health checks at `/health`. Use the same photo fixtures and concurrency levels on the selected AWS instance or task size. If using Fargate, the one-vCPU, 2 GB configuration is valid. A two-vCPU Fargate task needs at least 4 GB. [Amazon ECS container health checks](https://docs.aws.amazon.com/AmazonECS/latest/developerguide/healthcheck.html) · [Fargate task CPU and memory](https://docs.aws.amazon.com/AmazonECS/latest/developerguide/fargate-tasks-services.html)

The service currently returns retake and uncertain outcomes. Field qualification and authorized AWS access are separate prerequisites for a farmer-facing rollout.

## AWS Free plan pilot

The pilot runs the DINOv3-Small API on on-demand Lambda in `us-west-2` and uses a Lambda HTTPS URL. Verify the AWS account plan is `FREE` and `ACTIVE` before provisioning or publishing an image. The pilot uses Free plan credits and is available while that plan remains active.

The first live health check after a function update took 77 seconds. The Android client allows 110 seconds for HTTPS reads and 30 seconds for loopback HTTP reads.

The 22 November pilot update uses the tomato study's sharpness check on the submitted photo or selected region. In the packaged runtime, the update requested a retake for a blurry sample the previous image passed. Both sharper samples passed. CloudFormation updated the image in place, and Lambda reported the same HTTPS hostname.

The 22 November deployment used `sha256:f2390d1120f52226073847cead802a73f995193b4f7b81612c610656a34b5a17`. The preceding pilot image was `sha256:ad5a9ef0243ec3f57646ed603973137947467f9f02ad7b812983256335ed0d49`.

[The bootstrap stack](../infra/aws/pilot-bootstrap.yaml) creates the private ECR repository, a Lambda runtime role, and a deployment role trusted by `vriksha-dev`. [The service stack](../infra/aws/photo-pilot.yaml) uses the image digest and runtime role ARN. Run it as `vriksha-photo-pilot` in the same Region as the bootstrap stack.

The `lambda-pilot` Docker target adds the AWS Lambda Web Adapter, the model bundle, and the DINOv3 license to the existing CPU image. Put the [DINOv3 license](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md) at `scratch/dinov3-pilot/dinov3-license.md` beside the bundle. Build from the repository root.

```powershell
docker buildx build --platform linux/amd64 --provenance=false --sbom=false `
  --target lambda-pilot --build-context checkpoint=./scratch/dinov3-pilot `
  --build-arg MODEL_SHA256=905ec6e68a5ae8edbcc9ad4bd5453b2031305b7b86cb1d9c1f9b6e7412ecbbc1 `
  --tag vriksha-photo-api:lambda-pilot --load ./vriksha
```

Set `PilotTokenDigests` to a JSON object mapping each tester code's SHA-256 digest to its Unix expiry time in seconds. Generate each code with 32 cryptographically random bytes encoded as lowercase hex. Give the plaintext code only to its tester. To revoke a code before expiry, remove its digest and update the stack. An empty object disables photo checks.

```powershell
python vriksha/scripts/benchmark_photo_api.py --endpoint https://PILOT_HOST --pilot-auth path/to/photo.jpg
```

## Code-free Android photo checks

On 23 November 2026, CloudFormation updated `vriksha-photo-pilot` in `us-west-2` to the verified image `sha256:90ca5ddda5095a499913f7dea285ed796abbbc341c3253ad99849310534e8278` with `EnablePublicPhotoChecks=1`. The AWS account was on an active Free plan. The deployment reused the existing HTTPS hostname and pilot access configuration.

`POST /v1/app/photo-check` accepts an image, the selected crop, and the photo view. It returns photo-quality feedback and a leaf selection for original tomato photos when the detector finds candidates. The public route does not run disease inference or return disease names. The hosted smoke test verified photo passes, blur retakes, single- and multiple-leaf suggestions, and close-ups for all seven crop choices. The private pilot route returned HTTP 401 without a code, and the research route returned HTTP 404. The first health check after deployment took 42.7 seconds.

Build the hosted image with the `lambda-public-photo` target, the existing `checkpoint` context, and a `leaf_detector` context containing `tomato-leaf-ssdlite.pt`. Set `LEAF_DETECTOR_SHA256` to `e22d03a15d1bc2b1f97141e0ff527c2207015644987b844296f91411355f7068`. CloudFormation can disable the public route with `EnablePublicPhotoChecks=0`. The previous pilot image remains available by digest for rollback.

## Code-free crop suggestions

Android v0.8.0 and later use `POST /v1/app/classify` on the same HTTPS endpoint. Send the crop and photo view with the JPEG, PNG, or WebP upload. Original tomato photos use the existing leaf detector and can return leaf choices before classification. The service returns at most one `suggestion` and leaves `condition` null. A photo with a weak or unsupported first match returns `uncertain`.

| Crop | Suggestions available |
| --- | --- |
| Tomato | Bacterial spot, late blight, Septoria leaf spot, no clear signs |
| Potato | Early blight, late blight, no clear signs |
| Maize | Common rust, no clear signs |
| Rice | Brown spot, leaf blast, no clear signs |

The table describes the original four-crop release. The seven-crop release below adds bell pepper, chilli, and cassava.

The exact score cutoffs are in [public_predictions.py](src/vriksha/public_predictions.py). On development replays, the final encoder and rules returned 8 of 40 selected PlantDoc tomato photos and got 7 right. They returned 7 of 113 PlantCity tomato photos and got all 7 right. On Punjab potato, they got 45 of 51 returned matches right. On Pretoria and FieldMaizeLeaf-8 maize, they got 29 of 35 right across both sites. On the rice IoT replay, they got 77 of 82 right. These were development photos used to choose the cutoffs. The suggestions still need independent field evaluation.

Build with the `lambda-public-predictions` target and the same checkpoint and detector contexts as the photo-check image. Run [compact_public_tomato.py](scripts/compact_public_tomato.py) with the frozen four-crop model directory and a new output directory. Supply the output as the `research_bundle` named build context. The build verifies the encoder weight hashes. The runtime verifies the frozen manifest and encoder configuration, then opens each encoder when the first request needs it. The tomato weights use grouped 8-bit storage and expand into float32 for inference.

In the existing stack, set `EnablePublicPhotoChecks=1` and `EnablePublicPredictions=1`. Setting the prediction flag to `0` disables `/v1/app/classify`. Both APK versions can still use `/v1/app/photo-check` for leaf selection and retakes. v0.8.0 shows an inline availability message if the classifier is disabled.

On 23 November 2026, `vriksha-photo-pilot` completed deployment of image `sha256:1343391dcc9c3286596baead6577b63122e6959d6615a772723958823cea6bd1` in `us-west-2` with 3,008 MB of memory. The first health check took 14.2 seconds. The first live tomato prediction returned bacterial spot in 54.0 seconds. Potato early blight, maize common rust, and rice brown spot returned in 4.6, 2.8, and 2.1 seconds. An earlier float16 image took 137.7 seconds on a cold tomato invocation and caused the desktop client to disconnect. The final deployment passed tests for tomato leaf selection, blurry photos, a withheld label, the existing quality endpoint, and private-route isolation.

### Seven-crop build

Android v0.9.0 uses the detector only to decide whether to offer the manual frame on a tomato original. The preview request sends `X-Leaf-Framing: manual`. It returns a status without leaf coordinates. The photo review also lets the user draw a frame for another crop or use the whole photo. **Check photo** uses the classifier endpoint even when the user chooses the whole image.

The candidate adds bell pepper bacterial spot, chilli powdery mildew, cassava bacterial blight, cassava mosaic disease, and no clear signs for each of the three crops. On the selected development groups and final cutoffs, bell pepper returned 32 matches with 32 correct. Chilli returned 21 with 21 correct on held-out images from the Ballari deposit, which also supplied different fitting images. Cassava returned 42 with 41 correct on the combined Ghana and Tanzania replay. These are development checks.

The bell pepper head uses the existing PlantVillage and PlantDoc features with a split of YEESI healthy leaves by capture day. The chilli head combines the Hawassa release with Ballari photos. The cassava head uses the Tamil Nadu and Ghana CCMT exports. The build contains the model weights and manifest. [YEESI](https://zenodo.org/records/7893938) · [Hawassa](https://zenodo.org/records/17087046) · [Ballari](https://data.mendeley.com/datasets/tf9dtfz9m6/2) · [Tamil Nadu](https://data.mendeley.com/datasets/3832tx2cb2/1) · [CCMT](https://data.mendeley.com/datasets/bwh3zbpkpv/1)

[package_public_crops.py](scripts/package_public_crops.py) uses the staged development files and the pinned compact four-crop bundle to assemble the seven-crop bundle. The Lambda image verifies its manifest and model weights.

On 26 November 2026 the stack activated image `sha256:29089dc46d4df81fa9a0045d4fde31ff6e6ec1f8ecf5b8c215cf1752a22d727f`. The local and hosted tests returned all seven expected suggestions and preserved the single-leaf, manual-frame, and blurry-photo routes. For cassava guidance, the app uses the IITA field guide. [IITA cassava field guide](https://www.iita.org/wp-content/uploads/2016/06/Starting_a_cassava_farm.pdf)

A separate HTTPS replay matched the expected uncertain tomato result and timed the seven fixtures. Nine follow-up requests across bell pepper, chilli, and cassava all matched in 1.64 to 1.89 seconds each. The private photo-check route returned HTTP 401 without a code. The private research route returned HTTP 404. These are smoke-test timings. The scoped deployment role confirmed an active Free plan with US$119.95 in credits and a reported expiration date of 20 May 2027. The ECR scan completed with 15 high findings and no critical findings. The previous image also had 15 high findings and remains in ECR for rollback.

## DINOv3-Small pilot

The Android pilot uses the DINOv3-Small bundle. If `http://127.0.0.1:8877/health` already reports `dinov3-small-905ec6e68a5a`, use the running service.

If `scratch/dinov3-pilot/dinov3-small.pt` is missing, export it with local CUDA and the foundation and encoder-study dependencies installed. The export uses the full comparison's preprocessed photo cache and checks validation predictions after refitting the head.

```powershell
python vriksha/scripts/export_dinov3_pilot.py --manifest cropcare/artifacts/bangladesh-maize-v2/development.csv --study scratch/field-encoder-full --output scratch/dinov3-pilot/dinov3-small.pt
```

Build the container image if you do not already have `vriksha-photo-api:dinov3`.

```powershell
docker build --platform linux/amd64 -t vriksha-photo-api:dinov3 ./vriksha
```

Run the container on the laptop from the repository root.

```powershell
$bundle = (Resolve-Path 'scratch/dinov3-pilot/dinov3-small.pt').Path
docker run --rm --name vriksha-dinov3-pilot --cpus 2 --memory 2g --read-only `
  --tmpfs '/tmp:size=32m' --publish 127.0.0.1:8877:8765 `
  --mount "type=bind,source=$bundle,target=/model/pilot.pt,readonly" `
  vriksha-photo-api:dinov3 --model dinov3-small --bundle /model/pilot.pt
```

`GET /health` identifies the loaded bundle by checksum. The app continues to receive retake and uncertain outcomes with no condition. The same image accepts the teacher bundle when started with `--model teacher`.

Bundle `dinov3-small-905ec6e68a5a` reproduced all 3,644 validation predictions after refitting on 22,551 training rows. Float32 CPU scoring agreed on 64 of 64 sampled predictions from the mixed-precision CUDA comparison.

The local comparison used the same four PlantDoc development photos, two CPUs, 2 GiB, and one HTTP worker for both bundles. Each row records 24 loopback requests after three warmups. Every timed request ran inference.

| Served bundle | Concurrent requests | p50 | p95 | Requests per second |
| --- | ---: | ---: | ---: | ---: |
| Teacher | 1 | 438 ms | 462 ms | 2.29 |
| DINOv3-Small | 1 | 84 ms | 116 ms | 11.28 |
| Teacher | 4 | 1.69 s | 1.88 s | 2.33 |
| DINOv3-Small | 4 | 325 ms | 399 ms | 11.92 |

This compares the two serving pipelines. The teacher uses two views at 336 pixels, and the pilot uses one 224-pixel view. These timings exclude phone uploads over the internet and AWS infrastructure.


## Compact tomato loader, 3 December 2026

The grouped-weight loader creates the network on PyTorch's meta device and assigns the decoded weights directly. It preserves the float32 casts used by the previous loader. This removes random parameter initialization and the extra copy into preallocated tensors. The supported PyTorch minimum is now 2.1.

With 1.75 CPUs and a 3,008 MiB limit in the deployment image, a measured load took 9.963 seconds before and 2.110 seconds after. Inference took 4.012 and 4.058 seconds. Every loaded weight and the sample output matched bit for bit. These are local measurements; Lambda initialization and phone network time remain separate.

The candidate passed all seven crop fixtures, the withheld tomato case, blur and framing checks, and private-route authentication checks. Three focused tests cover mixed stored dtypes, missing weights and invalid shapes. The immutable release and rollback image references are recorded in `scratch/meta-loader-release.json`.

The deployment also sets `VRIKSHA_CPU_THREADS=2` within the same 3,008 MiB allocation. On the local constrained image, two warm tomato requests averaged 6.764 seconds with one thread and 3.972 seconds with two. All crop, framing, blur and access checks passed with two threads.

The deployed A73 test returned tomato bacterial spot with care guidance in a 5.383-second classification response, compared with 7.686 seconds during the same morning's one-thread test. Initial service startup and model preparation still take additional time. Both updates completed through CloudFormation, with the existing endpoint and memory allocation.
