<div align="center">

# 🌿 AgroVision

### AI-powered crop disease diagnosis from a single leaf photo

Upload a photo → get the disease, severity, a chemical **and** organic treatment plan, and a downloadable PDF report.

![React](https://img.shields.io/badge/React_19-TypeScript-61DAFB?logo=react&logoColor=white)
![Node.js](https://img.shields.io/badge/Node.js-Express_5-339933?logo=nodedotjs&logoColor=white)
![MongoDB](https://img.shields.io/badge/MongoDB-47A248?logo=mongodb&logoColor=white)
![Python](https://img.shields.io/badge/Python-ONNX_Runtime-3776AB?logo=python&logoColor=white)
![Model](https://img.shields.io/badge/Model-DINOv2_ViT-8A2BE2)
![Tests](https://img.shields.io/badge/tests-55_passing-brightgreen)

</div>

---

## Overview

Crop diseases are usually noticed late, and experts are rarely nearby. **AgroVision** puts a plant-disease specialist in a browser: a farmer photographs a leaf and receives a plain-language diagnosis with severity and an actionable treatment plan.

It covers **38 classes (26 diseases + 12 healthy) across 14 crops**: apple, blueberry, cherry, corn, grape, orange, peach, bell pepper, potato, raspberry, soybean, squash, strawberry and tomato.

### The real challenge: lab photos vs. field photos

Most plant-disease models look excellent on the popular lab dataset (PlantVillage) and then fail on real farm photos. Studies report accuracy dropping to roughly **30–50%** when lab-trained models meet in-the-wild images ([Frontiers in Plant Science, 2026](https://www.frontiersin.org/journals/plant-science/articles/10.3389/fpls.2026.1860665/full)), partly because a model can score ~99% on PlantVillage by reading the *background* alone.

AgroVision is designed around that gap:

- **Foundation-model features** (DINOv2) instead of a network trained only on clean lab images.
- **Real field photos** mixed into training, with **lab-photo caps** to limit shortcut learning.
- **Background replacement**: leaves are cut out and pasted on random backgrounds so the model must learn the leaf, not the scenery.
- **Calibrated confidence + an abstain threshold**: when the model is not sure, the app asks for a better photo instead of guessing.

## Features

| | |
|---|---|
| 🔍 **Diagnosis** | 38 classes, confidence score, top alternatives |
| 📊 **Severity** | Low / Moderate / Severe estimate |
| 💊 **Treatment plan** | Symptoms, causes, chemical + organic treatment, prevention (from a structured knowledge base) |
| 📄 **PDF reports** | One-click download of the full report |
| 🗂️ **History** | Per-user report history with search and pagination |
| 🔐 **Accounts** | Register / login with JWT, bcrypt-hashed passwords |
| 🌗 **UI** | Responsive React interface with drag-and-drop upload, confidence gauge, dark mode |
| 🛡️ **Safe answers** | Asks for a retake instead of showing low-confidence guesses |

<!-- Add screenshots after running the app:
![Home](docs/screenshots/home.png)
![Result](docs/screenshots/result.png)
![History](docs/screenshots/history.png)
-->

## Architecture

```mermaid
flowchart LR
    U[Farmer<br/>browser / phone] --> FE[React + TypeScript<br/>frontend]
    FE -- "photo + JWT" --> API[Node.js / Express API]
    API --> V[Validation<br/>rate limit · multer]
    V --> INF[Inference service]
    INF -- "execFile, 30 s timeout" --> PY[infer.py<br/>ONNX Runtime · CPU]
    PY -- "class + confidence" --> ENG[Report engine]
    ENG --> KB[(Disease<br/>knowledge base)]
    ENG --> PDF[PDF generator]
    ENG --> DB[(MongoDB<br/>or JSON store)]
    API <--> DB
```

**Division of labour:** the model only *names* the disease. Severity, symptoms, causes and treatment come from a structured knowledge base (`backend/knowledge-base/`), so advice stays predictable and reviewable.

## The AI model

```
Leaf photo (224×224)
   └─► DINOv2 ViT-B/14 (frozen, self-supervised, ~86M params)
         └─► 1536 features (CLS token + mean patch token)
               └─► standardize ─► logistic regression (38 classes)
                     └─► temperature scaling ─► confidence threshold ─► ONNX
```

| Decision | Why |
|---|---|
| **Classification, not detection** | The data has one label per photo and no bounding boxes. |
| **Frozen DINOv2 + linear head** | Strong, robust features; very hard to overfit small field data; trains in minutes; runs on a normal CPU. |
| **Lab + field data** | PlantVillage covers all 38 classes; PlantDoc adds real-world photos. |
| **Capped lab photos, pasted backgrounds** | Breaks the "read the background" shortcut. |
| **Field photos weighted 3×, class-balanced** | Field data is scarce but matches real use. |
| **Temperature scaling + threshold** | Confidence reflects real accuracy; low-confidence photos get a retake prompt. |
| **ONNX Runtime** | Small CPU-only runtime, no PyTorch needed to serve the model. |

**Training data:** about 11,000 PlantVillage lab photos (300 per class, capped from ~54,000), about 4,500 leaf-on-random-background images generated from PlantVillage's segmented set, and about 2,600 real field photos from PlantDoc. Field images are split 60/15/25 into train/validation/test, and the field test split is never used for training or tuning.

**Evaluation:** the training notebook reports top-1 accuracy on both a lab test set and the held-out field test set, the share of photos the model answers at its confidence threshold, accuracy on answered photos, and the weakest classes. Lab accuracy is optimistic; the field test is the honest number.

<!-- Add your measured results, e.g.:
| Test set | Top-1 | Answered | Correct when answered |
|---|---|---|---|
| Lab (held-out) | xx.x% | – | – |
| Field (held-out) | xx.x% | xx% | xx.x% |
-->

### Train your own model (free, Kaggle)

1. Open [`ai-pipeline/AgroVision_Train_Best.ipynb`](ai-pipeline/AgroVision_Train_Best.ipynb) in a Kaggle notebook.
2. Add the `plantvillage-dataset` input, turn on **GPU** and **Internet**, then **Run All** (about 30–60 min).
3. Download `best.pt` from the Output tab (it is an ONNX model saved under the filename the backend expects).
4. Place it at `backend/models_weights/best.pt`.

## Tech stack

| Layer | Technology |
|---|---|
| Frontend | React 19, TypeScript, Vite, Tailwind CSS, React Router, Vitest + Testing Library |
| Backend | Node.js, Express 5, JWT, bcrypt, Joi, multer, helmet, express-rate-limit, pdfkit, Jest + Supertest |
| Database | MongoDB (with a JSON-file fallback for zero-setup demos) |
| AI | Python, DINOv2 (Hugging Face), scikit-learn, ONNX, ONNX Runtime |
| DevOps | Docker, Docker Compose, GitHub Actions CI |

## Quick start

**Requirements:** Node.js 20+, Python 3.10+.

```bash
# 1. Model runtime (CPU only)
pip install -r ai-pipeline/requirements-inference.txt

# 2. Put your trained model at backend/models_weights/best.pt
#    (without it the app runs in clearly-labelled demo mode)

# 3. Backend  → http://localhost:5000
cd backend
cp .env.example .env        # Windows: copy by hand, and set PYTHON_BIN=python
npm install
node server.js

# 4. Frontend → http://localhost:5173   (new terminal)
cd frontend
npm install
npm run dev
```

**Single-server mode** (handy for demos): `cd frontend && npm run build`, then run the backend; it serves the built UI at `http://localhost:5000`.

**Docker:** `cd backend && echo "JWT_SECRET=$(openssl rand -hex 32)" > .env && docker compose up --build` starts the API and MongoDB. The provided image is Node-only; to run the real model inside a container, extend it with Python and `onnxruntime`.

## API overview

| Method | Endpoint | Description |
|---|---|---|
| POST | `/api/auth/register` · `/api/auth/login` | Create account / sign in (returns JWT) |
| GET | `/api/auth/me` | Current user |
| POST | `/api/detect` | Upload a photo (JPEG/PNG, ≤ 10 MB) → full report |
| GET | `/api/reports` | History with `search`, `page`, `limit` |
| GET | `/api/reports/:id` · `/api/reports/:id/pdf` | One report / its PDF |
| DELETE | `/api/reports/:id` | Delete a report |
| GET | `/api/health` | Health check |

Full details: [`docs/API.md`](docs/API.md).

## Security

JWT authentication · bcrypt (12 rounds) · helmet security headers · scoped CORS · rate limiting (general, login, detection) · Joi input validation · upload type and size limits · per-user report isolation · production refuses to start with a default JWT secret.

## Testing and CI

```bash
cd backend  && npm test    # 39 tests (Jest + Supertest)
cd frontend && npm test    # 16 tests (Vitest + Testing Library)
```

GitHub Actions runs install, audit, lint, type-check, tests and build on every push.

## Repository structure

```
AgroVision/
├── frontend/      React + TypeScript app (pages, components, context, API client)
├── backend/       Express API, auth, storage, report engine, PDF, knowledge base, tests
├── ai-pipeline/   infer.py (serving), Kaggle training notebook, legacy YOLO scripts
├── docs/          API reference, deployment, troubleshooting, project history
└── .github/       CI workflow
```

## Limitations

- 38 classes / 14 crops; no rice, wheat or cotton yet.
- One disease per photo; there is no multi-lesion detection.
- Severity is an approximate colour-based estimate, not a measurement.
- Accuracy on field photos is lower than on lab photos.
- Advice is general guidance and not a substitute for an agronomist.

## Roadmap

- [ ] Persistent inference service (keep the model loaded between requests)
- [ ] Leaf / not-a-leaf filter
- [ ] Segmentation model for true lesion-area severity
- [ ] Local-crop datasets (rice, wheat, cotton) and farmer-collected field photos
- [ ] Fine-tuning (LoRA) on field data, regional languages, offline mobile app

## Team

Built as a B.Tech CSE (AI) major project at **Parul University, Vadodara**.

| Name |
|---|
| Kevin Patel |
| Himanshu Bhati |
| Manas Patel |

**Mentor:** Dr. Vinod Patidar

## Acknowledgements

[PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset) and [PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset) datasets · [DINOv2](https://github.com/facebookresearch/dinov2) by Meta AI · Check each dataset's licence before any commercial use.

## License

ISC. See [`LICENSE`](LICENSE).
