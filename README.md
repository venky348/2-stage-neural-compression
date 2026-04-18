# 2-Stage Neural Compression Pipeline

This project implements a two-stage document pipeline as two communicating microservices:

1. `ocr_service`: reads a noisy scanned document image and extracts text with a CNN-only OCR pipeline.
2. `compression_service`: compresses the OCR output with a custom adaptive Huffman encoder and reconstructs it losslessly.

The repository also includes:
- PyTorch training code for the OCR models
- batch evaluation scripts for `TR`, `VA`, and `TE`
- a browser demo UI
- Docker support for running the full stack

## Overview

### Stage 1: OCR microservice

The OCR stack is CNN-centered:
- `DocumentDenoiserCNN`: cleans noisy grayscale document images
- `CRNN`: decodes detected text lines as sequences
- `CharacterClassifierCNN`: kept as a supporting experiment, but the deployed `cnn` path uses the CRNN

OCR flow:
1. decode the uploaded document image
2. normalize the page background and denoise it
3. binarize the page and detect text lines
4. convert each line into a fixed-height sequence image
5. decode the line text with the CRNN

Supported OCR mode:
- `cnn`

### Stage 2: compression microservice

The compression service implements adaptive Huffman coding from scratch:
- dynamic NYT tree updates
- symbol-by-symbol encoding
- lossless decompression
- reported metrics for compression ratio, entropy, and encoding efficiency

## Repository Layout

```text
2-stage-neutral-compression/
├── compression_service/
│   ├── app.py
│   ├── huffman.py
│   ├── utils.py
│   └── Dockerfile
├── ocr_service/
│   ├── app.py
│   ├── cnn_model.py
│   ├── dataset.py
│   ├── line_dataset.py
│   ├── model.py
│   ├── preprocess.py
│   ├── segmentation.py
│   ├── sequence_utils.py
│   ├── train.py
│   ├── utils.py
│   └── Dockerfile
├── shared/
│   ├── image_utils.py
│   ├── metrics.py
│   └── text_utils.py
├── web_ui/
│   ├── static/
│   │   ├── app.js
│   │   └── styles.css
│   ├── templates/
│   │   └── index.html
│   ├── app.py
│   └── Dockerfile
├── bootstrap_reference_text.py
├── create_transcript_template.py
├── demo_pipeline.py
├── docker-compose.yml
├── evaluate_pipeline.py
├── README.md
└── requirements.txt
```

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Quick Start

### Run locally

Terminal 1:

```bash
uvicorn ocr_service.app:app --reload --port 8000
```

Terminal 2:

```bash
uvicorn compression_service.app:app --reload --port 8001
```

Terminal 3:

```bash
uvicorn web_ui.app:app --reload --port 8080
```

Open:
- UI: [http://127.0.0.1:8080](http://127.0.0.1:8080)
- OCR health: [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)
- Compression health: [http://127.0.0.1:8001/health](http://127.0.0.1:8001/health)
- UI health: [http://127.0.0.1:8080/health](http://127.0.0.1:8080/health)

### Run with Docker

```bash
docker compose up --build
```

The UI is available at [http://127.0.0.1:8080](http://127.0.0.1:8080).

## API Usage

### OCR

```bash
curl -X POST "http://127.0.0.1:8000/ocr?decoder=cnn" \
  -F "file=@data/Hackathon Case 2 Data/SimulatedNoisyOffice/simulated_noisy_images_grayscale/FontLre_Noisec_TE.png"
```

### Compress

```bash
curl -X POST "http://127.0.0.1:8001/compress" \
  -H "Content-Type: application/json" \
  -d '{"text":"example text from OCR"}'
```

### Decompress

```bash
curl -X POST "http://127.0.0.1:8001/decompress" \
  -H "Content-Type: application/json" \
  -d '{"encoded":"<base64>","padding":3}'
```

## Training

Train all OCR components:

```bash
python -m ocr_service.train --mode all --epochs 6 --batch-size 32
```

Train only the denoiser:

```bash
python -m ocr_service.train --mode denoiser --epochs 6 --batch-size 8
```

Train the synthetic character classifier:

```bash
python -m ocr_service.train --mode classifier --epochs 6 --batch-size 32 --samples-per-class 120
```

Fine-tune the character classifier on clean document crops:

```bash
python -m ocr_service.train --mode classifier-document --epochs 3 --batch-size 64
```

Train the CNN-only CRNN OCR model:

```bash
python -m ocr_service.train --mode crnn --epochs 10 --batch-size 8
```

Saved model artifacts:
- `models/ocr_cnn.pth`
- `models/character_classifier.pth`
- `models/ocr_crnn.pth`

## Demo

### Browser demo

1. start the OCR, compression, and UI services
2. open [http://127.0.0.1:8080](http://127.0.0.1:8080)
3. upload any image from `SimulatedNoisyOffice`
4. inspect:
   - OCR text
   - compression ratio
   - encoding efficiency
   - recovered text
   - lossless recovery status

### Terminal demo

```bash
python demo_pipeline.py "data/Hackathon Case 2 Data/SimulatedNoisyOffice/simulated_noisy_images_grayscale/FontLre_Noisec_TE.png" --decoder cnn
```

This runs OCR, compression, and decompression and prints whether the round trip is lossless.

### Suggested live demo flow

1. open the browser UI
2. upload one noisy page from `SimulatedNoisyOffice`
3. show the OCR text panel
4. show compression ratio and encoding efficiency
5. show that the recovered text matches the OCR text
6. optionally run `python evaluate_pipeline.py --decoder cnn --split VA`

## Evaluation

Bootstrap approximate reference transcripts from the clean images:

```bash
python bootstrap_reference_text.py
```

Create a validation transcript template:

```bash
python create_transcript_template.py --split VA
```

Evaluate the full simulated dataset:

```bash
python evaluate_pipeline.py --decoder cnn
```

Evaluate only validation:

```bash
python evaluate_pipeline.py --decoder cnn --split VA
```

If `RealNoisyOffice` is stored elsewhere:

```bash
python evaluate_pipeline.py --decoder cnn --real-dir "path/to/RealNoisyOffice/real_noisy_images_grayscale"
```

Generated outputs in `reports/`:
- `evaluation_report.md`
- `simulated_evaluation.json`
- `simulated_evaluation.csv`
- `reference_text_bootstrap.json`

Reported metrics:
- mean CER
- mean character accuracy
- compression ratio
- lossless recovery rate
- OCR latency
- compression latency
- split and noise-profile summaries

Important note:
- `reference_text_bootstrap.json` is pseudo ground truth
- for a judge-facing `95%` validation claim, replace it with manually verified transcripts
- only a fully `verified` reference file can produce `validation_scoring_status=eligible`

## Noise Profile Support

The OCR training pipeline supports:
- Gaussian noise
- salt-and-pepper noise

The denoiser is also trained directly on the provided noisy/clean `SimulatedNoisyOffice` document pairs.

## Suggested Evaluation Protocol

1. use `TR` for training
2. use `VA` for tuning
3. use `TE` for final benchmarking
4. report:
   - character accuracy or CER
   - compression ratio
   - entropy
   - encoding efficiency
   - end-to-end latency

## Hackathon Notes

Useful points for a 3-minute pitch:
- why a two-stage design mirrors real document pipelines
- why CNN cleanup improves OCR on noisy scans
- why adaptive Huffman fits changing text distributions
- evidence of lossless decompression and measurable compression quality

## Known Tradeoffs

- the current CNN-only OCR path is fully neural at inference time, but still trails the earlier hybrid fallback path on page-level accuracy
- final benchmark numbers depend on training time and transcript quality
