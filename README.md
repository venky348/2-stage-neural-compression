# 2-Stage Neural Compression Pipeline

This repository implements a two-stage document pipeline as two communicating microservices:

1. `ocr_service`: cleans a noisy scanned document with a CNN and extracts text with a CNN-only OCR path.
2. `compression_service`: compresses the OCR output with a custom adaptive Huffman encoder and losslessly reconstructs the original text.

The project is designed for the hackathon case and includes:

- FastAPI microservices for OCR and compression
- A PyTorch CNN denoiser trained on `SimulatedNoisyOffice`
- A CNN-only OCR stack with a CRNN sequence recognizer for line-level text decoding
- Custom adaptive Huffman compression and decompression
- Compression metrics: ratio, entropy, and encoding efficiency
- Docker support, browser demo UI, and an end-to-end demo script

## Architecture

### Stage 1: OCR microservice

The OCR service uses a CNN-only stack:

- `DocumentDenoiserCNN`: an image-to-image CNN that maps noisy grayscale document crops to cleaner grayscale reconstructions
- `CRNN`: a convolutional recurrent sequence model trained on line crops extracted from the document corpus
- `CharacterClassifierCNN`: retained as a supporting experiment/training artifact, but the deployed OCR endpoint uses the CRNN path for `cnn` inference

Inference flow:

1. Decode the uploaded noisy document image
2. Normalize the page background and denoise with the CNN
3. Binarize the page and detect text lines
4. Convert each detected line into a fixed-height sequence image
5. Decode line text with the CRNN and return the reconstructed page text

Supported decoder mode on `/ocr`:

- `cnn`: CNN-only denoising plus CRNN line recognition

### Stage 2: compression microservice

The compression service implements adaptive Huffman coding from scratch:

- dynamic tree with NYT node handling
- symbol-by-symbol updates
- lossless decompression
- base64 transport format for API responses

Reported metrics:

- compression ratio
- source entropy
- encoding efficiency

## Repository layout

- [ocr_service/app.py](/Users/venkateshtalasila/My Files/GitHub Repositories/2-stage-neutral-compression/ocr_service/app.py)
- [ocr_service/train.py](/Users/venkateshtalasila/My Files/GitHub Repositories/2-stage-neutral-compression/ocr_service/train.py)
- [ocr_service/cnn_model.py](/Users/venkateshtalasila/My Files/GitHub Repositories/2-stage-neutral-compression/ocr_service/cnn_model.py)
- [ocr_service/model.py](/Users/venkateshtalasila/My Files/GitHub Repositories/2-stage-neutral-compression/ocr_service/model.py)
- [ocr_service/line_dataset.py](/Users/venkateshtalasila/My Files/GitHub Repositories/2-stage-neutral-compression/ocr_service/line_dataset.py)
- [ocr_service/sequence_utils.py](/Users/venkateshtalasila/My Files/GitHub Repositories/2-stage-neutral-compression/ocr_service/sequence_utils.py)
- [compression_service/app.py](/Users/venkateshtalasila/My Files/GitHub Repositories/2-stage-neutral-compression/compression_service/app.py)
- [compression_service/huffman.py](/Users/venkateshtalasila/My Files/GitHub Repositories/2-stage-neutral-compression/compression_service/huffman.py)
- [demo_pipeline.py](/Users/venkateshtalasila/My Files/GitHub Repositories/2-stage-neutral-compression/demo_pipeline.py)
- [web_ui/app.py](/Users/venkateshtalasila/My Files/GitHub Repositories/2-stage-neutral-compression/web_ui/app.py)

## Setup

### Local environment

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Train the models

Train both models:

```bash
python -m ocr_service.train --mode all --epochs 6 --batch-size 32
```

Train only the denoiser:

```bash
python -m ocr_service.train --mode denoiser --epochs 6 --batch-size 8
```

Train only the character classifier:

```bash
python -m ocr_service.train --mode classifier --epochs 6 --batch-size 32 --samples-per-class 120
```

Fine-tune the classifier on character crops extracted from the clean corpus pages:

```bash
python -m ocr_service.train --mode classifier-document --epochs 3 --batch-size 64
```

Train the CNN-only CRNN OCR model:

```bash
python -m ocr_service.train --mode crnn --epochs 10 --batch-size 8
```

Artifacts are saved to `models/`:

- `models/ocr_cnn.pth`
- `models/character_classifier.pth`
- `models/ocr_crnn.pth`

## Run the microservices

### Option 1: local

Terminal 1:

```bash
uvicorn ocr_service.app:app --reload --port 8000
```

Terminal 2:

```bash
uvicorn compression_service.app:app --reload --port 8001
```

Health checks:

- OCR: [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)
- Compression: [http://127.0.0.1:8001/health](http://127.0.0.1:8001/health)

### Option 2: Docker Compose

```bash
docker compose up --build
```

### Option 3: Browser demo UI

Terminal 3:

```bash
uvicorn web_ui.app:app --reload --port 8080
```

Then open [http://127.0.0.1:8080](http://127.0.0.1:8080) to upload a noisy document image and run the full OCR plus compression flow in the browser.

With Docker Compose, the UI is included automatically and is available at [http://127.0.0.1:8080](http://127.0.0.1:8080).

UI health check:

- UI: [http://127.0.0.1:8080/health](http://127.0.0.1:8080/health)

## API usage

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

## End-to-end demo

Run the full flow:

```bash
python demo_pipeline.py "data/Hackathon Case 2 Data/SimulatedNoisyOffice/simulated_noisy_images_grayscale/FontLre_Noisec_TE.png" --decoder cnn
```

This sends the image to the OCR service, compresses the returned text, decompresses it, and prints whether the round trip was lossless.

If you want a live demo for judges instead of terminal output, use the browser UI:

1. start the OCR and compression services
2. start `web_ui`
3. open [http://127.0.0.1:8080](http://127.0.0.1:8080)
4. upload any document image from `SimulatedNoisyOffice`

## Demo script

Suggested live technical demo sequence:

1. Open the browser UI at [http://127.0.0.1:8080](http://127.0.0.1:8080)
2. Upload one noisy page from `SimulatedNoisyOffice`
3. Show the OCR text panel updating from the CNN-only OCR service
4. Show the compression metrics panel, especially compression ratio and encoding efficiency
5. Point out that the recovered text matches the OCR text and that `lossless` remains true
6. If needed, switch to the terminal and run `python evaluate_pipeline.py --decoder cnn --split VA` to show batch evaluation support

## Full dataset evaluation

The prompt expects more than a single-image demo. This repo now includes a batch evaluator for the full dataset workflow:

1. Bootstrap approximate reference transcripts from the clean images:

```bash
python bootstrap_reference_text.py
```

Create an editable transcript template, starting with validation only:

```bash
python create_transcript_template.py --split VA
```

2. Evaluate the whole simulated dataset:

```bash
python evaluate_pipeline.py --decoder cnn
```

3. Evaluate just the validation split:

```bash
python evaluate_pipeline.py --decoder cnn --split VA
```

If `RealNoisyOffice` is stored in a different location, point the evaluator at it explicitly:

```bash
python evaluate_pipeline.py --decoder cnn --real-dir "path/to/RealNoisyOffice/real_noisy_images_grayscale"
```

Generated outputs go to `reports/`:

- `evaluation_report.md`
- `simulated_evaluation.json`
- `simulated_evaluation.csv`
- `reference_text_bootstrap.json`

What the evaluator reports:

- Stage 1 OCR mean CER
- Stage 1 mean character accuracy
- Stage 2 compression ratio
- Stage 2 lossless recovery rate
- OCR latency
- compression latency
- summary by split and by noise profile

Important caveat:

- If you use `reference_text_bootstrap.json` generated from Tesseract on the clean images, the metrics are approximate.
- For a judge-facing claim that Stage 1 clears the 95% threshold, replace the bootstrap file with manually corrected transcripts and rerun the evaluation.
- The easiest workflow is to edit a split-specific file such as `reports/manual_reference_template_va.json`, set reviewed entries to `"status": "verified"`, then pass that file to the evaluator with `--reference-file`.
- The evaluator now prints `reference_status_counts`; only a fully `verified` reference file can produce `validation_scoring_status=eligible`.

## Noise profile support

The OCR stack supports both required/optional noise types in the training pipeline:

- Gaussian noise via synthetic classifier augmentation
- salt-and-pepper noise via synthetic classifier augmentation

The denoiser is trained directly on the provided `SimulatedNoisyOffice` noisy/clean pairs, which include multiple real document degradations.

## Suggested evaluation protocol

1. Use `TR` images for training
2. Use `VA` images to tune decoder mode and segmentation thresholds
3. Use `TE` images for the final benchmark
4. Report:
   - character accuracy or CER
   - compression ratio
   - entropy
   - encoding efficiency
   - end-to-end latency

## Hackathon presentation notes

Useful points for a 3-minute demo:

- why a two-stage design mirrors modern media/document pipelines
- why CNN cleanup before OCR improves robustness on noisy scans
- why adaptive Huffman is a good fit for text streams with changing local statistics
- evidence of lossless decompression and reported compression metrics

## Known tradeoffs

- The current CNN-only OCR path satisfies the “no Tesseract in service inference” constraint, but its page-level accuracy is lower than the previous hybrid fallback path and may need a larger architecture upgrade to recover that gap.
- The repository includes training code and service code; final benchmark numbers depend on how long the models are trained in your environment.
