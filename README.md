# MedScan AI

Research prototype for storing and reviewing chest X-ray uploads. Older brain MRI records remain viewable, but new MRI uploads are rejected. This software is not a medical device and does not provide a diagnosis.

## Run locally

Use Python 3.10. Create and activate a virtual environment, then install dependencies:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:SECRET_KEY = "replace-with-a-random-secret"
waitress-serve --listen=0.0.0.0:5001 wsgi:app
```

Open http://127.0.0.1:5001. Configure database, model paths, calibration files, upload folder, and `COLOUR_SPREAD_THRESHOLD` with environment variables. JPEG/PNG scan type confirmation cannot verify the contents of grayscale images.

The separate experimental pneumonia page is enabled only when both `models/pneumonia_resnet50.keras` and `models/pneumonia_metrics.json` are present. The Keras model must return one sigmoid probability. The metrics JSON must have this shape, with sensitivity and specificity stored as fractions from 0 to 1:

```json
{
  "threshold": 0.5,
  "adult": {"sensitivity": 0.8, "specificity": 0.9},
  "child": {"sensitivity": 0.85, "specificity": 0.88}
}
```

The experimental result is decision support only; false alarms and missed cases are possible. The app does not generate or estimate these metrics. They must come from evaluation of the actual saved model.

The failed-login limiter keeps counters in the app process memory. Its counters reset when the app restarts and are not shared between multiple server processes. For multi-process deployments, place a shared rate-limit store in front of the app or configure a shared backend before relying on a global account lockout policy.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

## Train the chest X-ray model

Prepare the agreed dataset layout and run:

```powershell
python -m training.train_cxr --help
```

Training requires the dataset and TensorFlow 2.12.1 on Python 3.10. No model, calibration, or metrics are included. Metrics and calibration are pending until a real held-out training run produces them. Set `METRICS_PATH` to the metrics JSON path for the admin page.

To compare preprocessing on a real stored image:

```powershell
python -m training.compare_preprocessing path\to\image.png instance\preprocessing-comparison
```

The comparison writes four image variants and does not claim model performance.

## Docker

```sh
docker build -t medscan-ai .
docker run --rm -p 5001:5001 -e SECRET_KEY=replace-me medscan-ai
```
