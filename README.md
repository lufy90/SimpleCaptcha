# SimpleCaptcha

Captcha Recognition System - For handling captcha recognition in web projects.

Crawl captcha, label captcha, recognize captcha

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Crawl Captcha Images

```bash
python main.py crawl
```

### 3. Label Images

```bash
python main.py label
```

### 4. Train Model

```bash
python main.py train
```

### 5. Predict Captcha

```bash
# Command line prediction
python predictor.py --model ./models/best_model.pth --image ./data/labeled_images/captcha_0001.png
```

## HTTP Service

After starting the HTTP service, you can perform captcha recognition via RESTful API.

### Start Service

```bash
# Basic startup
python server.py

# Specify port and model
python server.py --model ./models/best_model.pth --port 8080

# Use GPU (if available)
python server.py --device cuda
```

### API Endpoints

- `GET /health` - Health check
- `POST /predict` - Single image prediction (file upload)
- `POST /predict/base64` - Base64 image prediction
- `POST /predict/url` - URL image prediction
- `POST /predict/batch` - Batch image prediction

### Usage Examples

```bash
# Health check
curl http://localhost:5000/health

# Predict single image
curl -X POST http://localhost:5000/predict \
  -F "file=@captcha.png"
```

## Configuration

Edit the `config.yaml` file for configuration:

- `crawler`: Crawler configuration
- `labeler`: Labeling tool configuration
- `trainer`: Training configuration


## Notes

⚠️ **For testing and learning purposes only**

- Ensure compliance with target website's robots.txt and terms of use
- Recommend preparing at least 1000+ labeled samples for training
- Production environments recommend using WSGI servers like Gunicorn for deployment

**If training data comes from screenshot, use screenshot data for prediction, otherwise use download method**

## Help

```bash
# Get help
python main.py -h
python predictor.py -h
python server.py -h
```