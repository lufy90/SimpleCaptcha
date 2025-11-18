"""
Captcha Recognition HTTP Service
Provides RESTful API interface for captcha recognition
"""

import os
import io
import time
from pathlib import Path
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
from PIL import Image
import argparse
from predictor import CaptchaPredictor


app = Flask(__name__)
CORS(app)  # Allow cross-origin requests

# Global predictor instance
predictor = None

# Prediction data directory
PREDICT_DATA_DIR = Path(__file__).parent / 'predict_data'


def normalize_image(image):
    """
    Normalize image format to ensure consistency with crawler-saved image format
    
    Args:
        image: PIL Image object
        
    Returns:
        PIL Image object (normalized)
    """
    # If image is RGBA, convert to RGB (PNG may contain transparency)
    if image.mode == 'RGBA':
        # Create white background
        background = Image.new('RGB', image.size, (255, 255, 255))
        background.paste(image, mask=image.split()[3])  # Use alpha channel as mask
        image = background
    elif image.mode not in ('RGB', 'L'):
        # Convert to RGB (if not RGB or grayscale)
        image = image.convert('RGB')
    
    return image


def get_temp_file_path(prefix='temp', suffix='.png'):
    """
    Get temporary file path
    
    Args:
        prefix: Filename prefix
        suffix: File extension
        
    Returns:
        Path object
    """
    # Ensure directory exists
    PREDICT_DATA_DIR.mkdir(parents=True, exist_ok=True)
    
    # Generate unique filename
    timestamp = int(time.time() * 1000000)  # Microsecond timestamp
    filename = f'{prefix}_{os.getpid()}_{timestamp}{suffix}'
    return PREDICT_DATA_DIR / filename


def init_predictor(model_path, device='cpu'):
    """Initialize predictor"""
    global predictor
    try:
        predictor = CaptchaPredictor(
            model_path=model_path,
            char_set="0123456789",  # Automatically read from checkpoint
            device=device
        )
        print(f"✓ Model loaded successfully: {model_path}")
        return True
    except Exception as e:
        print(f"❌ Model loading failed: {e}")
        return False


@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'ok',
        'model_loaded': predictor is not None
    })


@app.route('/predict', methods=['POST'])
def predict():
    """
    Predict single captcha image
    
    Request format:
    - Content-Type: multipart/form-data
    - Parameter: file (image file)
    
    Response format:
    {
        "success": true,
        "result": "4521",
        "message": "Prediction successful"
    }
    """
    if predictor is None:
        return jsonify({
            'success': False,
            'error': 'Model not loaded, please load model first'
        }), 500
    
    try:
        # Check if file exists
        if 'file' not in request.files:
            return jsonify({
                'success': False,
                'error': 'File not found, please use "file" as the file field name'
            }), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({
                'success': False,
                'error': 'Filename is empty'
            }), 400
        
        # Read image
        image_bytes = file.read()
        image = Image.open(io.BytesIO(image_bytes))
        
        # Normalize image format (ensure consistency with crawler-saved format)
        image = normalize_image(image)
        
        # Save temporary file (ensure PNG format, consistent with crawler-saved format)
        temp_path = get_temp_file_path()
        image.save(temp_path, format='PNG')
        print(f"✓ Temporary file saved successfully: {temp_path}")

        try:
            result = predictor.predict(str(temp_path))
            
            return jsonify({
                'success': True,
                'result': result,
                'message': 'Prediction successful'
            })
        finally:
            if temp_path.exists():
                pass
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Prediction failed: {str(e)}'
        }), 500


@app.route('/predict/base64', methods=['POST'])
def predict_base64():
    """
    Predict using base64 encoded image
    
    Request format:
    {
        "image": "data:image/png;base64,iVBORw0KGgoAAAANS..."
    }
    
    Response format:
    {
        "success": true,
        "result": "4521",
        "message": "Prediction successful"
    }
    """
    if predictor is None:
        return jsonify({
            'success': False,
            'error': 'Model not loaded, please load model first'
        }), 500
    
    try:
        data = request.get_json()
        
        if not data or 'image' not in data:
            return jsonify({
                'success': False,
                'error': 'Image data not found, please use "image" field to provide base64 encoded image'
            }), 400
        
        import base64
        
        # Parse base64 image
        image_data = data['image']
        if ',' in image_data:
            # Remove data:image/xxx;base64, prefix
            image_data = image_data.split(',')[1]
        
        image_bytes = base64.b64decode(image_data)
        image = Image.open(io.BytesIO(image_bytes))
        
        # Normalize image format (ensure consistency with crawler-saved format)
        image = normalize_image(image)
        
        # Save temporary file (ensure PNG format, consistent with crawler-saved format)
        temp_path = get_temp_file_path()
        image.save(temp_path, format='PNG')
        print(f"✓ Temporary file saved successfully: {temp_path}")
        
        try:
            result = predictor.predict(str(temp_path))
            
            return jsonify({
                'success': True,
                'result': result,
                'message': 'Prediction successful'
            })
        finally:
            # Clean up temporary file
            if temp_path.exists():
                pass
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Prediction failed: {str(e)}'
        }), 500


@app.route('/predict/batch', methods=['POST'])
def predict_batch():
    """
    Batch predict multiple captcha images
    
    Request format:
    - Content-Type: multipart/form-data
    - Parameter: files[] (multiple image files)
    
    Response format:
    {
        "success": true,
        "results": ["4521", "1234", "5678"],
        "message": "Batch prediction successful"
    }
    """
    if predictor is None:
        return jsonify({
            'success': False,
            'error': 'Model not loaded, please load model first'
        }), 500
    
    try:
        # Check if files exist
        if 'files[]' not in request.files:
            return jsonify({
                'success': False,
                'error': 'Files not found, please use "files[]" as the file field name'
            }), 400
        
        files = request.files.getlist('files[]')
        
        if len(files) == 0:
            return jsonify({
                'success': False,
                'error': 'File list is empty'
            }), 400
        
        results = []
        temp_paths = []
        
        try:
            for file in files:
                if file.filename == '':
                    continue
                
                # Read image
                image_bytes = file.read()
                image = Image.open(io.BytesIO(image_bytes))
                
                # Normalize image format (ensure consistency with crawler-saved format)
                image = normalize_image(image)
                
                # Save temporary file (ensure PNG format, consistent with crawler-saved format)
                temp_path = get_temp_file_path(prefix=f'temp_{len(temp_paths)}')
                image.save(temp_path, format='PNG')
                temp_paths.append(temp_path)
                
                # Predict
                result = predictor.predict(str(temp_path))
                results.append(result)
            
            return jsonify({
                'success': True,
                'results': results,
                'count': len(results),
                'message': f'Batch prediction successful, total {len(results)} images'
            })
        
        finally:
            # Clean up temporary files
            for temp_path in temp_paths:
                if temp_path.exists():
                    pass
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Batch prediction failed: {str(e)}'
        }), 500


@app.route('/predict/url', methods=['POST'])
def predict_url():
    """
    Predict using image URL
    
    Request format:
    {
        "url": "https://example.com/captcha.png"
    }
    
    Response format:
    {
        "success": true,
        "result": "4521",
        "message": "Prediction successful"
    }
    """
    if predictor is None:
        return jsonify({
            'success': False,
            'error': 'Model not loaded, please load model first'
        }), 500
    
    try:
        data = request.get_json()
        
        if not data or 'url' not in data:
            return jsonify({
                'success': False,
                'error': 'URL not found, please use "url" field to provide image URL'
            }), 400
        
        import requests
        
        url = data['url']
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        
        # Read image
        image = Image.open(io.BytesIO(response.content))
        
        # Normalize image format (ensure consistency with crawler-saved format)
        image = normalize_image(image)
        
        # Save temporary file (ensure PNG format, consistent with crawler-saved format)
        temp_path = get_temp_file_path()
        image.save(temp_path, format='PNG')
        
        try:
            result = predictor.predict(str(temp_path))
            
            return jsonify({
                'success': True,
                'result': result,
                'message': 'Prediction successful'
            })
        finally:
            # Clean up temporary file
            if temp_path.exists():
                pass
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Prediction failed: {str(e)}'
        }), 500


@app.errorhandler(404)
def not_found(error):
    """404 error handler"""
    return jsonify({
        'success': False,
        'error': 'Endpoint not found'
    }), 404


@app.errorhandler(500)
def internal_error(error):
    """500 error handler"""
    return jsonify({
        'success': False,
        'error': 'Internal server error'
    }), 500


def main():
    """Main function"""
    parser = argparse.ArgumentParser(description='Captcha Recognition HTTP Service')
    parser.add_argument('--model', type=str, 
                       default='./models/best_model.pth',
                       help='Model file path')
    parser.add_argument('--host', type=str, default='0.0.0.0',
                       help='Server address (default: 0.0.0.0)')
    parser.add_argument('--port', type=int, default=5000,
                       help='Server port (default: 5000)')
    parser.add_argument('--device', type=str, default='cpu',
                       choices=['cpu', 'cuda'],
                       help='Device type (default: cpu)')
    parser.add_argument('--debug', action='store_true',
                       help='Enable debug mode')
    
    args = parser.parse_args()
    
    # Check model file
    model_path = Path(args.model)
    if not model_path.exists():
        print(f"❌ Model file not found: {model_path}")
        print("Please train the model first or specify the correct model path")
        return
    
    # Initialize prediction data directory
    PREDICT_DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"✓ Prediction data directory: {PREDICT_DATA_DIR}")
    
    # Initialize predictor
    print("Loading model...")
    if not init_predictor(str(model_path), device=args.device):
        print("❌ Model loading failed, service cannot start")
        return
    
    print("=" * 60)
    print("Captcha Recognition HTTP Service")
    print("=" * 60)
    print(f"Model path: {model_path}")
    print(f"Device: {args.device}")
    print(f"Service address: http://{args.host}:{args.port}")
    print(f"Prediction data directory: {PREDICT_DATA_DIR}")
    print("-" * 60)
    print("Available endpoints:")
    print("  GET  /health              - Health check")
    print("  POST /predict             - Single image prediction (multipart/form-data)")
    print("  POST /predict/base64      - Base64 image prediction (JSON)")
    print("  POST /predict/url         - URL image prediction (JSON)")
    print("  POST /predict/batch       - Batch image prediction (multipart/form-data)")
    print("=" * 60)
    
    # Start service
    app.run(
        host=args.host,
        port=args.port,
        debug=args.debug,
        threaded=True
    )


if __name__ == "__main__":
    main()
else:
    # for running with gunicorn
    # gunicorn -w 4 -b 0.0.0.0:5000 server:app --access-logfile gunicorn.log --error-logfile gunicorn.log -D
    init_predictor("./models/best_model.pth", device="cpu")