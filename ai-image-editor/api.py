"""
REST API for AI Image Editor
Use this for testing with Postman or curl
Run with: python api.py
"""

from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import cv2
import numpy as np
from PIL import Image,UnidentifiedImageError
import io
import base64
import traceback
from ai_image_editor import AiImageEditor
from advanced_features import AdvancedAIFeatures

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# Initialize editor and AI features
editor = AiImageEditor()
ai_features = AdvancedAIFeatures()

def encode_image(image_array):
    """Convert numpy array to base64 string"""
    # Convert RGB to BGR for OpenCV
    if len(image_array.shape) == 3:
        image_bgr = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)
    else:
        image_bgr = image_array
    
    # Encode to PNG
    success, buffer = cv2.imencode('.png', image_bgr)
    if not success:
        return None
    
    buffer = buffer.tobytes()
    # Convert to base64
    img_base64 = base64.b64encode(buffer).decode('utf-8')
    return img_base64

def decode_image(base64_string):
    """Convert base64 string to numpy array"""
    try:
        # Remove data URL prefix if present
        if 'base64,' in base64_string:
            base64_string = base64_string.split('base64,')[1]
        
        # Decode base64
        img_data = base64.b64decode(base64_string)
        
        # Convert to numpy array
        nparr = np.frombuffer(img_data, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        # Convert BGR to RGB
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img_rgb
    except Exception as e:
        print(f"Error decoding image: {e}")
        return None

@app.route('/')
def home():
    """API Home"""
    return jsonify({
        'message': 'AI Image Editor API',
        'version': '1.0',
        'endpoints': {
            'POST /upload': 'Upload an image',
            'GET /filters': 'Get list of available filters',
            'POST /apply_filter': 'Apply a filter to uploaded image',
            'POST /apply_artistic': 'Apply artistic filter',
            'POST /enhance': 'Apply enhancement',
            'POST /ai_feature': 'Apply AI feature',
            'POST /transform': 'Apply transformation',
            'POST /adjust_color': 'Adjust colors',
            'GET /download': 'Download processed image',
            'POST /undo': 'Undo last operation',
            'POST /reset': 'Reset to original',
            'GET /health': 'Check API health'
        }
    })

@app.route('/health')
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'editor_ready': editor.current_image is not None,
        'ai_features_ready': True
    })

@app.route('/upload', methods=['POST'])
def upload_image():
    """Upload an image"""
    try:
        # Safe JSON access – never crashes even on multipart/form-data requests
        json_data = request.get_json(silent=True) or {}

        # Check for null pointer references
        if 'image' not in request.files and 'image_base64' not in json_data:
            return jsonify({'error': 'No image provided'}), 400
        
        # Handle file upload
        if 'image' in request.files:
            file = request.files['image']
            # file exists but user selected no file → empty filename
            if not file.filename:
                return jsonify({'error': 'No file provided'}), 400
            
            try:
                img = Image.open(file.stream).convert('RGB')
            except Exception:
                return jsonify({'error': 'Invalid image data'}), 400
                
            img_array = np.array(img)
            
        # Handle base64 upload
        else:
            base64_str = json_data.get('image_base64')
            if base64_str is None:
                return jsonify({'error': 'No image data provided'}), 400
                
            img_array = decode_image(base64_str)
            if img_array is None:
                return jsonify({'error': 'Invalid image data'}), 400
        
        # Store in editor
        editor.current_image = img_array
        editor.history = [img_array.copy()]
        
        return jsonify({
            'message': 'Image uploaded successfully',
            'shape': img_array.shape,
            'size': f"{img_array.shape[1]}x{img_array.shape[0]}"
        })
    
    except Exception as e:
        # Handle unhandled exceptions
        return jsonify({'error': str(e), 'traceback': traceback.format_exc()}), 500
    
@app.route('/filters', methods=['GET'])
def get_filters():
    """Get list of available filters"""
    return jsonify({
        'basic_filters': [
            {'name': 'gaussian_blur', 'params': {'kernel_size': 'int (3-31, odd)'}},
            {'name': 'sharpen', 'params': {}},
            {'name': 'edge_canny', 'params': {}},
            {'name': 'edge_sobel', 'params': {}},
            {'name': 'denoise', 'params': {'strength': 'int (5-20)'}}
        ],
        'artistic_filters': [
            {'name': 'cartoon', 'params': {}},
            {'name': 'pencil_sketch', 'params': {}},
            {'name': 'sepia', 'params': {}},
            {'name': 'mosaic', 'params': {}},
            {'name': 'impressionist', 'params': {}},
            {'name': 'abstract', 'params': {}}
        ],
        'enhancements': [
            {'name': 'clahe', 'params': {'clip_limit': 'float (1.0-5.0)'}},
            {'name': 'brightness_contrast', 'params': {'brightness': 'int (-100 to 100)', 'contrast': 'int (-100 to 100)'}},
            {'name': 'hdr', 'params': {}},
            {'name': 'restore', 'params': {}},
            {'name': 'beauty', 'params': {'intensity': 'float (0.0-1.0)'}}
        ],
        'ai_features': [
            {'name': 'background_removal', 'params': {}},
            {'name': 'face_detection', 'params': {}},
            {'name': 'face_enhancement', 'params': {}},
            {'name': 'segmentation', 'params': {'k': 'int (2-10)'}},
            {'name': 'super_resolution', 'params': {'scale': 'int (2, 3, 4)'}}
        ],
        'transformations': [
            {'name': 'rotate', 'params': {'angle': 'float (-180 to 180)'}},
            {'name': 'flip', 'params': {'direction': 'str (horizontal/vertical)'}},
            {'name': 'resize', 'params': {'width': 'int', 'height': 'int'}}
        ],
        'color_adjustments': [
            {'name': 'saturation', 'params': {'value': 'float (0.0-2.0)'}},
            {'name': 'hue', 'params': {'shift': 'int (-180 to 180)'}}
        ]
    })

@app.route('/apply_filter', methods=['POST'])
def apply_filter():
    """Apply basic filter"""
    try:
        if editor.current_image is None:
            return jsonify({'error': 'No image uploaded'}), 400
        
        # ← THIS IS THE ONLY LINE YOU NEED TO CHANGE
        data = request.get_json(silent=True) or {}     # ← never None, never crashes
        
        filter_name = data.get('filter')
        params = data.get('params', {})
        
        if not filter_name:                            # extra safety – reject empty filter name
            return jsonify({'error': 'Missing filter name'}), 400
        
        result = None
        
        if filter_name == 'gaussian_blur':
            kernel_size = params.get('kernel_size', 15)
            result = editor.apply_gaussian_blur(kernel_size)
        
        elif filter_name == 'sharpen':
            result = editor.apply_sharpen()
        
        elif filter_name == 'edge_canny':
            result = editor.apply_edge_detection('canny')
        
        elif filter_name == 'edge_sobel':
            result = editor.apply_edge_detection('sobel')
        
        elif filter_name == 'denoise':
            strength = params.get('strength', 10)
            result = editor.denoise_image(strength)
        
        else:
            return jsonify({'error': f'Unknown filter: {filter_name}'}), 400
        
        if result is not None:
            img_base64 = encode_image(result)
            return jsonify({
                'message': f'Filter {filter_name} applied',
                'image': img_base64
            })
        else:
            return jsonify({'error': 'Filter failed'}), 500
    
    except Exception as e:
        return jsonify({'error': str(e), 'traceback': traceback.format_exc()}), 500

@app.route('/apply_artistic', methods=['POST'])
def apply_artistic():
    """Apply artistic filter"""
    try:
        if editor.current_image is None:
            return jsonify({'error': 'No image uploaded'}), 400
        
        # ← ONLY CHANGE NEEDED TO FIX THE ".get" ERROR
        data = request.get_json(silent=True) or {}
        
        filter_name = data.get('filter')
        
        # extra safety – client forgot to send "filter" field
        if not filter_name:
            return jsonify({'error': 'Missing filter name'}), 400
            
        if filter_name in ['cartoon', 'pencil_sketch', 'sepia']:
            result = editor.apply_artistic_filter(filter_name)
        elif filter_name in ['mosaic', 'impressionist', 'abstract']:
            # these are the heavy AI ones – they get the current image directly
            result = ai_features.apply_style_transfer(editor.current_image, filter_name)
        else:
            return jsonify({'error': f'Unknown artistic filter: {filter_name}'}), 400
        
        if result is not None:
            editor.current_image = result
            editor.history.append(result.copy())          # keeps undo history
            img_base64 = encode_image(result)
            return jsonify({
                'message': f'Artistic filter {filter_name} applied',
                'image': img_base64
            })
        else:
            return jsonify({'error': 'Filter failed'}), 500
    
    except Exception as e:
        return jsonify({'error': str(e), 'traceback': traceback.format_exc()}), 500

@app.route('/enhance', methods=['POST'])
def enhance():
    """Apply enhancement"""
    try:
        if editor.current_image is None:
            return jsonify({'error': 'No image uploaded'}), 400
        
        # Safe JSON access – never None, never raises AttributeError
        data = request.get_json(silent=True) or {}
        
        enhancement = data.get('enhancement')
        params = data.get('params', {})
        
        # Safety: client forgot to send the enhancement name
        if not enhancement:
            return jsonify({'error': 'Missing enhancement name'}), 400
        
        result = None
        
        if enhancement == 'clahe':
            clip_limit = float(params.get('clip_limit', 2.0))   # ← fixed syntax + safe float
            result = editor.enhance_contrast(clip_limit)       # ← correct call
        
        elif enhancement == 'brightness_contrast':
            brightness = float(params.get('brightness', 0.0))
            contrast = float(params.get('contrast', 0))
            result = editor.adjust_brightness_contrast(brightness, contrast)
        
        elif enhancement == 'hdr':
            result = ai_features.create_hdr_effect(editor.current_image)
        
        elif enhancement == 'restore':
            result = ai_features.restore_old_photo(editor.current_image)
        
        elif enhancement == 'beauty':
            intensity = float(params.get('intensity', 0.5))
            result = ai_features.apply_beauty_filter(editor.current_image, intensity)
        
        else:
            return jsonify({'error': f'Unknown enhancement: {enhancement}'}), 400
        
        if result is not None:
            editor.current_image = result
            editor.history.append(result.copy())
            img_base64 = encode_image(result)
            return jsonify({
                'message': f'Enhancement "{enhancement}" applied successfully',
                'image': img_base64
            })
        else:
            return jsonify({'error': 'Enhancement failed (no result returned)'}), 500
    
    except Exception as e:
        return jsonify({
            'error': str(e),
            'traceback': traceback.format_exc()
        }), 500

@app.route('/ai_feature', methods=['POST'])   # or whatever route you use
def ai_feature():
    """Apply AI feature"""
    try:
        if editor.current_image is None:
            return jsonify({'error': 'No image uploaded'}), 400
        
        # ← SAFE JSON ACCESS – fixes the ".get" AttributeError forever
        data = request.get_json(silent=True) or {}
        
        feature = data.get('feature')
        params = data.get('params', {})
        
        # Safety: missing feature name
        if not feature:
            return jsonify({'error': 'Missing AI feature name'}), 400
        
        # ------------------------------------------------------------------
        # 1. Background removal (non-destructive – only returns new image)
        # ------------------------------------------------------------------
        if feature == 'background_removal':
            result = editor.remove_background()
            if result is None:
                return jsonify({'error': 'Background removal failed'}), 500
            img_base64 = encode_image(result)
            return jsonify({
                'message': 'Background removed',
                'image': img_base64
            })
        
        # ------------------------------------------------------------------
        # 2. Face detection (draws boxes on a copy – preview only)
        # ------------------------------------------------------------------
        elif feature == 'face_detection':
            faces = ai_features.detect_faces(editor.current_image)
            result = editor.current_image.copy()
            for (x, y, w, h) in faces:
                cv2.rectangle(result, (x, y), (x + w, y + h), (255, 0, 0), 3)
            
            img_base64 = encode_image(result)
            return jsonify({
                'message': f'Detected {len(faces)} face(s)',
                'faces': [{'x': int(x), 'y': int(y), 'w': int(w), 'h': int(h)} for x, y, w, h in faces],
                'image': img_base64
            })
        
        # ------------------------------------------------------------------
        # 3. Segmentation (preview only)
        # ------------------------------------------------------------------
        elif feature == 'segmentation':
            k = int(params.get('k', 5))          # safe int conversion
            if k < 2:
                k = 2
            if k > 20:
                k = 20                           # reasonable bounds
            result = editor.segment_image(k)
            if result is None:
                return jsonify({'error': 'Segmentation failed'}), 500
            img_base64 = encode_image(result)
            return jsonify({
                'message': f'Image segmented into {k} regions',
                'image': img_base64
            })
        
        # ------------------------------------------------------------------
        # 4. Super-resolution (destructive – updates current image + history)
        # ------------------------------------------------------------------
        elif feature == 'super_resolution':
            scale = int(params.get('scale', 2))  # safe int conversion
            if scale not in (2, 4):
                scale = 2                        # limit to supported scales
            result = ai_features.upscale_image(editor.current_image, scale)
            if result is None:
                return jsonify({'error': 'Upscaling failed'}), 500
            
            editor.current_image = result
            editor.history.append(result.copy())
            img_base64 = encode_image(result)
            return jsonify({
                'message': f'Image upscaled by {scale}x',
                'new_size': f"{result.shape[1]}x{result.shape[0]}",
                'image': img_base64
            })
        
        # ------------------------------------------------------------------
        # Unknown feature
        # ------------------------------------------------------------------
        else:
            return jsonify({'error': f'Unknown AI feature: {feature}'}), 400
    
    except Exception as e:
        return jsonify({
            'error': str(e),
            'traceback': traceback.format_exc()
        }), 500

@app.route('/transform', methods=['POST'])
def transform():
    """Apply transformation (preview only – does not commit to history)"""
    try:
        if editor.current_image is None:
            return jsonify({'error': 'No image uploaded'}), 400
        
        # ← SAFE JSON ACCESS – eliminates the ".get" AttributeError forever
        data = request.get_json(silent=True) or {}
        
        transform_type = data.get('transform')
        params = data.get('params', {})
        
        # Safety: missing transform type
        if not transform_type:
            return jsonify({'error': 'Missing transform type'}), 400
        
        result = None
        
        if transform_type == 'rotate':
            angle = float(params.get('angle', 0))           # degrees, e.g. -360 to +360
            result = editor.rotate_image(angle)
        
        elif transform_type == 'flip':
            direction = params.get('direction', 'horizontal')
            if direction not in ['horizontal', 'vertical']:
                direction = 'horizontal'                    # default if invalid
            result = editor.flip_image(direction)
        
        elif transform_type == 'resize':
            width = params.get('width')
            height = params.get('height')
            if width is None or height is None:
                return jsonify({'error': 'Width and height required for resize'}), 400
            try:
                width = int(width)
                height = int(height)
                if width <= 0 or height <= 0:
                    raise ValueError("Invalid dimensions")
                result = editor.resize_image(width, height)
            except (ValueError, TypeError):
                return jsonify({'error': 'Width and height must be positive integers'}), 400
        
        else:
            return jsonify({'error': f'Unknown transformation: {transform_type}'}), 400
        
        if result is not None:
            img_base64 = encode_image(result)
            return jsonify({
                'message': f'Transformation "{transform_type}" applied (preview)',
                'image': img_base64
            })
        else:
            return jsonify({'error': 'Transformation failed (no result returned)'}), 500
    
    except Exception as e:
        return jsonify({
            'error': str(e),
            'traceback': traceback.format_exc()
        }), 500        
@app.route('/adjust_color', methods=['POST'])
def adjust_color():
    """Adjust colors (preview only – does not commit to history)"""
    try:
        if editor.current_image is None:
            return jsonify({'error': 'No image uploaded'}), 400
        
        # ← SAFE JSON ACCESS – eliminates the ".get" AttributeError forever
        data = request.get_json(silent=True) or {}
        
        adjustment = data.get('adjustment')
        params = data.get('params', {})
        
        # Safety: missing adjustment name
        if not adjustment:
            return jsonify({'error': 'Missing adjustment type'}), 400
        
        result = None
        
        if adjustment == 'saturation':
            value = float(params.get('value', 1.0))          # multiplier, e.g. 0.0–2.0
            result = editor.adjust_saturation(value)
        
        elif adjustment == 'hue':
            shift = float(params.get('shift', 0.0))         # degrees, usually -180 to +180
            result = editor.adjust_hue(shift)
        
        else:
            return jsonify({'error': f'Unknown adjustment: {adjustment}'}), 400
        
        if result is not None:
            img_base64 = encode_image(result)
            return jsonify({
                'message': f'Color adjustment "{adjustment}" applied (preview)',
                'image': img_base64
            })
        else:
            return jsonify({'error': 'Adjustment failed (no result returned)'}), 500
    
    except Exception as e:
        return jsonify({
            'error': str(e),
            'traceback': traceback.format_exc()
        }), 500


@app.route('/undo', methods=['POST'])
def undo():
    """Undo last operation"""
    try:
        if editor.current_image is None:
            return jsonify({'error': 'No image uploaded'}), 400
            
        if editor.undo():                                           # assumes undo() returns True/False on success
            img_base64 = encode_image(editor.current_image)
            return jsonify({
                'message': 'Undo successful',
                'image': img_base64
            })
        else:
            return jsonify({'error': 'Nothing to undo'}), 400
    
    except Exception as e:
        return jsonify({
            'error': str(e),
            'traceback': traceback.format_exc()
        }), 500

@app.route('/reset', methods=['POST'])
def reset():
    """Reset to original image"""
    try:
        if len(editor.history) > 0:
            editor.current_image = editor.history[0].copy()
            editor.history = [editor.history[0].copy()]
            img_base64 = encode_image(editor.current_image)
            return jsonify({
                'message': 'Reset to original',
                'image': img_base64
            })
        else:
            return jsonify({'error': 'No image to reset'}), 400
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/download', methods=['GET'])
def download():
    """Download current image as PNG"""
    try:
        if editor.current_image is None:
            return jsonify({'error': 'No image to download'}), 400
        
        # Ensure it's a NumPy array with uint8 dtype (handles PIL or other types safely)
        try:
            img_rgb = np.asarray(editor.current_image, dtype=np.uint8)
        except (AttributeError, TypeError) as e:
            return jsonify({'error': f'Invalid image format: {str(e)}'}), 400
        
        # Ensure it's RGB (3 channels); convert if needed
        if len(img_rgb.shape) != 3 or img_rgb.shape[2] != 3:
            return jsonify({'error': 'Image must be RGB (3 channels)'}), 400
        
        # Convert to BGR for OpenCV encoding
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        
        # Encode to PNG buffer (returns (bool, np.ndarray of uint8))
        success, buffer = cv2.imencode('.png', img_bgr)
        
        if not success:
            return jsonify({'error': 'Failed to encode image'}), 500
        
        # Convert NumPy buffer to bytes (fixes BytesIO type error)
        buffer_bytes = buffer.tobytes()
        
        return send_file(
            io.BytesIO(buffer_bytes),
            mimetype='image/png',
            as_attachment=True,
            download_name='processed_image.png'
        )
    
    except Exception as e:
        return jsonify({
            'error': str(e),
            'traceback': traceback.format_exc()
        }), 500
if __name__ == '__main__':
    print("="*70)
    print("AI IMAGE EDITOR - REST API")
    print("="*70)
    print("\nAPI is running on: http://localhost:5000")
    print("\nAvailable endpoints:")
    print("  POST /upload           - Upload an image")
    print("  GET  /filters          - Get list of filters")
    print("  POST /apply_filter     - Apply filter")
    print("  POST /apply_artistic   - Apply artistic filter")
    print("  POST /enhance          - Apply enhancement")
    print("  POST /ai_feature       - Apply AI feature")
    print("  POST /transform        - Apply transformation")
    print("  POST /adjust_color     - Adjust colors")
    print("  GET  /download         - Download image")
    print("  POST /undo             - Undo operation")
    print("  POST /reset            - Reset to original")
    print("  GET  /health           - Health check")
    print("\nTest with Postman or curl")
    print("="*70)
    
    app.run(debug=True, host='0.0.0.0', port=5000)