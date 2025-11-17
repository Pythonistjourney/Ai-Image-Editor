"""
AI Image Editor - Digital Image Processing Project
Complete Python implementation with ML/AI features
"""

import cv2
import numpy as np
import warnings
from typing import Optional, Tuple, List
import torch
# For oil painting filter (uncomment if needed: import cv2.xphoto)

class AiImageEditor:
    """
    Main class for AI-powered image editing operations
    """
    
    def __init__(self):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"Using device: {self.device}")
        self.current_image = None
        self.history = []
    
    def _check_image_loaded(self):
        """Private helper: Raise error if no image loaded"""
        if self.current_image is None:
            raise ValueError("No image loaded. Call load_image() first.")
    
    def load_image(self, image_path: str) -> np.ndarray:
        """Load image from path"""
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Cannot load image from {image_path}")
        self.current_image = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.history = [self.current_image.copy()]
        return self.current_image
    
    def save_image(self, output_path: str):
        """Save current image"""
        self._check_image_loaded()
        img_bgr = cv2.cvtColor(self.current_image, cv2.COLOR_RGB2BGR)
        cv2.imwrite(output_path, img_bgr)
        print(f"Image saved to {output_path}")
    
    def undo(self):
        """Undo last operation"""
        if len(self.history) > 1:
            self.history.pop()
            self.current_image = self.history[-1].copy()
            return True
        return False
    
    # ==================== Background Removal ====================
    def remove_background(self, image: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Remove background using grabCut algorithm
        For production: Use rembg library or U2-Net model
        """
        if image is None:
            self._check_image_loaded()
            image = self.current_image.copy()  # Use copy to avoid mutating original
        
        # Create mask
        mask = np.zeros(image.shape[:2], np.uint8)
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        
        # Define rectangle around object
        h, w = image.shape[:2]
        rect = (10, 10, w-10, h-10)
        
        # Apply GrabCut
        cv2.grabCut(image, mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)
        
        # Create binary mask
        mask2 = np.where((mask == 2) | (mask == 0), 0, 1).astype('uint8')
        
        # Apply mask
        result = image * mask2[:, :, np.newaxis]
        
        # Make background transparent (white for display)
        result[mask2 == 0] = [255, 255, 255]
        
        self.current_image = result
        self.history.append(result.copy())
        return result
    
    # ==================== Image Filters ====================
    def apply_gaussian_blur(self, kernel_size: int = 15) -> np.ndarray:
        """Apply Gaussian blur with proper error handling"""
        self._check_image_loaded()
        
        # Ensure kernel size is odd
        k = max(1, abs(kernel_size))
        if k % 2 == 0:
            k += 1
            
        img_array = np.asarray(self.current_image)  # Safe conversion
        result = cv2.GaussianBlur(src=img_array, ksize=(k, k), sigmaX=0)
        
        self.current_image = result
        self.history.append(result.copy())
        return result
    
    def apply_sharpen(self) -> np.ndarray:
        """Sharpen image using unsharp masking"""
        self._check_image_loaded()
        kernel = np.array([[-1,-1,-1],
                          [-1, 9,-1],
                          [-1,-1,-1]])
        img_array = np.asarray(self.current_image)  # Safe conversion
        result = cv2.filter2D(img_array, -1, kernel)
        self.current_image = result
        self.history.append(result.copy())
        return result
    
    def apply_edge_detection(self, method: str = 'canny') -> np.ndarray:
        """Apply edge detection"""
        self._check_image_loaded()
        img_array = np.asarray(self.current_image)  # Safe conversion
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        
        if method == 'canny':
            edges = cv2.Canny(gray, 100, 200)
        elif method == 'sobel':
            sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            edges = np.sqrt(sobelx**2 + sobely**2).astype(np.uint8)
        else:
            edges = cv2.Laplacian(gray, cv2.CV_64F)
            edges = np.uint8(np.absolute(edges))
        
        # Convert back to RGB for consistency
        result = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)
        self.current_image = result
        self.history.append(result.copy())
        return result
    
    def apply_artistic_filter(self, filter_type: str = 'cartoon') -> np.ndarray:
        """Apply artistic filters"""
        self._check_image_loaded()
        img_array = np.asarray(self.current_image)  # Safe conversion
        
        if filter_type == 'cartoon':
            # Bilateral filter for smoothing
            color = cv2.bilateralFilter(img_array, 9, 300, 300)
            # Edge detection
            gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
            gray = cv2.medianBlur(gray, 7)
            edges = cv2.adaptiveThreshold(gray, 255, 
                                         cv2.ADAPTIVE_THRESH_MEAN_C,
                                         cv2.THRESH_BINARY, 9, 2)
            edges = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)
            result = cv2.bitwise_and(color, edges)
            
        elif filter_type == 'pencil_sketch':
            gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
            inv_gray = 255 - gray
            blur = cv2.GaussianBlur(inv_gray, (21, 21), 0)
            sketch = cv2.divide(gray, 255 - blur, scale=256)
            result = cv2.cvtColor(sketch, cv2.COLOR_GRAY2RGB)
            
        elif filter_type == 'sepia':
            kernel = np.array([[0.272, 0.534, 0.131],
                              [0.349, 0.686, 0.168],
                              [0.393, 0.769, 0.189]])
            result = cv2.transform(img_array, kernel)
            result = np.clip(result, 0, 255).astype(np.uint8)
            
        else:  # oil painting
            # Note: Requires cv2.xphoto submodule
            result = cv2.xphoto.oilPainting(img_array, 7, 1)
        
        self.current_image = result
        self.history.append(result.copy())
        return result
    
    # ==================== Image Enhancement ====================
    def enhance_contrast(self, clip_limit: float = 2.0) -> np.ndarray:
        """Enhance contrast using CLAHE"""
        self._check_image_loaded()
        img_array = np.asarray(self.current_image)  # Safe conversion
        lab = cv2.cvtColor(img_array, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8,8))
        l = clahe.apply(l)
        
        enhanced = cv2.merge([l, a, b])
        result = cv2.cvtColor(enhanced, cv2.COLOR_LAB2RGB)
        
        self.current_image = result
        self.history.append(result.copy())
        return result
    
    def adjust_brightness_contrast(self, brightness: int = 0, contrast: int = 0) -> np.ndarray:
        """Adjust brightness and contrast"""
        self._check_image_loaded()
        img_array = np.asarray(self.current_image)  # Safe conversion
        result = cv2.convertScaleAbs(img_array, 
                                     alpha=(contrast/100 + 1), 
                                     beta=brightness)
        self.current_image = result
        self.history.append(result.copy())
        return result
    
    def denoise_image(self, strength: int = 10) -> np.ndarray:
        """Remove noise using Non-local Means Denoising"""
        self._check_image_loaded()
        img_array = np.asarray(self.current_image)  # Safe conversion
        result = cv2.fastNlMeansDenoisingColored(cv2.UMat(img_array), None, strength, strength, 7, 21)
        self.current_image = result.get() if hasattr(result, 'get') else result  # Handle UMat
        self.history.append(self.current_image.copy())
        return self.current_image
    
    # ==================== Object Detection & Removal ====================
    def detect_objects(self) -> Tuple[List[dict], np.ndarray]:
        """
        Simple object detection using contours
        For production: Use YOLO or Faster R-CNN
        Returns: (objects list, annotated image)
        """
        self._check_image_loaded()
        img_array = np.asarray(self.current_image)  # Safe conversion
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, 
                                       cv2.CHAIN_APPROX_SIMPLE)
        
        objects = []
        result = img_array.copy()
        
        for i, contour in enumerate(contours):
            if cv2.contourArea(contour) > 500:  # Filter small objects
                x, y, w, h = cv2.boundingRect(contour)
                objects.append({'id': i, 'bbox': (x, y, w, h)})
                cv2.rectangle(result, (x, y), (x+w, y+h), (255, 0, 0), 2)
        
        return objects, result
    
    def inpaint_region(self, mask: np.ndarray) -> np.ndarray:
        """
        Remove objects using inpainting
        mask: Binary mask where white = region to remove
        """
        self._check_image_loaded()
        img_array = np.asarray(self.current_image)  # Safe conversion
        # Convert mask to single channel if needed
        if len(mask.shape) == 3:
            mask = cv2.cvtColor(mask, cv2.COLOR_RGB2GRAY)
        
        # Inpaint using Telea method
        result = cv2.inpaint(img_array, mask, 3, cv2.INPAINT_TELEA)
        
        self.current_image = result
        self.history.append(result.copy())
        return result
    
    # ==================== Image Segmentation ====================
    def segment_image(self, k: int = 5) -> np.ndarray:
        """
        K-means based image segmentation
        """
        self._check_image_loaded()
        img_array = np.asarray(self.current_image)  # Safe conversion
        # Reshape image
        pixel_values = img_array.reshape((-1, 3))
        pixel_values = np.float32(pixel_values)
        
        # K-means clustering
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
        _, labels, centers = cv2.kmeans(pixel_values, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
                                       
        # Convert back to uint8
        centers = np.uint8(centers)
        segmented = centers[labels.flatten()]
        result = segmented.reshape(img_array.shape)
        
        self.current_image = result
        self.history.append(result.copy())
        return result
    
    # ==================== Color Adjustments ====================
    def adjust_saturation(self, saturation: float = 1.0) -> np.ndarray:
        """Adjust color saturation"""
        self._check_image_loaded()
        img_array = np.asarray(self.current_image)  # Safe conversion
        hsv = cv2.cvtColor(img_array, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * saturation, 0, 255)
        result = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
        
        self.current_image = result
        self.history.append(result.copy())
        return result
    
    def adjust_hue(self, hue_shift: int = 0) -> np.ndarray:
        """Adjust hue"""
        self._check_image_loaded()
        img_array = np.asarray(self.current_image)  # Safe conversion
        hsv = cv2.cvtColor(img_array, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[:, :, 0] = (hsv[:, :, 0] + hue_shift) % 180
        result = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
        
        self.current_image = result
        self.history.append(result.copy())
        return result
    
    # ==================== Geometric Transformations ====================
    def resize_image(self, width: int, height: int) -> np.ndarray:
        """Resize image"""
        self._check_image_loaded()
        img_array = np.asarray(self.current_image)  # Safe conversion
        result = cv2.resize(img_array, (width, height), 
                           interpolation=cv2.INTER_CUBIC)
        self.current_image = result
        self.history.append(result.copy())
        return result
    
    def rotate_image(self, angle: float) -> np.ndarray:
        """Rotate image"""
        self._check_image_loaded()
        img_array = np.asarray(self.current_image)  # Safe conversion
        h, w = img_array.shape[:2]
        center = (w // 2, h // 2)
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        result = cv2.warpAffine(img_array, matrix, (w, h),
                               flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REFLECT)
        self.current_image = result
        self.history.append(result.copy())
        return result
    
    def flip_image(self, direction: str = 'horizontal') -> np.ndarray:
        """Flip image"""
        self._check_image_loaded()
        img_array = np.asarray(self.current_image)  # Safe conversion
        if direction == 'horizontal':
            result = cv2.flip(img_array, 1)
        else:  # vertical
            result = cv2.flip(img_array, 0)
        
        self.current_image = result
        self.history.append(result.copy())
        return result
    
    def crop_image(self, x: int, y: int, width: int, height: int) -> np.ndarray:
        """Crop image"""
        self._check_image_loaded()
        img_array = np.asarray(self.current_image)  # Safe conversion
        if x < 0 or y < 0 or width <= 0 or height <= 0 or x + width > img_array.shape[1] or y + height > img_array.shape[0]:
            raise ValueError("Invalid crop dimensions")
        result = img_array[y:y+height, x:x+width]
        self.current_image = result
        self.history.append(result.copy())
        return result


# Example usage (FIXED: Correct class name)
if __name__ == "__main__":
    editor = AiImageEditor()  # ← Fixed: AiImageEditor (lowercase 'i')
    
    # Example workflow (test with a real image path)
    # editor.load_image("path/to/your/image.jpg")
    # result = editor.apply_sharpen()  # Now safe – raises ValueError if no load
    print("AI Image Editor initialized!")
    print("Available operations:")
    print("1. Background Removal")
    print("2. Filters (Blur, Sharpen, Edge Detection)")
    print("3. Artistic Filters (Cartoon, Sketch, Sepia)")
    print("4. Enhancement (Contrast, Brightness, Denoise)")
    print("5. Object Detection & Removal")
    print("6. Image Segmentation")
    print("7. Color Adjustments")
    print("8. Geometric Transformations")