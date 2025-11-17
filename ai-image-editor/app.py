# app.py
import streamlit as st
import cv2
import numpy as np
from PIL import Image
import io
import torch
import os


class AdvancedAIFeatures:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Advanced AI Features - Using device: {self.device}")

    def remove_background_advanced(self, image: np.ndarray) -> tuple:
        if image is None:
            raise ValueError("No image provided for background removal")
        try:
            from rembg import remove

            pil_img = Image.fromarray(image)
            output = remove(pil_img)
            result = np.array(output)
            if len(result.shape) == 3 and result.shape[2] == 4:
                alpha = result[:, :, 3]
                rgb = result[:, :, :3]
            else:
                alpha = np.ones(result.shape[:2], dtype=np.uint8) * 255
                rgb = result
            return rgb, alpha
        except Exception as e:
            # fallback to GrabCut if rembg not available or any error
            print(f"rembg not usable ({e}). Using GrabCut fallback...")
            return self._grabcut_background_removal(image)

    def _grabcut_background_removal(self, image: np.ndarray) -> tuple:
        if image is None:
            raise ValueError("No image provided for GrabCut")
        h, w = image.shape[:2]
        if h < 20 or w < 20:  # Clamp for tiny images
            return image.copy(), np.ones((h, w), dtype=np.uint8) * 255
        mask = np.zeros((h, w), np.uint8)
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        rect = (10, 10, max(1, w - 20), max(1, h - 20))
        try:
            cv2.grabCut(
                image, mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT
            )
            mask2 = np.where((mask == 2) | (mask == 0), 0, 1).astype("uint8")
            foreground = image * mask2[:, :, np.newaxis]
            alpha = mask2 * 255
            return foreground, alpha
        except Exception as e:
            print("GrabCut failed:", e)
            # if everything fails, return original image + full alpha
            return image.copy(), np.ones((h, w), dtype=np.uint8) * 255

    def apply_style_transfer(
        self, content_img: np.ndarray, style_type: str = "mosaic"
    ) -> np.ndarray:
        if content_img is None:
            raise ValueError("No image provided for style transfer")
        if style_type == "mosaic":
            return self._apply_mosaic_effect(content_img)
        elif style_type == "impressionist":
            return self._apply_impressionist_effect(content_img)
        elif style_type == "abstract":
            return self._apply_abstract_effect(content_img)
        else:
            return content_img

    def _apply_mosaic_effect(self, image: np.ndarray) -> np.ndarray:
        if image is None:
            raise ValueError("No image for mosaic")
        h, w = image.shape[:2]
        tile_size = max(1, min(20, min(h, w) // 2))  # Clamp for tiny images
        result = image.copy()
        for i in range(0, h, tile_size):
            for j in range(0, w, tile_size):
                tile = image[i : min(i + tile_size, h), j : min(j + tile_size, w)]
                if tile.size == 0:
                    continue
                avg_color = tile.mean(axis=(0, 1)).astype(np.uint8)
                result[i : min(i + tile_size, h), j : min(j + tile_size, w)] = avg_color
        return result

    def _apply_impressionist_effect(self, image: np.ndarray) -> np.ndarray:
        if image is None:
            raise ValueError("No image for impressionist effect")
        # Ensure RGB
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        smooth = cv2.bilateralFilter(image, 9, 75, 75)
        kernel = np.ones((3, 3), np.float32) / 9
        blurred = cv2.filter2D(smooth, -1, kernel)
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        edges = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)
        result = cv2.addWeighted(blurred, 0.8, edges, 0.2, 0)
        return result

    def _apply_abstract_effect(self, image: np.ndarray) -> np.ndarray:
        if image is None:
            raise ValueError("No image for abstract effect")
        if image.ndim == 2:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        elif len(image.shape) == 3 and image.shape[2] == 4:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
        else:
            image_rgb = image.copy()
        pixel_values = image_rgb.reshape((-1, 3))
        pixel_values = np.float32(pixel_values)
        if pixel_values.size == 0:
            return image_rgb.copy()
        
        # Fix: Cap k to number of pixels to avoid K > N error in kmeans
        num_pixels = pixel_values.shape[0]
        k = min(8, max(1, num_pixels))  # At least 1 cluster, at most 8 or num_pixels
        
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
        bestLabels = np.zeros((num_pixels, 1), dtype=np.int32)
        _, labels, centers = cv2.kmeans(
                 pixel_values, k, bestLabels, criteria, 10, cv2.KMEANS_RANDOM_CENTERS
        )
        centers = np.uint8(centers)
        segmented = centers[labels.flatten()]
        result = segmented.reshape(image_rgb.shape)
        gray = cv2.cvtColor(result, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        edges_rgb = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)
        result = cv2.addWeighted(result, 0.9, edges_rgb, 0.1, 0)
        return result

    def upscale_image(self, image: np.ndarray, scale: int = 2) -> np.ndarray:
        if image is None:
            raise ValueError("No image for upscaling")
        scale = max(1, scale)  # Clamp to >=1
        h, w = image.shape[:2]
        new_w, new_h = max(1, w * scale), max(1, h * scale)
        result = cv2.resize(
            image, (new_w, new_h), interpolation=cv2.INTER_CUBIC
        )
        kernel = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])
        result = cv2.filter2D(result, -1, kernel)
        result = np.clip(result, 0, 255).astype(np.uint8)
        return result

    def ai_inpaint(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        if image is None or mask is None:
            raise ValueError("Image and mask required for inpainting")
        if len(mask.shape) == 3:
            mask = cv2.cvtColor(mask, cv2.COLOR_RGB2GRAY)
        mask = (mask > 0).astype(np.uint8)
        result1 = cv2.inpaint(image, mask, 3, cv2.INPAINT_NS)
        result2 = cv2.inpaint(image, mask, 3, cv2.INPAINT_TELEA)
        result = cv2.addWeighted(result1, 0.5, result2, 0.5, 0)
        return result

    def detect_faces(self, image: np.ndarray) -> list:
        if image is None:
            raise ValueError("No image for face detection")
        data_obj = getattr(cv2, "data", None)
        if data_obj is not None and hasattr(data_obj, "haarcascades"):
            haar_file = os.path.join(
                data_obj.haarcascades, "haarcascade_frontalface_default.xml"
            )
        else:
            cv2_dir = os.path.dirname(cv2.__file__)
            haar_file = os.path.join(
                cv2_dir, "data", "haarcascade_frontalface_default.xml"
            )
        face_cascade = cv2.CascadeClassifier(haar_file)
        if face_cascade.empty():
            print("Error: Could not load face cascade XML file.")
            return []
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        faces = face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
        )
        faces_list = [tuple(face) for face in faces]
        return faces_list

    def enhance_face(self, image: np.ndarray, face_box: tuple) -> np.ndarray:
        if image is None:
            raise ValueError("No image for face enhancement")
        x, y, w, h = face_box
        # clamp coordinates to image
        h_img, w_img = image.shape[:2]
        x = max(0, min(x, w_img - 1))
        y = max(0, min(y, h_img - 1))
        w = max(1, min(w, w_img - x))
        h = max(1, min(h, h_img - y))
        face_region = image[y : y + h, x : x + w].copy()
        smoothed = cv2.bilateralFilter(face_region, 9, 75, 75)
        lab = cv2.cvtColor(smoothed, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        enhanced = cv2.merge([l, a, b])
        enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2RGB)
        result = image.copy()
        result[y : y + h, x : x + w] = enhanced
        return result

    def colorize_grayscale(self, gray_image: np.ndarray) -> np.ndarray:
        if gray_image is None:
            raise ValueError("No image for colorization")
        if len(gray_image.shape) == 3:
            gray = cv2.cvtColor(gray_image, cv2.COLOR_RGB2GRAY)
        else:
            gray = gray_image
        colorized = cv2.applyColorMap(gray, cv2.COLORMAP_JET)
        colorized = cv2.cvtColor(colorized, cv2.COLOR_BGR2RGB)
        return colorized

    def restore_old_photo(self, image: np.ndarray) -> np.ndarray:
        if image is None:
            raise ValueError("No image for photo restoration")
        bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        denoised_bgr = cv2.fastNlMeansDenoisingColored(bgr, None, 10, 10, 7, 21)
        denoised = cv2.cvtColor(denoised_bgr, cv2.COLOR_BGR2RGB)
        lab = cv2.cvtColor(denoised, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        enhanced = cv2.merge([l, a, b])
        enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2RGB)
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
        sharpened = cv2.filter2D(enhanced, -1, kernel)
        sharpened = np.clip(sharpened, 0, 255).astype(np.uint8)
        return sharpened

    def create_hdr_effect(self, image: np.ndarray) -> np.ndarray:
        if image is None:
            raise ValueError("No image for HDR effect")
        img_float = image.astype(np.float32) / 255.0
        try:
            hdr = cv2.createTonemapDrago(1.0, 0.7)
            result = hdr.process(img_float)
            result = np.clip(result * 255, 0, 255).astype(np.uint8)
        except Exception:
            # fallback: simple local contrast boost
            result = cv2.detailEnhance(image, sigma_s=10, sigma_r=0.15)
        lab = cv2.cvtColor(result, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        result = cv2.merge([l, a, b])
        result = cv2.cvtColor(result, cv2.COLOR_LAB2RGB)
        return result

    def apply_beauty_filter(
        self, image: np.ndarray, intensity: float = 0.5
    ) -> np.ndarray:
        if image is None:
            raise ValueError("No image for beauty filter")
        intensity = max(0.0, min(1.0, intensity))  # Clamp
        smooth = cv2.bilateralFilter(image, 9, 75, 75)
        result = cv2.addWeighted(image, 1 - intensity, smooth, intensity, 0)
        hsv = cv2.cvtColor(result, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] * 1.1, 0, 255)
        result = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
        hsv = cv2.cvtColor(result, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.2, 0, 255)
        result = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
        return result


class AIImageEditor:
    def __init__(self):
        self.current_image = None
        self.history = []

    def _check_image_loaded(self):
        """Private: Raise if no image"""
        if self.current_image is None:
            raise ValueError("No image loaded. Upload an image first.")

    def _ensure_rgb_uint8(self, img):
        """Helper: Ensure input is RGB uint8 array"""
        if img is None:
            raise ValueError("No image provided")
        img = np.asarray(img)
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        elif len(img.shape) == 3 and img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)
        return img

    def apply_gaussian_blur(self, kernel_size, image=None):
        img = self._ensure_rgb_uint8(image or self.current_image)
        k = max(1, kernel_size if kernel_size % 2 == 1 else kernel_size + 1)
        return cv2.GaussianBlur(img, (k, k), 0)

    def apply_sharpen(self, image=None):
        img = self._ensure_rgb_uint8(image or self.current_image)
        kernel = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])
        return cv2.filter2D(img, -1, kernel)

    def apply_edge_detection(self, type, image=None):
        img = self._ensure_rgb_uint8(image or self.current_image)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        if type == "canny":
            result = cv2.Canny(gray, 100, 200)
        elif type == "sobel":
            sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=5)
            sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=5)
            mag = cv2.magnitude(sobelx, sobely)
            result = np.clip(mag, 0, 255).astype(np.uint8)
        else:
            result = cv2.Laplacian(gray, cv2.CV_64F)
            result = np.uint8(np.absolute(result))
        if result.ndim == 2:
            result = cv2.cvtColor(result, cv2.COLOR_GRAY2RGB)
        return result

    def denoise_image(self, strength, image=None):
        img = self._ensure_rgb_uint8(image or self.current_image)
        strength = max(1, strength)
        return cv2.fastNlMeansDenoisingColored(
            img, None, strength, strength, 7, 21
        )

    def apply_artistic_filter(self, type, image=None):
        img = self._ensure_rgb_uint8(image or self.current_image)
        if type == "cartoon":
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            gray = cv2.medianBlur(gray, 5)
            edges = cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9, 9
            )
            edges = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)
            color = cv2.bilateralFilter(img, 9, 300, 300)
            return cv2.bitwise_and(color, edges)
        elif type == "pencil_sketch":
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            inverted = cv2.bitwise_not(gray)
            blurred = cv2.GaussianBlur(inverted, (21, 21), 0)
            inverted_blurred = cv2.bitwise_not(blurred)
            sketch = cv2.divide(gray, inverted_blurred, scale=256.0)
            return cv2.cvtColor(sketch.astype(np.uint8), cv2.COLOR_GRAY2RGB)
        elif type == "sepia":
            kernel = np.array(
                [[0.272, 0.543, 0.131], [0.349, 0.686, 0.168], [0.393, 0.769, 0.189]]
            )
            sepia = cv2.transform(img.astype(np.float32), kernel)
            return np.clip(sepia, 0, 255).astype(np.uint8)
        return img  # Default

    def enhance_contrast(self, clip_limit, image=None):
        img = self._ensure_rgb_uint8(image or self.current_image)
        clip_limit = max(0.1, clip_limit)
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
        l = clahe.apply(l)
        enhanced = cv2.merge([l, a, b])
        return cv2.cvtColor(enhanced, cv2.COLOR_LAB2RGB)

    def adjust_brightness_contrast(self, brightness, contrast, image=None):
        img = self._ensure_rgb_uint8(image or self.current_image)
        alpha = max(0.0, contrast / 100 + 1)
        beta = brightness
        return cv2.convertScaleAbs(img, alpha=alpha, beta=beta)

    def remove_background(self, image=None):
        img = self._ensure_rgb_uint8(image or self.current_image)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        mask = cv2.cvtColor(mask, cv2.COLOR_GRAY2RGB)
        return cv2.bitwise_and(img, mask)

    def detect_objects(self, image=None):
        img = self._ensure_rgb_uint8(image or self.current_image)
        # placeholder: no detection implemented
        return [], img.copy()

    def segment_image(self, k, image=None):
        img = self._ensure_rgb_uint8(image or self.current_image)
        pixel_values = img.reshape((-1, 3))
        pixel_values = np.float32(pixel_values)
        if pixel_values.shape[0] == 0:
            return img
        # Fix K-Means: Cap k to avoid K > N
        k = min(k, max(1, pixel_values.shape[0]))
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
        _, labels, centers = cv2.kmeans(
            pixel_values, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS
        )
        centers = np.uint8(centers)
        result = centers[labels.flatten()]
        return result.reshape(img.shape)

    def adjust_saturation(self, saturation, image=None):
        img = self._ensure_rgb_uint8(image or self.current_image)
        saturation = max(0.0, saturation)
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * saturation, 0, 255)
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

    def adjust_hue(self, hue, image=None):
        img = self._ensure_rgb_uint8(image or self.current_image)
        hue = max(-180, min(180, hue))
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[:, :, 0] = (hsv[:, :, 0] + (hue // 2)) % 180  # scaled
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

    def rotate_image(self, angle, image=None):
        img = self._ensure_rgb_uint8(image or self.current_image)
        angle = max(-180, min(180, angle))
        h, w = img.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        return cv2.warpAffine(img, M, (w, h))

    def flip_image(self, direction, image=None):
        img = self._ensure_rgb_uint8(image or self.current_image)
        flip_code = 1 if direction == "horizontal" else 0
        return cv2.flip(img, flip_code)

    def resize_image(self, width, height, image=None):
        img = self._ensure_rgb_uint8(image or self.current_image)
        width, height = max(1, int(width)), max(1, int(height))
        return cv2.resize(img, (width, height))

    def undo(self):
        self._check_image_loaded()  # Ensure history exists
        if len(self.history) > 1:
            self.history.pop()
            self.current_image = self.history[-1].copy()
            return True
        return False


# Streamlit UI
st.set_page_config(
    page_title="AI Image Editor",
    page_icon="🎨",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .main-header {
            font-size: 3rem;
            font-weight: bold;
            text-align: center;
            background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 2rem;
        }
        .feature-box {
            background-color: #f0f2f6;
            padding: 1rem;
            border-radius: 10px;
            margin: 0.5rem 0;
        }
        .stButton>button {
            width: 100%;
            background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            padding: 0.5rem;
            border-radius: 5px;
            font-weight: bold;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# Initialize session state
if "editor" not in st.session_state:
    st.session_state.editor = AIImageEditor()
if "ai_features" not in st.session_state:
    st.session_state.ai_features = AdvancedAIFeatures()
if "image_uploaded" not in st.session_state:
    st.session_state.image_uploaded = False


def load_image_from_upload(uploaded_file):
    try:
        image = Image.open(uploaded_file)
        img_array = np.array(image.convert("RGB"))
        st.session_state.editor.current_image = img_array
        st.session_state.editor.history = [img_array.copy()]
        st.session_state.image_uploaded = True
        return img_array
    except Exception as e:
        st.error(f"Failed to load image: {e}")
        return None


st.markdown(
    '<h1 class="main-header">🎨 AI Image Editor Pro</h1>', unsafe_allow_html=True
)
st.markdown("### Digital Image Processing with Advanced AI/ML Features")

with st.sidebar:
    st.header("📁 Upload Image")
    uploaded_file = st.file_uploader(
        "Choose an image...",
        type=["png", "jpg", "jpeg", "bmp"],
        help="Upload an image to start editing",
    )

    if uploaded_file is not None:
        load_image_from_upload(uploaded_file)

    st.markdown("---")

    if st.session_state.image_uploaded:
        st.header("🎭 Edit Options")
        category = st.selectbox(
            "Select Category",
            [
                "Basic Filters",
                "Artistic Filters",
                "Enhancement",
                "AI Features",
                "Adjustments",
                "Transformations",
                "Advanced AI",
            ],
        )
    else:
        category = None

if not st.session_state.image_uploaded:
    st.info("👈 Please upload an image from the sidebar to begin editing")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("### 🎨 Basic Filters")
        st.write(
            """
• Blur & Sharpen  
• Edge Detection  
• Noise Reduction
"""
        )
    with col2:
        st.markdown("### 🖼️ Artistic Effects")
        st.write(
            """
• Cartoon Effect  
• Sketch Style  
• Oil Painting
"""
        )
    with col3:
        st.markdown("### 🤖 AI Features")
        st.write(
            """
• Background Removal  
• Object Detection  
• Style Transfer
"""
        )
else:
    col1, col2 = st.columns(2)
    editor = st.session_state.editor
    ai_features = st.session_state.ai_features

    with col1:
        st.subheader("Original Image")
        if editor.current_image is not None:
            st.image(editor.current_image, use_column_width=True)
        else:
            st.write("No image loaded.")

    with col2:
        st.subheader("Processed Image")

        if category == "Basic Filters":
            st.markdown('<div class="feature-box">', unsafe_allow_html=True)
            filter_type = st.selectbox(
                "Select Filter",
                [
                    "Gaussian Blur",
                    "Sharpen",
                    "Edge Detection (Canny)",
                    "Edge Detection (Sobel)",
                    "Denoise",
                ],
            )

            kernel_size = None
            strength = None

            if filter_type == "Gaussian Blur":
                kernel_size = st.slider("Blur Amount", 3, 31, 15, step=2)
            elif filter_type == "Denoise":
                strength = st.slider("Denoise Strength", 5, 20, 10)

            if st.button("Apply Filter", key="basic_filter"):
                try:
                    if editor.current_image is None:
                        st.error("No image available")
                    else:
                        with st.spinner("Processing..."):
                            result = None
                            if (
                                filter_type == "Gaussian Blur"
                                and kernel_size is not None
                            ):
                                result = editor.apply_gaussian_blur(kernel_size)
                            elif filter_type == "Sharpen":
                                result = editor.apply_sharpen()
                            elif filter_type == "Edge Detection (Canny)":
                                result = editor.apply_edge_detection("canny")
                            elif filter_type == "Edge Detection (Sobel)":
                                result = editor.apply_edge_detection("sobel")
                            elif filter_type == "Denoise" and strength is not None:
                                result = editor.denoise_image(strength)

                            if result is not None:
                                st.image(result, use_column_width=True)
                                editor.current_image = result
                                editor.history.append(result.copy())
                            else:
                                st.error("Failed to process image")
                except ValueError as ve:
                    st.error(f"Image error: {ve}")
                except Exception as e:
                    st.error(f"Error applying filter: {e}")
            st.markdown("</div>", unsafe_allow_html=True)

        elif category == "Artistic Filters":
            st.markdown('<div class="feature-box">', unsafe_allow_html=True)
            art_type = st.selectbox(
                "Select Artistic Style",
                [
                    "Cartoon",
                    "Pencil Sketch",
                    "Sepia",
                    "Mosaic",
                    "Impressionist",
                    "Abstract",
                ],
            )

            if st.button("Apply Artistic Filter", key="art_filter"):
                try:
                    if editor.current_image is None:
                        st.error("No image available")
                    else:
                        with st.spinner("Creating art..."):
                            result = None
                            if art_type in ["Cartoon", "Pencil Sketch", "Sepia"]:
                                filter_map = {
                                    "Cartoon": "cartoon",
                                    "Pencil Sketch": "pencil_sketch",
                                    "Sepia": "sepia",
                                }
                                result = editor.apply_artistic_filter(
                                    filter_map[art_type]
                                )
                            else:
                                style_map = {
                                    "Mosaic": "mosaic",
                                    "Impressionist": "impressionist",
                                    "Abstract": "abstract",
                                }
                                result = ai_features.apply_style_transfer(
                                    editor.current_image, style_map[art_type]
                                )
                            if result is not None:
                                st.image(result, use_column_width=True)
                                editor.current_image = result
                                editor.history.append(result.copy())
                            else:
                                st.error("Failed to process image")
                except ValueError as ve:
                    st.error(f"Image error: {ve}")
                except Exception as e:
                    st.error(f"Error applying artistic filter: {e}")
            st.markdown("</div>", unsafe_allow_html=True)

        elif category == "Enhancement":
            st.markdown('<div class="feature-box">', unsafe_allow_html=True)
            enhance_type = st.selectbox(
                "Select Enhancement",
                [
                    "Contrast (CLAHE)",
                    "Brightness/Contrast",
                    "HDR Effect",
                    "Photo Restoration",
                    "Beauty Filter",
                ],
            )

            try:
                if enhance_type == "Contrast (CLAHE)":
                    clip_limit = st.slider("Clip Limit", 1.0, 5.0, 2.0, 0.5)
                    if st.button("Enhance Contrast"):
                        result = editor.enhance_contrast(clip_limit)
                        if result is not None:
                            st.image(result, use_column_width=True)
                            editor.current_image = result
                            editor.history.append(result.copy())

                elif enhance_type == "Brightness/Contrast":
                    brightness = st.slider("Brightness", -100, 100, 0)
                    contrast = st.slider("Contrast", -100, 100, 0)
                    if st.button("Adjust"):
                        result = editor.adjust_brightness_contrast(brightness, contrast)
                        if result is not None:
                            st.image(result, use_column_width=True)
                            editor.current_image = result
                            editor.history.append(result.copy())

                elif enhance_type == "HDR Effect":
                    if st.button("Apply HDR"):
                        result = ai_features.create_hdr_effect(editor.current_image)
                        if result is not None:
                            st.image(result, use_column_width=True)
                            editor.current_image = result
                            editor.history.append(result.copy())

                elif enhance_type == "Photo Restoration":
                    if st.button("Restore Photo"):
                        result = ai_features.restore_old_photo(editor.current_image)
                        if result is not None:
                            st.image(result, use_column_width=True)
                            editor.current_image = result
                            editor.history.append(result.copy())

                else:  # Beauty Filter
                    intensity = st.slider("Intensity", 0.0, 1.0, 0.5)
                    if st.button("Apply Beauty Filter"):
                        result = ai_features.apply_beauty_filter(
                            editor.current_image, intensity
                        )
                        if result is not None:
                            st.image(result, use_column_width=True)
                            editor.current_image = result
                            editor.history.append(result.copy())
            except ValueError as ve:
                st.error(f"Image error: {ve}")
            except Exception as e:
                st.error(f"Enhancement error: {e}")

            st.markdown("</div>", unsafe_allow_html=True)

        elif category == "AI Features":
            st.markdown('<div class="feature-box">', unsafe_allow_html=True)
            ai_type = st.selectbox(
                "Select AI Feature",
                [
                    "Background Removal",
                    "Object Detection",
                    "Face Detection",
                    "Image Segmentation",
                    "Colorize Grayscale",
                ],
            )

            try:
                if ai_type == "Background Removal":
                    if st.button("Remove Background"):
                        with st.spinner("Removing background..."):
                            result = editor.remove_background()
                            if result is not None:
                                st.image(result, use_column_width=True)
                                editor.current_image = result
                                editor.history.append(result.copy())

                elif ai_type == "Object Detection":
                    if st.button("Detect Objects"):
                        objects, result_img = editor.detect_objects()
                        if result_img is not None:
                            st.image(result_img, use_column_width=True)
                        st.write(f"Detected {len(objects)} objects")

                elif ai_type == "Face Detection":
                    if st.button("Detect Faces"):
                        faces = ai_features.detect_faces(editor.current_image)
                        result = editor.current_image.copy()
                        for (x, y, w, h) in faces:
                            cv2.rectangle(
                                result, (x, y), (x + w, y + h), (255, 0, 0), 2
                            )
                        if result is not None:
                            st.image(result, use_column_width=True)
                            editor.current_image = result
                            editor.history.append(result.copy())
                        st.write(f"Detected {len(faces)} face(s)")

                elif ai_type == "Image Segmentation":
                    k = st.slider("Number of segments", 2, 10, 5)
                    if st.button("Segment Image"):
                        result = editor.segment_image(k)
                        if result is not None:
                            st.image(result, use_column_width=True)
                            editor.current_image = result
                            editor.history.append(result.copy())

                else:  # Colorize
                    if st.button("Colorize"):
                        result = ai_features.colorize_grayscale(editor.current_image)
                        if result is not None:
                            st.image(result, use_column_width=True)
                            editor.current_image = result
                            editor.history.append(result.copy())
            except ValueError as ve:
                st.error(f"Image error: {ve}")
            except Exception as e:
                st.error(f"AI feature error: {e}")

            st.markdown("</div>", unsafe_allow_html=True)

        elif category == "Adjustments":
            st.markdown('<div class="feature-box">', unsafe_allow_html=True)
            adj_type = st.selectbox(
                "Select Adjustment", ["Saturation", "Hue", "Combined"]
            )

            try:
                img = editor.current_image  # Cache for combined
                if adj_type == "Saturation":
                    saturation = st.slider("Saturation", 0.0, 2.0, 1.0)
                    if st.button("Apply"):
                        result = editor.adjust_saturation(saturation)
                        if result is not None:
                            st.image(result, use_column_width=True)
                            editor.current_image = result
                            editor.history.append(result.copy())

                elif adj_type == "Hue":
                    hue = st.slider("Hue Shift", -180, 180, 0)
                    if st.button("Apply"):
                        result = editor.adjust_hue(hue)
                        if result is not None:
                            st.image(result, use_column_width=True)
                            editor.current_image = result
                            editor.history.append(result.copy())

                else:  # Combined - Fixed: No mutation, pass explicitly
                    saturation = st.slider("Saturation", 0.0, 2.0, 1.0, key="sat_comb")
                    hue = st.slider("Hue Shift", -180, 180, 0, key="hue_comb")
                    if st.button("Apply All"):
                        if img is None:
                            st.error("No image available")
                        else:
                            tmp = editor.adjust_saturation(saturation, image=img)
                            result = editor.adjust_hue(hue, image=tmp)
                            if result is not None:
                                st.image(result, use_column_width=True)
                                editor.current_image = result
                                editor.history.append(result.copy())
            except ValueError as ve:
                st.error(f"Image error: {ve}")
            except Exception as e:
                st.error(f"Adjustment error: {e}")

            st.markdown("</div>", unsafe_allow_html=True)

        elif category == "Transformations":
            st.markdown('<div class="feature-box">', unsafe_allow_html=True)
            trans_type = st.selectbox(
                "Select Transformation", ["Rotate", "Flip", "Resize"]
            )

            try:
                if trans_type == "Rotate":
                    angle = st.slider("Angle", -180, 180, 0)
                    if st.button("Rotate"):
                        result = editor.rotate_image(angle)
                        if result is not None:
                            st.image(result, use_column_width=True)
                            editor.current_image = result
                            editor.history.append(result.copy())

                elif trans_type == "Flip":
                    direction = st.radio("Direction", ["Horizontal", "Vertical"])
                    if st.button("Flip"):
                        result = editor.flip_image(direction.lower())
                        if result is not None:
                            st.image(result, use_column_width=True)
                            editor.current_image = result
                            editor.history.append(result.copy())

                else:  # Resize
                    if editor.current_image is not None:
                        h_img, w_img = editor.current_image.shape[:2]
                    else:
                        h_img, w_img = 100, 100  # Default
                    new_width = st.number_input("Width", 10, 5000, w_img)
                    new_height = st.number_input("Height", 10, 5000, h_img)
                    if st.button("Resize"):
                        result = editor.resize_image(new_width, new_height)
                        if result is not None:
                            st.image(result, use_column_width=True)
                            editor.current_image = result
                            editor.history.append(result.copy())
            except ValueError as ve:
                st.error(f"Image error: {ve}")
            except Exception as e:
                st.error(f"Transformation error: {e}")

            st.markdown("</div>", unsafe_allow_html=True)

        elif category == "Advanced AI":
            st.markdown('<div class="feature-box">', unsafe_allow_html=True)
            adv_type = st.selectbox(
                "Select Advanced Feature",
                ["Super Resolution", "Advanced Background Removal", "Face Enhancement"],
            )

            try:
                if adv_type == "Super Resolution":
                    scale = st.selectbox("Scale Factor", [2, 3, 4])
                    if st.button("Upscale"):
                        with st.spinner("Upscaling..."):
                            result = ai_features.upscale_image(
                                editor.current_image, scale
                            )
                            if result is not None:
                                st.image(result, use_column_width=True)
                                editor.current_image = result
                                editor.history.append(result.copy())

                elif adv_type == "Advanced Background Removal":
                    if st.button("Remove Background (Advanced)"):
                        with st.spinner("Processing with AI..."):
                            rgb, alpha = ai_features.remove_background_advanced(
                                editor.current_image
                            )
                            # combine to RGBA for display and download
                            try:
                                rgba = np.dstack([rgb, alpha])
                                pil = Image.fromarray(rgba)
                                st.image(pil, use_column_width=True)
                                editor.current_image = rgb
                                editor.history.append(rgb.copy())
                            except Exception:
                                # fallback to showing only rgb
                                st.image(rgb, use_column_width=True)
                                editor.current_image = rgb
                                editor.history.append(rgb.copy())

                else:  # Face Enhancement
                    if st.button("Enhance Faces"):
                        faces = ai_features.detect_faces(editor.current_image)
                        if len(faces) > 0:
                            result = editor.current_image.copy()
                            for face in faces:
                                result = ai_features.enhance_face(result, face)
                            if result is not None:
                                st.image(result, use_column_width=True)
                                editor.current_image = result
                                editor.history.append(result.copy())
                        else:
                            st.warning("No faces detected")
            except ValueError as ve:
                st.error(f"Image error: {ve}")
            except Exception as e:
                st.error(f"Advanced AI error: {e}")

            st.markdown("</div>", unsafe_allow_html=True)

# Action buttons
st.markdown("---")
col1, col2, col3, col4 = st.columns(4)

with col1:
    if st.session_state.editor.current_image is not None:
        try:
            # Prepare PNG bytes for download
            img_to_save = st.session_state.editor.current_image
            img_to_save = AIImageEditor()._ensure_rgb_uint8(img_to_save)  # Reuse helper
            img_pil = Image.fromarray(img_to_save)
            buf = io.BytesIO()
            img_pil.save(buf, format="PNG")
            buf.seek(0)
            st.download_button(
                label="💾 Save Image",
                data=buf,
                file_name="processed_image.png",
                mime="image/png",
            )
        except Exception as e:
            st.error(f"Failed to prepare download: {e}")

with col2:
    if st.button("↩️ Undo"):
        try:
            if st.session_state.editor.undo():
                st.success("Undo successful!")
                st.rerun()
            else:
                st.warning("Nothing to undo")
        except ValueError as ve:
            st.error(f"Undo error: {ve}")

with col3:
    if st.button("🔄 Reset"):
        try:
            if len(st.session_state.editor.history) > 0:
                st.session_state.editor.current_image = st.session_state.editor.history[
                    0
                ].copy()
                st.session_state.editor.history = [
                    st.session_state.editor.history[0].copy()
                ]
                st.success("Image reset to original")
                st.rerun()
        except Exception as e:
            st.error(f"Reset error: {e}")

with col4:
    if st.button("🗑️ Clear"):
        st.session_state.image_uploaded = False
        st.session_state.editor = AIImageEditor()
        st.rerun()

# Footer
st.markdown("---")
st.markdown(
    "<p style='text-align: center; color: gray;'>"
    "AI Image Editor Pro | Digital Image Processing Project | "
    "Powered by OpenCV, NumPy & Deep Learning"
    "</p>",
    unsafe_allow_html=True,
)

if __name__ == "__main__":
    # nothing to do here because the script runs when executed by Streamlit
    pass