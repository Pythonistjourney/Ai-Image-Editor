"""
Complete Debug and Test Script for AI Image Editor
Run this to test all features and catch errors
"""

import cv2
import numpy as np
import os
import sys
import traceback
from datetime import datetime

# Color codes for terminal output
class Colors:
    GREEN = '\033[92m'
    RED = '\033[91m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    RESET = '\033[0m'
    BOLD = '\033[1m'

def print_success(msg):
    print(f"{Colors.GREEN}✓ {msg}{Colors.RESET}")

def print_error(msg):
    print(f"{Colors.RED}✗ {msg}{Colors.RESET}")

def print_warning(msg):
    print(f"{Colors.YELLOW}⚠ {msg}{Colors.RESET}")

def print_info(msg):
    print(f"{Colors.BLUE}ℹ {msg}{Colors.RESET}")

def print_header(msg):
    print(f"\n{Colors.BOLD}{'='*70}")
    print(f"{msg}")
    print(f"{'='*70}{Colors.RESET}\n")

def create_test_image():
    """Create a sample test image"""
    print_info("Creating test image...")
    
    # Create a colorful gradient image
    img = np.zeros((400, 600, 3), dtype=np.uint8)
    
    for i in range(400):
        for j in range(600):
            img[i, j] = [
                int(255 * i / 400),  # Red gradient
                int(255 * j / 600),  # Green gradient
                128                   # Constant blue
            ]
    
    # Add some shapes
    cv2.circle(img, (150, 200), 50, (255, 255, 255), -1)
    cv2.rectangle(img, (300, 100), (500, 300), (0, 0, 255), -1)
    cv2.putText(img, "TEST", (200, 350), cv2.FONT_HERSHEY_SIMPLEX, 
                2, (255, 255, 255), 3)
    
    cv2.imwrite('test_image.jpg', cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    print_success("Test image created: test_image.jpg")
    return img

def test_import_modules():
    """Test if all required modules can be imported"""
    print_header("TESTING MODULE IMPORTS")
    
    modules = {
        'cv2': 'OpenCV',
        'numpy': 'NumPy',
        'torch': 'PyTorch',
        'PIL': 'Pillow',
        'streamlit': 'Streamlit'
    }
    
    all_passed = True
    for module, name in modules.items():
        try:
            __import__(module)
            print_success(f"{name} imported successfully")
        except ImportError as e:
            print_error(f"{name} import failed: {e}")
            all_passed = False
    
    # Test optional modules
    try:
        import rembg
        print_success("rembg (optional) imported successfully")
    except ImportError:
        print_warning("rembg not installed (optional for advanced bg removal)")
    
    return all_passed

def test_ai_editor_import():
    """Test if project modules can be imported"""
    print_header("TESTING PROJECT MODULES")
    
    try:
        from ai_image_editor import AiImageEditor
        print_success("AIImageEditor imported successfully")
        
        from advanced_features import AdvancedAIFeatures
        print_success("AdvancedAIFeatures imported successfully")
        
        return True, AiImageEditor, AdvancedAIFeatures
    except Exception as e:
        print_error(f"Failed to import project modules: {e}")
        traceback.print_exc()
        return False, None, None

def test_basic_initialization(AIImageEditor, AdvancedAIFeatures):
    """Test basic class initialization"""
    print_header("TESTING CLASS INITIALIZATION")
    
    try:
        editor = AIImageEditor()
        print_success("AIImageEditor initialized")
        
        ai_features = AdvancedAIFeatures()
        print_success("AdvancedAIFeatures initialized")
        
        return True, editor, ai_features
    except Exception as e:
        print_error(f"Initialization failed: {e}")
        traceback.print_exc()
        return False, None, None

def test_image_loading(editor):
    """Test image loading"""
    print_header("TESTING IMAGE LOADING")
    
    if not os.path.exists('test_image.jpg'):
        create_test_image()
    
    try:
        editor.load_image('test_image.jpg')
        if editor.current_image is not None:
            print_success(f"Image loaded: {editor.current_image.shape}")
            return True
        else:
            print_error("Image loaded but current_image is None")
            return False
    except Exception as e:
        print_error(f"Image loading failed: {e}")
        traceback.print_exc()
        return False

def safe_test(test_name, test_func, *args):
    """Safely run a test and catch all errors"""
    try:
        print_info(f"Testing {test_name}...")
        result = test_func(*args)
        if result is not None:
            print_success(f"{test_name} passed")
            return True, result
        else:
            print_warning(f"{test_name} returned None")
            return True, None
    except Exception as e:
        print_error(f"{test_name} failed: {str(e)}")
        print_error(f"Error type: {type(e).__name__}")
        traceback.print_exc()
        return False, None

def test_basic_filters(editor):
    """Test all basic filters"""
    print_header("TESTING BASIC FILTERS")
    
    tests = {
        "Gaussian Blur": lambda: editor.apply_gaussian_blur(15),
        "Sharpen": lambda: editor.apply_sharpen(),
        "Edge Detection (Canny)": lambda: editor.apply_edge_detection('canny'),
        "Edge Detection (Sobel)": lambda: editor.apply_edge_detection('sobel'),
        "Denoise": lambda: editor.denoise_image(10)
    }
    
    results = {}
    for name, func in tests.items():
        success, result = safe_test(name, func)
        results[name] = success
        if success and result is not None:
            # Save result
            filename = f"test_{name.replace(' ', '_').lower()}.jpg"
            try:
                if result.ndim == 2:
                    cv2.imwrite(filename, result)
                else:
                    cv2.imwrite(filename, cv2.cvtColor(result, cv2.COLOR_RGB2BGR))
                print_info(f"Saved: {filename}")
            except:
                pass
        editor.undo()
    
    return results

def test_artistic_filters(editor):
    """Test artistic filters"""
    print_header("TESTING ARTISTIC FILTERS")
    
    tests = {
        "Cartoon": lambda: editor.apply_artistic_filter('cartoon'),
        "Pencil Sketch": lambda: editor.apply_artistic_filter('pencil_sketch'),
        "Sepia": lambda: editor.apply_artistic_filter('sepia')
    }
    
    results = {}
    for name, func in tests.items():
        success, result = safe_test(name, func)
        results[name] = success
        if success and result is not None:
            filename = f"test_{name.replace(' ', '_').lower()}.jpg"
            try:
                cv2.imwrite(filename, cv2.cvtColor(result, cv2.COLOR_RGB2BGR))
                print_info(f"Saved: {filename}")
            except:
                pass
        editor.undo()
    
    return results

def test_ai_features(ai_features, editor):
    """Test AI features"""
    print_header("TESTING AI FEATURES")
    
    results = {}
    
    # Test Style Transfer
    styles = ['mosaic', 'impressionist', 'abstract']
    for style in styles:
        success, result = safe_test(
            f"Style Transfer ({style})",
            ai_features.apply_style_transfer,
            editor.current_image,
            style
        )
        results[f"Style_{style}"] = success
        if success and result is not None:
            filename = f"test_style_{style}.jpg"
            try:
                cv2.imwrite(filename, cv2.cvtColor(result, cv2.COLOR_RGB2BGR))
            except:
                pass
    
    # Test Face Detection
    success, faces = safe_test(
        "Face Detection",
        ai_features.detect_faces,
        editor.current_image
    )
    results["Face Detection"] = success
    if success:
        print_info(f"Detected {len(faces)} face(s)")
    
    # Test Super Resolution
    success, result = safe_test(
        "Super Resolution",
        ai_features.upscale_image,
        editor.current_image,
        2
    )
    results["Super Resolution"] = success
    
    # Test HDR
    success, result = safe_test(
        "HDR Effect",
        ai_features.create_hdr_effect,
        editor.current_image
    )
    results["HDR"] = success
    
    # Test Beauty Filter
    success, result = safe_test(
        "Beauty Filter",
        ai_features.apply_beauty_filter,
        editor.current_image,
        0.5
    )
    results["Beauty Filter"] = success
    
    return results

def test_color_adjustments(editor):
    """Test color adjustment features"""
    print_header("TESTING COLOR ADJUSTMENTS")
    
    tests = {
        "Saturation": lambda: editor.adjust_saturation(1.5),
        "Hue": lambda: editor.adjust_hue(30)
    }
    
    results = {}
    for name, func in tests.items():
        success, result = safe_test(name, func)
        results[name] = success
        editor.undo()
    
    return results

def test_transformations(editor):
    """Test geometric transformations"""
    print_header("TESTING TRANSFORMATIONS")
    
    tests = {
        "Rotate": lambda: editor.rotate_image(45),
        "Flip Horizontal": lambda: editor.flip_image('horizontal'),
        "Flip Vertical": lambda: editor.flip_image('vertical'),
        "Resize": lambda: editor.resize_image(300, 200)
    }
    
    results = {}
    for name, func in tests.items():
        success, result = safe_test(name, func)
        results[name] = success
        editor.undo()
    
    return results

def test_segmentation(editor):
    """Test image segmentation"""
    print_header("TESTING IMAGE SEGMENTATION")
    
    success, result = safe_test(
        "K-means Segmentation",
        editor.segment_image,
        5
    )
    
    if success and result is not None:
        try:
            cv2.imwrite("test_segmentation.jpg", cv2.cvtColor(result, cv2.COLOR_RGB2BGR))
            print_info("Saved: test_segmentation.jpg")
        except:
            pass
    
    editor.undo()
    return {"Segmentation": success}

def generate_test_report(all_results):
    """Generate comprehensive test report"""
    print_header("TEST REPORT SUMMARY")
    
    total_tests = 0
    passed_tests = 0
    failed_tests = 0
    
    for category, results in all_results.items():
        print(f"\n{Colors.BOLD}{category}:{Colors.RESET}")
        for test, passed in results.items():
            total_tests += 1
            if passed:
                passed_tests += 1
                print_success(test)
            else:
                failed_tests += 1
                print_error(test)
    
    print(f"\n{Colors.BOLD}Overall Results:{Colors.RESET}")
    print(f"Total Tests: {total_tests}")
    print(f"{Colors.GREEN}Passed: {passed_tests}{Colors.RESET}")
    print(f"{Colors.RED}Failed: {failed_tests}{Colors.RESET}")
    
    success_rate = (passed_tests / total_tests * 100) if total_tests > 0 else 0
    print(f"\nSuccess Rate: {success_rate:.1f}%")
    
    if success_rate >= 90:
        print(f"\n{Colors.GREEN}{Colors.BOLD}🎉 EXCELLENT! Your project is working great!{Colors.RESET}")
    elif success_rate >= 70:
        print(f"\n{Colors.YELLOW}{Colors.BOLD}👍 GOOD! Most features are working.{Colors.RESET}")
    else:
        print(f"\n{Colors.RED}{Colors.BOLD}⚠️ NEEDS WORK! Several issues need fixing.{Colors.RESET}")
    
    # Save report to file
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_file = f"test_report_{timestamp}.txt"
    
    with open(report_file, 'w') as f:
        f.write("AI IMAGE EDITOR - TEST REPORT\n")
        f.write("="*70 + "\n\n")
        f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Total Tests: {total_tests}\n")
        f.write(f"Passed: {passed_tests}\n")
        f.write(f"Failed: {failed_tests}\n")
        f.write(f"Success Rate: {success_rate:.1f}%\n\n")
        
        for category, results in all_results.items():
            f.write(f"\n{category}:\n")
            for test, passed in results.items():
                status = "PASS" if passed else "FAIL"
                f.write(f"  [{status}] {test}\n")
    
    print_info(f"\nDetailed report saved to: {report_file}")

def main():
    """Main test runner"""
    print(f"\n{Colors.BOLD}{Colors.BLUE}")
    print("╔" + "="*68 + "╗")
    print("║" + " "*15 + "AI IMAGE EDITOR - DEBUG & TEST SUITE" + " "*17 + "║")
    print("╚" + "="*68 + "╝")
    print(Colors.RESET)
    
    # Test 1: Module Imports
    if not test_import_modules():
        print_error("\nCritical: Some required modules are missing!")
        print_info("Install missing modules with: pip install -r requirements.txt")
        return
    
    # Test 2: Project Module Imports
    success, AIImageEditor, AdvancedAIFeatures = test_ai_editor_import()
    if not success:
        print_error("\nCritical: Cannot import project modules!")
        print_info("Make sure ai_image_editor.py and advanced_features.py are in the same directory")
        return
    
    # Test 3: Class Initialization
    success, editor, ai_features = test_basic_initialization(AIImageEditor, AdvancedAIFeatures)
    if not success:
        print_error("\nCritical: Cannot initialize classes!")
        return
    
    # Test 4: Image Loading
    if not test_image_loading(editor):
        print_error("\nCritical: Cannot load images!")
        return
    
    # Create output directory
    if not os.path.exists('test_outputs'):
        os.makedirs('test_outputs')
        print_info("Created test_outputs directory")
    
    os.chdir('test_outputs')
    
    # Run all feature tests
    all_results = {}
    
    all_results["Basic Filters"] = test_basic_filters(editor)
    editor.load_image('../test_image.jpg')  # Reload
    
    all_results["Artistic Filters"] = test_artistic_filters(editor)
    editor.load_image('../test_image.jpg')
    
    all_results["AI Features"] = test_ai_features(ai_features, editor)
    editor.load_image('../test_image.jpg')
    
    all_results["Color Adjustments"] = test_color_adjustments(editor)
    editor.load_image('../test_image.jpg')
    
    all_results["Transformations"] = test_transformations(editor)
    editor.load_image('../test_image.jpg')
    
    all_results["Segmentation"] = test_segmentation(editor)
    
    os.chdir('..')
    
    # Generate Report
    generate_test_report(all_results)
    
    print_header("NEXT STEPS")
    print_info("1. Check test_outputs/ folder for result images")
    print_info("2. Review the test report file")
    print_info("3. Fix any failed tests")
    print_info("4. Run Streamlit app: streamlit run app.py")
    print()

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print(f"\n\n{Colors.YELLOW}Test interrupted by user{Colors.RESET}")
    except Exception as e:
        print(f"\n{Colors.RED}Critical error: {e}{Colors.RESET}")
        traceback.print_exc()