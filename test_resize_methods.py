"""
FILE NAME: test_resize_methods.py
Compare ALL resize methods to find which matches training

Usage:
    python test_resize_methods.py test-image2.jpeg
"""

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import cv2
import sys


def test_with_resize_method(image_path, model, resize_method_name, resize_func):
    """Test with a specific resize method"""
    
    img = Image.open(image_path)
    
    if img.mode != 'L':
        img = img.convert('L')
    
    # Apply specific resize method
    img_resized = resize_func(img)
    
    # To numpy and normalize
    img_array = np.array(img_resized) / 255.0
    
    # To tensor
    img_tensor = torch.FloatTensor(img_array).unsqueeze(0).unsqueeze(0)
    
    # Inference
    model.eval()
    with torch.no_grad():
        output = model(img_tensor)
        prob = F.softmax(output, dim=1)
        
        real_prob = prob[0, 0].item()
        fake_prob = prob[0, 1].item()
        pred_class = torch.argmax(prob, dim=1).item()
    
    prediction = "REAL" if pred_class == 0 else "FAKE"
    
    return {
        'method': resize_method_name,
        'real_prob': real_prob,
        'fake_prob': fake_prob,
        'prediction': prediction
    }


def main():
    if len(sys.argv) < 2:
        print("Usage: python test_resize_methods.py <image_path>")
        sys.exit(1)
    
    image_path = sys.argv[1]
    
    print("=" * 80)
    print("🔬 TESTING ALL RESIZE METHODS")
    print("=" * 80)
    print(f"\nImage: {image_path}\n")
    
    # Load model
    from Fractal_CNN import FractalCNN
    
    MODEL_PATH = r"C:\Generalizable AI-Generated Image Detection Based on Fractal Self-Similarity in the Spectrum\FractalCNN-ImageDetection\fractal_cnn_80000imgs_0.7432.pth"
    
    model = FractalCNN(num_fractal_levels=3, hidden_channels=32, num_classes=2)
    model.load_state_dict(torch.load(MODEL_PATH, map_location='cpu'))
    model.eval()
    print("✅ Model loaded\n")
    
    # Define all resize methods to test
    resize_methods = {
        'PIL Default (no param)': lambda img: img.resize((256, 256)),
        'PIL NEAREST': lambda img: img.resize((256, 256), Image.Resampling.NEAREST),
        'PIL BOX': lambda img: img.resize((256, 256), Image.Resampling.BOX),
        'PIL BILINEAR': lambda img: img.resize((256, 256), Image.Resampling.BILINEAR),
        'PIL HAMMING': lambda img: img.resize((256, 256), Image.Resampling.HAMMING),
        'PIL BICUBIC': lambda img: img.resize((256, 256), Image.Resampling.BICUBIC),
        'PIL LANCZOS': lambda img: img.resize((256, 256), Image.Resampling.LANCZOS),
        'cv2 NEAREST': lambda img: Image.fromarray(cv2.resize(np.array(img), (256, 256), interpolation=cv2.INTER_NEAREST)),
        'cv2 LINEAR': lambda img: Image.fromarray(cv2.resize(np.array(img), (256, 256), interpolation=cv2.INTER_LINEAR)),
        'cv2 CUBIC': lambda img: Image.fromarray(cv2.resize(np.array(img), (256, 256), interpolation=cv2.INTER_CUBIC)),
        'cv2 LANCZOS4': lambda img: Image.fromarray(cv2.resize(np.array(img), (256, 256), interpolation=cv2.INTER_LANCZOS4)),
    }
    
    # Test all methods
    print("Testing all resize methods...")
    print("-" * 80)
    
    results = []
    for method_name, resize_func in resize_methods.items():
        try:
            result = test_with_resize_method(image_path, model, method_name, resize_func)
            results.append(result)
        except Exception as e:
            print(f"❌ {method_name}: Error - {e}")
    
    # Display results
    print("\n" + "=" * 80)
    print("📊 RESULTS")
    print("=" * 80)
    print(f"\n{'Method':<25} {'Prediction':<10} {'Real %':<10} {'Fake %':<10}")
    print("-" * 80)
    
    for r in results:
        print(f"{r['method']:<25} {r['prediction']:<10} {r['real_prob']*100:>6.1f}%   {r['fake_prob']*100:>6.1f}%")
    
    # Analysis
    print("\n" + "=" * 80)
    print("📈 ANALYSIS")
    print("=" * 80)
    
    # Group by prediction
    real_predictions = [r for r in results if r['prediction'] == 'REAL']
    fake_predictions = [r for r in results if r['prediction'] == 'FAKE']
    
    print(f"\nMethods predicting REAL: {len(real_predictions)}")
    for r in real_predictions:
        print(f"  • {r['method']:<25} Fake: {r['fake_prob']*100:.1f}%")
    
    print(f"\nMethods predicting FAKE: {len(fake_predictions)}")
    for r in fake_predictions:
        print(f"  • {r['method']:<25} Fake: {r['fake_prob']*100:.1f}%")
    
    # Find training method (most likely LANCZOS)
    print("\n" + "=" * 80)
    print("🎯 RECOMMENDATION")
    print("=" * 80)
    
    print("\nYour training script uses:")
    print("  img.resize((256, 256), Image.Resampling.LANCZOS)")
    
    lanczos_result = next((r for r in results if r['method'] == 'PIL LANCZOS'), None)
    if lanczos_result:
        print(f"\nPIL LANCZOS prediction: {lanczos_result['prediction']}")
        print(f"  Real: {lanczos_result['real_prob']*100:.1f}%")
        print(f"  Fake: {lanczos_result['fake_prob']*100:.1f}%")
        print("\n✅ This is the CORRECT method to use everywhere!")
    
    # Compare with your current methods
    default_result = next((r for r in results if r['method'] == 'PIL Default (no param)'), None)
    cv2_linear_result = next((r for r in results if r['method'] == 'cv2 LINEAR'), None)
    
    print("\n" + "=" * 80)
    print("⚠️  YOUR CURRENT METHODS")
    print("=" * 80)
    
    if default_result:
        print(f"\nStandalone test (no resampling param):")
        print(f"  Prediction: {default_result['prediction']}")
        print(f"  Fake: {default_result['fake_prob']*100:.1f}%")
        if default_result['prediction'] != lanczos_result['prediction']:
            print("  ❌ DIFFERENT from LANCZOS!")
    
    if cv2_linear_result:
        print(f"\nAPI (cv2.resize default):")
        print(f"  Prediction: {cv2_linear_result['prediction']}")
        print(f"  Fake: {cv2_linear_result['fake_prob']*100:.1f}%")
        if cv2_linear_result['prediction'] != lanczos_result['prediction']:
            print("  ❌ DIFFERENT from LANCZOS!")
    
    print("\n" + "=" * 80)
    print("✅ FIX: Use Image.Resampling.LANCZOS everywhere!")
    print("=" * 80)
    print()


if __name__ == "__main__":
    main()