import cv2
import numpy as np
import requests
import json
import os
import datetime
from config import OPENROUTER_API_KEY, MODEL, CONFIDENCE_THRESHOLD, OUTPUT_FOLDER

def create_output_folder():
    if not os.path.exists(OUTPUT_FOLDER):
        os.makedirs(OUTPUT_FOLDER)

def detect_defects(image_path):
    """Detect defects in image using OpenCV"""
    image = cv2.imread(image_path)
    if image is None:
        return None, "Image not found"
    
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    defects = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area > 500:
            x, y, w, h = cv2.boundingRect(contour)
            defects.append({
                "location": f"x:{x}, y:{y}",
                "size": f"{w}x{h} pixels",
                "area": area
            })
            cv2.rectangle(image, (x, y), (x+w, y+h), (0, 0, 255), 2)
    
    result_path = os.path.join(OUTPUT_FOLDER, "detected_" + os.path.basename(image_path))
    cv2.imwrite(result_path, image)
    
    return defects, result_path

def generate_report(image_path, defects):
    """Generate AI defect report using OpenRouter LLM"""
    if not defects:
        defect_summary = "No significant defects detected."
    else:
        defect_summary = f"Found {len(defects)} potential defects: " + str(defects)
    
    prompt = f"""You are a quality inspection AI for an industrial manufacturing line.
    
Image analyzed: {image_path}
Detection results: {defect_summary}

Generate a professional quality inspection report with:
1. Executive Summary
2. Defect Analysis
3. Severity Assessment (Low/Medium/High)
4. Recommended Actions
5. Pass/Fail Decision

Keep it concise and professional."""

    response = requests.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type": "application/json"
        },
        json={
            "model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 500
        }
    )
    
    if response.status_code == 200:
        return response.json()["choices"][0]["message"]["content"]
    else:
        return f"Report generation failed: {response.status_code}"

def save_report(image_path, defects, ai_report):
    """Save inspection report to file"""
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = os.path.join(OUTPUT_FOLDER, f"report_{timestamp}.txt")
    
    with open(report_path, "w") as f:
        f.write("=" * 50 + "\n")
        f.write("AI QUALITY INSPECTION REPORT\n")
        f.write("=" * 50 + "\n")
        f.write(f"Date: {datetime.datetime.now()}\n")
        f.write(f"Image: {image_path}\n")
        f.write(f"Defects Found: {len(defects)}\n")
        f.write("-" * 50 + "\n")
        f.write(ai_report)
        f.write("\n" + "=" * 50 + "\n")
    
    return report_path

def inspect(image_path):
    """Main inspection function"""
    print(f"\n🔍 Inspecting: {image_path}")
    create_output_folder()
    
    print("Running defect detection...")
    defects, result_path = detect_defects(image_path)
    
    if defects is None:
        print("❌ Error: Could not load image")
        return
    
    print(f"✅ Detection complete. Found {len(defects)} potential defects.")
    print("Generating AI report...")
    
    ai_report = generate_report(image_path, defects)
    report_path = save_report(image_path, defects, ai_report)
    
    print("\n" + "=" * 50)
    print("INSPECTION COMPLETE")
    print("=" * 50)
    print(ai_report)
    print(f"\n📄 Report saved: {report_path}")
    print(f"🖼️  Annotated image: {result_path}")

if __name__ == "__main__":
    # Test with a sample image
    import sys
    if len(sys.argv) > 1:
        inspect(sys.argv[1])
    else:
        print("Usage: python3 main.py <image_path>")
        print("Example: python3 main.py sample.jpg")