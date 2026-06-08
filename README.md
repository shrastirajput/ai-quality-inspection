# AI Quality Inspection Tool

An AI-powered quality inspection system that combines OpenCV computer vision with Large Language Models (LLM) to automatically detect defects and generate professional inspection reports.

## Built By
Shrasti Rajput — Technical Product Manager | Robotics & IoT | AI-Driven Products

## What It Does
- Detects defects in product images using OpenCV (contour detection, edge analysis)
- Generates professional inspection reports using LLM via OpenRouter API
- Saves annotated images with defect markers
- Outputs timestamped reports with severity assessment and recommendations

## Real-World Background
This project is inspired by my work at Taikisha Engineering, where I led the development of a computer vision-based quality inspection system for an industrial robotics line — reducing defect detection gaps by 30%.

## Tech Stack
- Python 3.12
- OpenCV — computer vision and defect detection
- OpenRouter API — LLM integration for report generation
- NumPy — image processing

## Setup
1. Clone the repo
2. Install dependencies:
   pip install opencv-python requests numpy
3. Add your OpenRouter API key in config.py
4. Run inspection:
   python3 main.py your_image.jpg

## Example Output
- Annotated image with defect bounding boxes
- AI-generated report with severity assessment
- Pass/Fail decision

## Skills Demonstrated
- Computer Vision (OpenCV)
- LLM API Integration
- Python scripting
- AI-powered workflow automation
- Product thinking applied to real industrial problems