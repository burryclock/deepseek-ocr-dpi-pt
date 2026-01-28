DeepSeek OCR A4 Tests 
====================== 
 
This repo contains: 
- test_deepseek_ocr.py: run OCR on real images at multiple DPI. 
- batch_generate_a4_pt6.py: generate A4 PNGs across font sizes and DPI. 
 
Requirements 
----------- 
- Python 3.9+ 
- DeepSeek OCR model files downloaded locally (NOT in repo). 
 
Setup (cross-platform) 
----------------------- 
1) Create a virtual environment: 
   python -m venv .venv 
2) Activate it: 
   - Windows: .venv\Scripts\activate 
   - macOS/Linux: source .venv/bin/activate 
3) Install deps: 
   pip install -r requirements.txt 
   If torch install fails on your platform, install a matching PyTorch build first, then re-run the command. 
 
Configure model path 
-------------------- 
Set DEEPSEEK_OCR_MODEL_DIR to the folder that contains the DeepSeek OCR model files, for example: 
- Windows cmd: set DEEPSEEK_OCR_MODEL_DIR=E:\path\to\model 
- Windows PowerShell: $env:DEEPSEEK_OCR_MODEL_DIR=\"E:\path\to\model\" 
- macOS/Linux: export DEEPSEEK_OCR_MODEL_DIR=/path/to/model 
 
Generate A4 PNGs 
----------------- 
This generates images into outputs/a4_pt5_7_step0p25_png: 
   python batch_generate_a4_pt6.py 
 
Real-image OCR test 
------------------ 
1) Put real PNGs into outputs/docx_images with names that include _{dpi}dpi (e.g., doc_a4_pt6_300dpi.png). 
2) Run: 
   python test_deepseek_ocr.py 
 
Outputs are written to outputs/ and logged in ocr_outputs.txt.
