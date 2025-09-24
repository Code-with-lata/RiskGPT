import os
import re
import json
import pdfplumber
import easyocr
import base64
import tempfile
import google.generativeai as genai
from dotenv import load_dotenv
from flask import Flask, request, jsonify
import functions_framework


# Load environment variables from .env file
load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise RuntimeError("GEMINI_API_KEY not set")

genai.configure(api_key=API_KEY)
MODEL_NAME = "gemini-1.5-flash"

# Extract text from PDF
def extract_text_from_pdf(file_path):
    text = ""
    with pdfplumber.open(file_path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text() or ""
            text += page_text + "\n"
    return text

def extract_text_from_image(file_path):
    reader = easyocr.Reader(['en', 'hi'])
    result = reader.readtext(file_path, detail=0)
    return "\n".join(result)

def clean_extracted_text(raw_text):
    text = re.sub(r"[^a-zA-Z0-9:/\-\s₹,.\@]", " ", raw_text)  # keep digits, letters, symbols
    text = re.sub(r"\s+", " ", text).strip()
    return text

# Generate RiskGPT JSON report
def generate_risk_report(input_text):
    cleaned_text = clean_extracted_text(input_text)
    model = genai.GenerativeModel(MODEL_NAME)
    prompt = f"""
You are RiskGPT, a specialized AI for Banking, Financial Services, and Insurance (BFSI). 

Task:
- Analyze the applicant's financial data provided below.
- Perform the following key features: 
1. **Credit Analysis**: Assess financial health and repayment capacity.  
2. **Fraud Detection**: Identify potential red flags or suspicious activities in the financial documents or patterns that may indicate fraud. List these as clearly labeled "fraud_flags". 
3. **Risk Scoring**: Assess overall lending risk using all available information. Provide a concise risk level (e.g., Low, Moderate, High) with reasoning.  
4. **Document Verification**: Validate consistency and authenticity of provided documents like bank statements, PAN, Aadhaar, or GST returns. Highlight inconsistencies if any.    
5. Loan Recommendation → Provide a **personalized recommendation** (2-3 sentences) that clearly references the applicant's credit score, income vs expenses, and loan request. 

**Important Instructions:**  
- Analyze all financial data and documents carefully before responding.  
- Provide actionable insights and clear reasoning for each recommendation.  
- Avoid generic responses; be precise, professional, and concise. 

Rules:   
- Provide outputs useful for Loan Processing, Risk Assessment, Fraud Prevention, Compliance Checking.
- Return Output strictly in valid JSON format:
- All list-type fields must be JSON arrays of strings without numeric keys. 
- Do not add indexes like "0:", "1:". 

Applicant Data:
{cleaned_text}

JSON format:
   {{
     "credit_score": number,
     "risk_factors": [<list of key factors affecting risk>],
     "fraud_flags": [<list of detected fraud flags>],
     "risk_level": "Low/Medium/High",
     "loan_recommendation": "string"
   }}
"""
    response = model.generate_content([prompt])
   
    raw_json = response.text.strip() if response and response.text else "{}"
    # Remove accidental code fences
    clean_json = raw_json.replace("```json", "").replace("```", "").strip()

    # Parse JSON safely
    try:
        parsed_json = json.loads(clean_json)
    except:
        parsed_json = {"error": "JSON parse failed", "raw_response": clean_json}

    return parsed_json

# ----------- Cloud Function -----------
@functions_framework.http
def riskgpt(request):
    """
    HTTP Cloud Function to generate RiskGPT JSON report.
    Accepts JSON POST requests:
    {
        "text": "Applicant details here",
        "file": "base64 encoded PDF/IMAGE content",
        "file_type": "pdf/png/jpg/jpeg"
    }
    """
    if request.method != "POST":
            return jsonify({"error": "Only POST requests are allowed"}), 405

    try:
        extracted_text = ""

        # Case 1: JSON input
        if request.is_json:
            data = request.get_json(silent=True)
            if not data:
                return jsonify({"error": "Invalid JSON payload"}), 400

            # If text is provided
            if "text" in data and data["text"].strip():
                extracted_text = data["text"]
    
            # If file is provided
            elif "file" in data and "file_type" in data:
                try:
                    file_content = base64.b64decode(data["file"])
                except Exception:
                    return jsonify({"error": "Base64 decoding failed"}), 400
                
                file_ext = data["file_type"].lower()
                with tempfile.NamedTemporaryFile(delete=False, suffix=f".{file_ext}") as temp_file:
                    temp_file.write(file_content)
                    temp_file_path = temp_file.name
    
                if file_ext == "pdf":
                    extracted_text = extract_text_from_pdf(temp_file_path)
                else:
                    extracted_text = extract_text_from_image(temp_file_path)
    
                os.remove(temp_file_path)

        #  Case 2: Direct file upload (multipart/form-data)
        elif "file" in request.files:
            file = request.files["file"]

            with tempfile.NamedTemporaryFile(delete=False) as tmp:
                file.save(tmp.name)
                file_path = tmp.name

            if file.filename.lower().endswith(".pdf"):
                extracted_text = extract_text_from_pdf(file_path)
            else:
                extracted_text = extract_text_from_image(file_path)

            os.remove(file_path)

        # Case 3: Plain text input
        if not extracted_text:
            try:
                raw_text = request.data.decode("utf-8").strip()
                if raw_text:
                    extracted_text = raw_text
            except Exception:
                pass 

        # If still empty → error
        if not extracted_text:
            return jsonify({"error": "No text or file provided"}), 400

        # Generate RiskGPT report
        report = generate_risk_report(extracted_text)
        return jsonify(report)

    except Exception as e:
        return jsonify({"error": str(e)}), 500

