import pytesseract
from pdf2image import convert_from_path
from PIL import Image
import google.generativeai as genai
import os
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score, confusion_matrix

# Configure your Google Generative AI API key
API_KEY = "YOUR_API_KEY_HERE"
genai.configure(api_key=API_KEY)
os.environ["GOOGLE_API_KEY"] = API_KEY

def extract_text_from_file(file_path):
    """
    Extract text from a PDF or image file using OCR.
    """
    extracted_text = ""
    if file_path.lower().endswith('.pdf'):
        images = convert_from_path(file_path)
        for img in images:
            extracted_text += pytesseract.image_to_string(img, lang='eng') + "\n"
    else:
        img = Image.open(file_path)
        extracted_text = pytesseract.image_to_string(img, lang='eng')
    return extracted_text

# Prompt for Google Generative AI model to extract invoice details
prompt = """
Extract the following details from the provided invoice text:

- Company Name
- Invoice Number
- Invoice Date
- Subtotal: If itemized costs are present, calculate the sum
- Total Amount
- Tax Amount
- Due Date
- Discount Amount
- Item Details: For each item, extract description, quantity, and unit price.
"""

# -------------------------------------------
# File path for input image or PDF (use raw string for Windows paths)
# -------------------------------------------
file_path = r"C:\Users\charu\OneDrive\Desktop\Liqmind\invoice01.jpg"  # Change to your local path

# -------------------------------------------
# Extract text from file
# -------------------------------------------
extracted_text = extract_text_from_file(file_path)

# -------------------------------------------
# Generate response using Google Generative AI
# -------------------------------------------
model = genai.GenerativeModel('gemini-1.5-flash')
response = model.generate_content(
    prompt=extracted_text + "\n" + prompt
)
print("Extracted Invoice Details:\n", response.text)

# -------------------------------------------
# Load data for evaluation
# -------------------------------------------
def load_data():
    ground_truth_df = pd.read_csv("original_data.csv")  # local CSV with true invoice data
    predicted_df = pd.read_csv("extracted_data.csv")    # local CSV with extracted data from model
    return ground_truth_df, predicted_df

# -------------------------------------------
# Calculate metrics
# -------------------------------------------
def calculate_metrics(ground_truth_df, predicted_df):
    fields = ["company name", "invoice number", "invoice date", "subtotal", "total amount", "tax amount", "due date"]
    merged_df = pd.merge(
        ground_truth_df, predicted_df,
        on="invoice number",
        suffixes=('_ground_truth', '_predicted'),
        how='outer'
    ).fillna('')

    binary_true = []
    binary_pred = []

    for field in fields:
        gt_col = field + '_ground_truth'
        pred_col = field + '_predicted'

        if gt_col in merged_df.columns and pred_col in merged_df.columns:
            # Normalize strings: lowercase and strip spaces
            gt_values = merged_df[gt_col].astype(str).str.lower().str.strip()
            pred_values = merged_df[pred_col].astype(str).str.lower().str.strip()

            # Binary: 1 if prediction matches ground truth else 0
            binary_true_field = (gt_values == pred_values).astype(int)

            # Here binary_pred_field is what model predicted presence (1) or absence (0)
            # For this example, treat all predictions as positive (1) if non-empty
            binary_pred_field = (pred_values != '').astype(int)

            binary_true.extend(binary_true_field)
            binary_pred.extend(binary_pred_field)

    precision = precision_score(binary_true, binary_pred, zero_division=1)
    recall = recall_score(binary_true, binary_pred, zero_division=1)
    f1 = f1_score(binary_true, binary_pred, zero_division=1)
    accuracy = accuracy_score(binary_true, binary_pred)
    conf_matrix = confusion_matrix(binary_true, binary_pred)

    return precision, recall, f1, accuracy, conf_matrix

# -------------------------------------------
# Score calculations
# -------------------------------------------
def calculate_qag_score(precision, recall, f1, accuracy):
    return round((precision * 0.5 + accuracy * 0.5) * 100, 2)

def calculate_prometheus_score(accuracy, f1, recall, precision):
    return round(((accuracy * 0.3) + (f1 * 0.2) + (recall * 0.2) +
                  (precision * 0.2) + (1.0 * 0.1)) * 100, 2)

def calculate_geval_score(accuracy, f1, recall, precision, response_time):
    normalized_rt = 1.0 if response_time <= 2 else max(0, 2 / response_time)
    return round(((accuracy * 0.3) + (f1 * 0.2) + (recall * 0.2) +
                  (precision * 0.2) + (normalized_rt * 0.1)) * 100, 2)

def calculate_gpt_score(accuracy, recall, precision, f1, response_time):
    normalized_rt = 1.0 if response_time <= 2 else max(0, 2 / response_time)
    return round(((accuracy * 0.3) + (recall * 0.25) + (precision * 0.2) +
                  (f1 * 0.15) + (normalized_rt * 0.1)) * 100, 2)

# -------------------------------------------
# Main function
# -------------------------------------------
def main():
    ground_truth_df, predicted_df = load_data()
    precision, recall, f1, accuracy, conf_matrix = calculate_metrics(ground_truth_df, predicted_df)

    print(f"Precision: {precision}")
    print(f"Recall: {recall}")
    print(f"F1-Score: {f1}")
    print(f"Accuracy: {accuracy}")
    print(f"Confusion Matrix:\n{conf_matrix}")

    print(f"QAG Score: {calculate_qag_score(precision, recall, f1, accuracy)}")
    print(f"Prometheus Score: {calculate_prometheus_score(accuracy, f1, recall, precision)}")

    response_time = 2.5  # example response time in seconds
    print(f"GEval Score: {calculate_geval_score(accuracy, f1, recall, precision, response_time)}")
    print(f"GPT Score: {calculate_gpt_score(accuracy, recall, precision, f1, response_time)}")

if _name_ == "_main_":
    main()
