import io
import re
import torch
from PIL import Image
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from transformers import DonutProcessor, VisionEncoderDecoderModel

# ==============================================================
# ⚙ CONFIGURATION & MODEL LOADING
# ==============================================================
print("📦 Loading Donut model... This may take a few minutes on first run.")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DONUT_MODEL_NAME = "naver-clova-ix/donut-base-finetuned-cord-v2"

processor = DonutProcessor.from_pretrained(DONUT_MODEL_NAME)
model = VisionEncoderDecoderModel.from_pretrained(DONUT_MODEL_NAME).to(DEVICE)
model.eval()

print(f"✅ Donut model loaded successfully on {DEVICE}!\n")

# ==============================================================
# 🧭 HELPER FUNCTIONS (From your script)
# ==============================================================

CATEGORY_GROUPS = {
    "MENU_NAME": ["menu.nm", "menu.sub.nm"],
    "MENU_CNT": ["menu.cnt", "menu.sub.cnt", "menu.num"],
    "MENU_UNITPRICE": ["menu.unitprice", "menu.sub.unitprice"],
    "MENU_TOTAL": ["menu.price", "menu.sub.price", "menu.itemsubtotal"],
    "SUBTOTAL": ["sub_total.subtotal_price", "sub_total.discount_price"],
    "SERVICE_TAX": [
        "sub_total.tax_price",
        "sub_total.service_price",
        "sub_total.othersvc_price",
        "sub_total.etc",
    ],
    "TOTAL": [
        "total.total_price",
        "total.cashprice",
        "total.creditcardprice",
        "total.emoneyprice",
        "total.changeprice",
    ],
    "OTHER": [
        "store.store_name",
        "store.address",
        "payment.time",
        "payment.date",
        "menu.vatyn",
        "menu.etc",
        "etc",
    ],
}

def flatten_json_to_pairs(json_data, parent_key='') -> list[tuple]:
    """
    Flattens the nested JSON output from processor.token2json()
    into a flat list of (key, value) pairs.
    """
    pairs = []
    if isinstance(json_data, dict):
        for k, v in json_data.items():
            new_key = f"{parent_key}.{k}" if parent_key else k
            pairs.extend(flatten_json_to_pairs(v, new_key))
    elif isinstance(json_data, list):
        for item in json_data:
            pairs.extend(flatten_json_to_pairs(item, parent_key))
    elif parent_key: # It's a leaf node (a value)
        pairs.append((parent_key, str(json_data).strip()))
    return pairs

def rule_based_grouping(pairs : list[tuple], category_groups : dict) -> dict :
    """Classify key-value pairs into categories using predefined rules."""
    grouped = {cat: [] for cat in category_groups.keys()}
    for key, value in pairs:
        clean_value = re.sub(r"<\/?s_[^>]+>", "", value).strip() # remove leftover tags
        if not clean_value: # Skip empty values
             continue
             
        placed = False
        for cat, keys in category_groups.items():
            if any(k == key for k in keys): # Use exact key match
                grouped[cat].append(clean_value) # only store clean value
                placed = True
                break
        if not placed:
            # Fallback for keys not explicitly in groups
            if any(key.startswith(k_root) for k_root in ["store.", "payment.", "menu.", "sub_total.", "total."]):
                 grouped["OTHER"].append(f"({key}: {clean_value})") # Add context
            else:
                 grouped["OTHER"].append(clean_value)
    return grouped


# ==============================================================
# 📦 FastAPI APP
# ==============================================================
app = FastAPI(
    title="Donut CORD-v2 API",
    description="API for extracting and classifying receipt data using Donut and custom rules.",
)

# ⬇ THIS IS THE CORRECT LOCATION FOR YOUR CORS BLOCK ⬇
# ----------------------------------------------------
# Define the "origins" (your web app's address)
# that are allowed to make requests.

origins = [
    "http://localhost",
    "http://localhost:3000",  # Example: If your web app runs on port 3000
    "http://127.0.0.1:3000",
    # Add your web app's production URL here when you deploy
    # e.g., "https://my-awesome-app.com"
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,  # Which origins are allowed
    allow_credentials=True,
    allow_methods=["*"],  # Allow all methods (GET, POST, etc.)
    allow_headers=["*"],  # Allow all headers
)
# ----------------------------------------------------


@app.get("/")
def read_root():
    return {"message": "Donut API with rule-based grouping is running. POST to /extract/ to process a receipt."}


@app.post("/extract/")
async def extract_receipt_data(file: UploadFile = File(...)):
    """
    Receives a receipt image, processes it with Donut,
    flattens and groups the data using your custom rules,
    and returns the structured JSON.
    """
    try:
        # 1. Read the uploaded image file
        print("Receiving image...")
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")

        # 2. Prepare image and task prompt for the model
        task_prompt = "<s_cord-v2>" # Use the correct prompt
        
        decoder_input_ids = processor.tokenizer(
            task_prompt, add_special_tokens=False, return_tensors="pt"
        ).input_ids.to(DEVICE)
        
        pixel_values = processor(image, return_tensors="pt").pixel_values.to(DEVICE)

        # 3. Generate the output from the model
        print("Running model inference...")
        with torch.no_grad():
            outputs = model.generate(
                pixel_values,
                decoder_input_ids=decoder_input_ids,
                max_length=model.decoder.config.max_position_embeddings,
                pad_token_id=processor.tokenizer.pad_token_id,
                eos_token_id=processor.tokenizer.eos_token_id,
                use_cache=True,
                bad_words_ids=[[processor.tokenizer.unk_token_id]],
                return_dict_in_generate=True,
            )

        # 4. Decode and parse using the processor's built-in methods
        print("Parsing model output...")
        sequence = processor.batch_decode(outputs.sequences)[0]
        sequence = sequence.replace(processor.tokenizer.eos_token, "").replace(
            processor.tokenizer.pad_token, ""
        ).replace(task_prompt, "").strip()
        
        parsed_json = processor.token2json(sequence)

        # 5. Apply your custom rule-based grouping
        print("Applying rule-based grouping...")
        pairs = flatten_json_to_pairs(parsed_json)
        grouped_results = rule_based_grouping(pairs, CATEGORY_GROUPS)
        
        print("Done. Returning response.")
        
        # Return both the "raw" JSON and your new grouped data
        return {
            "status": "success", 
            "raw_json_output": parsed_json,
            "grouped_data": grouped_results
        }

    except Exception as e:
        print(f"Error during extraction: {e}")
        return {"status": "error", "message": str(e)}