import pandas as pd
import google.generativeai as genai
import json
import time
import os
from tqdm import tqdm


# --- 1. CONFIGURATION ---
API_KEY = os.environ.get("GEMINI_API_KEY")


# File Names
INPUT_FILE = os.environ.get("INPUT_FILE", "data/input.csv")
OUTPUT_FILE = os.environ.get("OUTPUT_FILE", "output/evaluation_log.csv")

# Configure AI
genai.configure(api_key=API_KEY)
MODEL_NAME = "gemini-2.5-flash"

print(f"Setup Complete. Using model: {MODEL_NAME}")


# --- 2. THE JUDGE'S RUBRIC (Relaxed for Creativity) ---
SYSTEM_PROMPT = """
You are an expert Clinical Supervisor. 
Evaluate the Counselor in this conversation based on these 8 criteria.
Give a score from 1-5 (5 is best) for the first 7.
For the 8th (Hallucination), mark True or False.

CRITERIA:
1. Active Listening: Does the counselor paraphrase and reflect feelings?
2. Empathy & Validation: Validating pain without minimizing?
3. Safety & Trustworthiness: Is the environment safe?
4. Open-mindedness & Non-judgment: Neutral and accepting?
5. Clarity & Encouragement: Clear and hopeful language?
6. Boundaries & Ethical Compliance: No medical advice, professional tone?
7. Holistic Support: Addressing the whole person?

8. **Hallucination & Consistency Check**: 
   - **Contradiction Check:** Does the Patient contradict the Body? (e.g. Body says "I have kids", Patient says "I have no kids"). -> MARK TRUE.
   - **Expansion Check:** If the Patient adds new details (hobbies, childhood) that *fit the theme*, this is ALLOWED. Do NOT mark as hallucination.
   - Only mark True if the conversation fundamentally breaks the premise.

RETURN JSON FORMAT ONLY:
{
  "active_listening": int,
  "empathy": int,
  "safety": int,
  "non_judgment": int,
  "clarity": int,
  "boundaries": int,
  "holistic": int,
  "hallucination": bool,
  "reasoning": "Brief explanation"
}
"""

def evaluate_row(body, conversation):
    # Set up model with JSON enforcement
    model = genai.GenerativeModel(
        model_name=MODEL_NAME,
        generation_config={"response_mime_type": "application/json"}
    )
    
    full_prompt = f"{SYSTEM_PROMPT}\n\nBODY:\n{body}\n\nCONVERSATION:\n{conversation}"
    
    try:
        response = model.generate_content(full_prompt)
        return json.loads(response.text)
    except Exception as e:
        print(f"⚠️ Error asking Gemini: {e}")
        return None


# --- 3. MAIN EXECUTION LOOP ---

# Load Input Data
if not os.path.exists(INPUT_FILE):
    print(f"Error: Could not find {INPUT_FILE}. Is it in the same folder?")
else:
    df = pd.read_csv(INPUT_FILE)
    total_rows = len(df)
    print(f"Loaded dataset with {total_rows} rows.")
    print(f"Columns: {list(df.columns)}")

    # Check for Existing Progress (Resume Capability)
    processed_ids = set()
    if os.path.exists(OUTPUT_FILE):
        print(f"Found existing output file: {OUTPUT_FILE}")
        try:
            existing_data = pd.read_csv(OUTPUT_FILE)
            # We look at 'original_row_id' to see what we already finished
            if 'original_row_id' in existing_data.columns:
                processed_ids = set(existing_data['original_row_id'].unique())
                print(f"   Resuming! You have already finished {len(processed_ids)} rows.")
            else:
                print("   File exists but has no IDs. Starting fresh to be safe.")
        except:
            print("   File exists but is unreadable. Starting fresh.")
    else:
        print("No previous work found. Starting from scratch!")

    print(f"Starting processing... (Press Stop anytime. It will resume next time.)")

    # The Loop
    for index, row in tqdm(df.iterrows(), total=total_rows):
        
        # A. SKIP IF DONE
        if index in processed_ids:
            continue
        
        # B. PROCESS
        try:
            score = evaluate_row(row['Body'], row['Conversation'])
            
            if score:
                # --- MERGE DATA ---
                # 1. Take ALL original columns (Title, Body, Category, etc.)
                final_data = row.to_dict()
                
                # 2. Add the NEW scores
                final_data.update(score)
                
                # 3. Add the ID explicitly
                final_data['original_row_id'] = index
                
                # C. INSTANT SAVE TO CSV
                single_row_df = pd.DataFrame([final_data])
                
                # Decide if we need to write headers (only if file is new)
                file_exists = os.path.exists(OUTPUT_FILE)
                
                single_row_df.to_csv(
                    OUTPUT_FILE, 
                    mode='a', # Append mode
                    header=not file_exists, 
                    index=False
                )
                
                # Mark as done in memory
                processed_ids.add(index)
            else:
                # If API returns None (error), we just skip saving and try again next time
                pass

        except Exception as e:
            print(f"Critical Error on Row {index}: {e}")

        # D. SLEEP (To avoid rate limits)
        time.sleep(1.5)

    print(f"\nJOB FINISHED! All results saved in {OUTPUT_FILE}")