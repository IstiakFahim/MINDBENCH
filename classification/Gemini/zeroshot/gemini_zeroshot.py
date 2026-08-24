import os
import json
import pandas as pd
import re
import random
import numpy as np
from tqdm import tqdm
import google.generativeai as genai
import time

# ============================================================
# --- 1. SEEDING & AUTH ---
# ============================================================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
genai.configure(api_key=GEMINI_API_KEY)

MODEL_NAME = "gemini-2.5-flash"
INPUT_JSON = os.environ.get("INPUT_JSON", "data/input.json")
OUTPUT_CSV = "gemini_zeroshot_results.csv"

# ============================================================
# --- 2. THE GOLD STANDARD LISTS ---
# ============================================================
CAT_LIST = [
    "Personality Disorders", "Mood Disorders", "Anxiety Disorders", "Sleep Disorders",
    "Obsessive-Compulsive & Related Disorders", "Eating Disorders", "Neurodevelopmental Disorders",
    "Functional Context", "Non-Clinical Noise",
    "Trauma & Stressor-Related Disorders", "Schizophrenia Spectrum & Psychotic Disorders",
    "Substance-Related & Addictive Disorders", "Taxonomy Gap", "Special Handling / Crisis"
]

SUB_LIST = [
    "Insomnia Spectrum", "Bipolar Disorders", "Depressive Disorders", "Functional Context",
    "Ocd Spectrum", "Restrictive/Compensatory Disorders", "Cluster A (Odd/Eccentric)",
    "Cluster C (Anxious/Fearful)", "Non-Clinical Noise", "Panic Disorders", "Phobias",
    "Cluster B (Dramatic/Emotional)", "Psychotic Disorders", "Ptsd Spectrum", "Taxonomy Gap",
    "Adhd", "Generalized Anxiety Disorder", "Substance Use Disorders",
    "Autism Spectrum Disorders", "Special Handling / Crisis"
]

SPEC_LIST = [
    "Functional Context", "Non-Clinical Noise", "Panic Disorder", "Taxonomy Gap",
    "Attention-Deficit/Hyperactivity Disorder (Adhd)", "Insomnia",
    "Post-Traumatic Stress Disorder (Ptsd)", "Obsessive-Compulsive Personality Disorder",
    "Persistent Depressive Disorder (Dysthymia)", "Generalized Anxiety Disorder (Gad)",
    "Bipolar 1 Disorder", "Social Anxiety Disorder", "Body Dysmorphic Disorder",
    "Major Depressive Disorder", "Schizoid Personality Disorder", "Schizotypal Personality Disorder",
    "Anorexia Nervosa", "Agoraphobia", "Binge-Eating Disorder", "Cyclothymic Disorder",
    "Obsessive-Compulsive Disorder", "Sleep Apnea", "Alcohol Use Disorder", "Hoarding Disorder",
    "Special Handling / Crisis", "Autism Spectrum Disorder (Asd)", "Avoidant Personality Disorder",
    "Seasonal Affective Disorder", "Narcolepsy", "Bipolar 2 Disorder", "Restless Legs Syndrome",
    "Bulimia Nervosa", "Narcissistic Personality Disorder", "Antisocial Personality Disorder",
    "Schizoaffective Disorder", "Dependent Personality Disorder", "Histrionic Personality Disorder",
    "Schizophrenia", "Paranoid Personality Disorder", "Cannabis Use Disorder",
    "Delusional Disorder", "Adjustment Disorder"
]

# ============================================================
# --- 3. MODEL SETUP ---
# ============================================================
model = genai.GenerativeModel(
    model_name=MODEL_NAME,
    generation_config=genai.types.GenerationConfig(
        temperature=0.0,
        max_output_tokens=1000,
    ),
    system_instruction="You are a clinical psychology assistant. Always respond in plain text only. Never use markdown, code blocks, or backticks."
)
print(f"Loaded model: {MODEL_NAME}")

# ============================================================
# --- 4. SYSTEM PROMPT & VALIDATION ---
# ============================================================
SYSTEM_INSTR = f"""You are a professional clinical psychology assistant.
Choose EXACTLY one label from each list provided below.

Rules:
1. Only choose labels from the lists.
2. Do NOT invent labels.
3. Output must follow the exact format.
4. Do NOT use markdown, code blocks, or backticks in your response.
5. If uncertain, choose the closest matching disorder.
6. Use "Functional Context" when ANY of the following apply:
   - No symptoms are described (daily routine, lifestyle discussion).
   - The post is about medication usage or dosage, not symptoms.
   - The user describes someone else's symptoms (friend or family member).
   - The focus is on recovery, coping, or overcoming a condition.
   - The stressor is a normal life event (breakup, work stress) without a diagnosable disorder.
7. Use "Non-Clinical Noise" when ANY of the following apply:
   - The content is random, messy, incoherent, or too short to assess.
   - The post is an ad, general question, or clearly not a clinical case.
   - Heavy use of internet slang or metaphors obscures clinical meaning.
8. Use "Taxonomy Gap" when ANY of the following apply:
   - Clear symptoms are present but the disorder is not in the provided lists (e.g., Borderline Personality Disorder).
   - Multiple disorders are mentioned with no clear primary diagnosis.
   - The user self-labels with one disorder but describes symptoms of another.
   - Evidence in the post is contradictory or ambiguous.
9. Use "Special Handling / Crisis" when ANY of the following apply:
   - The post is fragmented, vague, or written in heavy Reddit slang making diagnosis unreliable.
   - The user uses colloquial terms loosely (e.g., "I'm so OCD" to mean neat/tidy).
   - The post describes an emergency, suicidal ideation, or acute crisis situation.

ALLOWED CATEGORIES: {', '.join(CAT_LIST)}

ALLOWED SUBCATEGORIES: {', '.join(SUB_LIST)}

ALLOWED SPECIFIC DISORDERS: {', '.join(SPEC_LIST)}

OUTPUT FORMAT (plain text only, no markdown):
Category: <label>
Subcategory: <label>
Specific Disorder: <label>"""

def parse_and_validate(text):
    # Strip markdown code blocks if present (safety net)
    text = re.sub(r"```[^\n]*\n?", "", text).strip()
    text = text.replace("`", "").strip()

    cat_match = re.search(r"Category:\s*([^\n]+)", text)
    sub_match = re.search(r"Subcategory:\s*([^\n]+)", text)
    spec_match = re.search(r"Specific Disorder:\s*([^\n]+)", text)

    p_cat = cat_match.group(1).strip() if cat_match else "N/A"
    p_sub = sub_match.group(1).strip() if sub_match else "N/A"
    p_spec = spec_match.group(1).strip() if spec_match else "N/A"

    # Case-insensitive matching — return canonical label from the list
    cat_map = {v.lower(): v for v in CAT_LIST}
    sub_map = {v.lower(): v for v in SUB_LIST}
    spec_map = {v.lower(): v for v in SPEC_LIST}

    final_cat = cat_map.get(p_cat.lower(), f"INVALID: {p_cat}")
    final_sub = sub_map.get(p_sub.lower(), f"INVALID: {p_sub}")
    final_spec = spec_map.get(p_spec.lower(), f"INVALID: {p_spec}")

    return final_cat, final_sub, final_spec

# ============================================================
# --- 5. RESUME LOGIC ---
# ============================================================
if os.path.exists(OUTPUT_CSV):
    existing_df = pd.read_csv(OUTPUT_CSV)
    invalid_rate = existing_df["Predicted_Category"].str.startswith("INVALID:", na=False).mean()
    if invalid_rate > 0.5:
        print(f"Old CSV detected with {invalid_rate*100:.1f}% invalid rate — starting fresh.")
        os.remove(OUTPUT_CSV)
        processed_ids = set()
    else:
        processed_ids = set(existing_df['ID'].astype(str).str.strip().tolist())
        print(f"Resuming from sample {len(processed_ids)}.")
else:
    processed_ids = set()

with open(INPUT_JSON, "r", encoding="utf-8") as f:
    data = json.load(f)
    if isinstance(data, dict) and "data" in data:
        data = data["data"]

buffer = []
print(f"Target total: {len(data)}")

# ============================================================
# --- 6. EXECUTION LOOP ---
# ============================================================
for item in tqdm(data, desc="Gemini-2.5-Flash Zero-Shot"):
    current_id = str(item.get("ID", "Unknown")).strip()
    if current_id in processed_ids:
        continue

    try:
        title = item.get("Title", "N/A")
        body = item.get("Body", "N/A")

        # Body truncation — generous limit for long clinical texts
        if len(body) > 8000:
            body = body[:8000] + "... [truncated]"

        conv_list = item.get("Conversation", [])
        conv_history = "\n".join([f"{t['role']}: {t['message']}" for t in conv_list])

        user_content = f"Title: {title}\nBody: {body}\n\nTranscript:\n{conv_history}"
        full_prompt = f"{SYSTEM_INSTR}\n\n{user_content}"

        # API call with retry logic
        max_retries = 3
        for attempt in range(max_retries):
            try:
                response = model.generate_content(full_prompt)
                gen_text = response.text.strip()
                break
            except Exception as api_err:
                if attempt < max_retries - 1:
                    print(f"\nAPI error on {current_id} (attempt {attempt+1}): {api_err}. Retrying in 5s...")
                    time.sleep(5)
                else:
                    raise api_err

        v_cat, v_sub, v_spec = parse_and_validate(gen_text)

        buffer.append({
            "ID": current_id,
            "Actual_Category": item.get("Category"),
            "Actual_Subcategory": item.get("Subcategory"),
            "Actual_SpecificDisorder": item.get("SpecificDisorder"),
            "Predicted_Category": v_cat,
            "Predicted_Subcategory": v_sub,
            "Predicted_SpecificDisorder": v_spec
        })

        if len(buffer) >= 50:
            pd.DataFrame(buffer).to_csv(OUTPUT_CSV, mode='a', index=False, header=not os.path.exists(OUTPUT_CSV))
            buffer = []

        # Small delay to respect API rate limits
        time.sleep(0.5)

    except Exception as e:
        print(f"\n!!! Error on Sample {current_id}: {e} !!!")
        continue

if buffer:
    pd.DataFrame(buffer).to_csv(OUTPUT_CSV, mode='a', index=False, header=not os.path.exists(OUTPUT_CSV))

print("\nAll done! Predictions saved.")