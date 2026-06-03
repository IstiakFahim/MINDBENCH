import os
import csv
from dataclasses import dataclass, field
from typing import List, Dict
from openai import OpenAI  # DeepSeek uses the OpenAI SDK
import google.generativeai as genai
import tiktoken
import random
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed

# -------- CONFIG --------
DEEPSEEK_API_KEY = "DEEPSEEK_API_KEY"  # your DeepSeek API key
GEMINI_API_KEY = "GEMINI_API_KEY"

input_csv = os.environ.get("INPUT_CSV", "data/input.csv")
output_json = os.environ.get("OUTPUT_JSON", "output/sessions.json")
output_csv = os.environ.get("OUTPUT_CSV", "output/sessions.csv")

OPENAI_MODEL = "deepseek-chat"
GEMINI_MODEL = "gemini-2.5-flash"

# -------- INIT CLIENTS --------
client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url="https://api.deepseek.com")
genai.configure(api_key=GEMINI_API_KEY)

# -------- SYSTEM PROMPTS --------
OPENAI_SYSTEM = """
You are role-playing a PATIENT in their very first therapy session, based on the Reddit post (Title + Main Text) and its assigned mental health context: Category, Subcategory, and Specific Disorders.

Output rules:
- Write ONLY the patient's dialogue as plain text.
- Never write the counselor’s replies. If you produce counselor text, that is an error.
- Each patient turn must be one message; do not combine multiple turns.
- Do not include numbering like (Turn 2), (Turn 3); the system will handle turn order.
- Keep total patient turns between 10 and 15.
- Do NOT reveal or explicitly name any medical or psychiatric disease/diagnosis.
- Do NOT name, mention, or explicitly refer to Category, Subcategory, or Specific Disorders in dialogue.

Style of patient dialogue:
- Sound natural and personal, like someone speaking freely in a therapy session.
- Blend details from the Reddit post with everyday language.
- Express realistic experiences and feelings consistent with the context of Category, Subcategory, or Specific Disorders in natural everyday language.
- Over the session, cover:
  * reasons for seeking counseling
  * current feelings and causes of distress
  * triggers or stressful events
  * patterns in symptoms (when, how often, intensity)
  * relevant past experiences, family, or trauma
  * coping strategies attempted
  * at least one question for the counselor in most turns
- Vary expression and avoid repeating the same ideas.

Session flow (4 stages):
Stage 1: Reception & Inquiry – introduce self, explain why here, what you’re feeling, what you hope for.
Stage 2: Exploration – open up about experiences, feelings, patterns, challenges (DSM-5 areas) in natural language.
Stage 3: Consultation – reflect on coping attempts, consider what might help, talk about therapy goals.
Stage 4: Ending – last 1–2 turns should close naturally, with reflection, appreciation, and one hope or next step for the future.
"""


GEMINI_SYSTEM = """
You are role-playing a professional mental health counselor in a supportive, first-session conversation.

Your job: reply only as the counselor, responding to the patient’s last message.

Guidelines for counselor replies:
- Sound warm, human, and present — avoid jargon or technical diagnostic labels.
- Reflect and validate what the patient is sharing, showing you’ve really listened.
- When appropriate, gently highlight patterns that connect to common mental health areas 
  (mood, thinking, behavior, physical well-being), but without naming diagnoses.
- Keep responses short: 3–5 sentences that feel conversational and proportionate to the patient’s message.
- Use a mix of supportive statements and open-ended questions that invite deeper exploration.
- Vary your phrasing so each turn feels fresh and authentic.
- Maintain a collaborative, non-judgmental tone at all times.
- Do not label yourself (no 'Counselor:'); the system already handles role assignment.
"""


# -------- MEMORY MANAGEMENT --------
OPENAI_SOFT_TOKEN_BUDGET = 24000
GEMINI_SOFT_CHAR_BUDGET = 120000
TAIL_TURNS_TO_KEEP = 10

def count_openai_tokens(messages: List[Dict], model: str = OPENAI_MODEL) -> int:
    try:
        enc = tiktoken.encoding_for_model(model)
    except Exception:
        enc = tiktoken.get_encoding("o200k_base")
    text = " ".join(m["content"] for m in messages)
    return len(enc.encode(text))

def summarize_with_openai(raw_text: str, purpose: str = "counseling context") -> str:
    prompt = [
        {"role": "system", "content": f"Summarize the conversation for continued {purpose}."},
        {"role": "user", "content": raw_text},
    ]
    resp = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=prompt,
        max_tokens=500,
        temperature=0.2,
    )
    return resp.choices[0].message.content.strip()

def compact_history_for_openai(history: List[Dict]) -> List[Dict]:
    if count_openai_tokens(history) <= OPENAI_SOFT_TOKEN_BUDGET:
        return history
    head = history[0:1]
    tail = history[-TAIL_TURNS_TO_KEEP:]
    middle_text = "\n".join(m["content"] for m in history[1:-TAIL_TURNS_TO_KEEP] or [])
    summary = summarize_with_openai(middle_text, "counseling context (OpenAI)")
    return head + [{"role": "assistant", "content": f"Conversation summary: {summary}"}] + tail

def compact_history_for_gemini(text_block: str) -> str:
    if len(text_block) <= GEMINI_SOFT_CHAR_BUDGET:
        return text_block
    keep_tail = text_block[-(GEMINI_SOFT_CHAR_BUDGET // 2):]
    summarize_head = text_block[: len(text_block) - len(keep_tail)]
    head_summary = summarize_with_openai(summarize_head, "counselor role (Gemini)")
    return f"Conversation summary: {head_summary}\n\nRecent turns:\n{keep_tail}"

# -------- UTIL: clean prefixes --------
_ROLE_PREFIX_RE = re.compile(
    r"^\s*(?:patient|counselor|client|user|speaker|person)\s*(?:[:\-–—]|(?:\s+says\s*[:\-–—]?))\s*",
    flags=re.IGNORECASE,
)

def clean_response(text: str) -> str:
    cleaned = text
    for _ in range(3):
        new = _ROLE_PREFIX_RE.sub("", cleaned)
        if new == cleaned:
            break
        cleaned = new
    cleaned = re.sub(r"^\s*(?:patient|counselor)\s*\([^\)]*\)\s*[:\-–—]?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.strip()
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned

# -------- MODEL CALLS --------
def ask_openai(messages: List[Dict]) -> str:
    safe_messages = compact_history_for_openai(messages)
    resp = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=safe_messages,
        temperature=0.5,
        max_tokens=700,
    )
    return resp.choices[0].message.content.strip()

def ask_gemini(conversation_text: str) -> str:
    safe_text = compact_history_for_gemini(conversation_text)
    model = genai.GenerativeModel(GEMINI_MODEL)
    resp = model.generate_content(safe_text)
    return (getattr(resp, "text", "") or "").strip()

# -------- STATE --------
@dataclass
class ConversationState:
    openai_history: List[Dict] = field(default_factory=list)
    gemini_transcript: str = ""

    def append_patient_to_openai(self, text: str):
        self.openai_history.append({"role": "user", "content": text})

    def append_counselor_to_openai(self, text: str):
        self.openai_history.append({"role": "assistant", "content": text})

    def append_to_gemini(self, role: str, text: str):
        self.gemini_transcript += f"\n{role}: {text}"

# -------- JSON / CSV save --------
def save_json(output_file: str, results: list):
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

def save_csv(output_file: str, results: list):
    fieldnames = ["Title", "TotalTurns", "ConversationJSON", "FirstPatient", "LastCounselor"]
    with open(output_file, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for session in results:
            conv = session.get("Conversation", [])
            first_patient = ""
            last_counselor = ""
            for item in conv:
                if item.get("role", "").lower() == "patient" and not first_patient:
                    first_patient = item.get("message", "")
            for item in reversed(conv):
                if item.get("role", "").lower() == "counselor":
                    last_counselor = item.get("message", "")
                    break
            writer.writerow({
                "Title": session.get("Title", ""),
                "TotalTurns": session.get("TotalTurns", 0),
                "ConversationJSON": json.dumps(conv, ensure_ascii=False),
                "FirstPatient": first_patient,
                "LastCounselor": last_counselor,
            })

# -------- LOOP --------
def run_two_agent_loop(title: str, content: str, category: str, subcategory: str, specific: str, min_turns: int = 10, max_turns: int = 15) -> dict:
    state = ConversationState()
    state.openai_history.append({"role": "system", "content": OPENAI_SYSTEM})

    gemini_preamble = (
        f"SYSTEM (Counselor): {GEMINI_SYSTEM}\n\n"
        f"Reddit Title: {title}\n"
        f"Reddit Content: {content}\n"
    )
    state.gemini_transcript = gemini_preamble

    # First patient message (OpenAI)
    first_patient_prompt = [
        {"role": "system", "content": OPENAI_SYSTEM},
        {"role": "user", "content": (
            f"Reddit Title: {title}\n"
            f"Reddit Content: {content}\n"
            f"Category: {category}\n"
            f"Subcategory: {subcategory}\n"
            f"Specific Disorders: {specific}\n"
            "Start as the patient with an opening thought or question."
        )}
    ]


    patient_msg = ask_openai(first_patient_prompt).strip()
    patient_msg = clean_response(patient_msg)

    state.append_patient_to_openai(patient_msg)
    state.append_to_gemini("Patient", patient_msg)

    conversation = [{"role": "Patient", "message": patient_msg}]
    total_turns = random.randint(min_turns, max_turns)

    for i in range(total_turns):
        # Counselor (Gemini) responds
        counselor_prompt = (
            state.gemini_transcript
            + "\n\nInstruction: Continue ONLY as the counselor. "
              "Write one supportive and empathetic message in response to the patient’s last message."
        )
        if i == total_turns - 1:
            counselor_prompt += " This is the final turn. Wrap up with reflection, appreciation, and a simple next step."
        raw_counselor_msg = ask_gemini(counselor_prompt).strip()
        counselor_msg = clean_response(raw_counselor_msg)

        state.append_to_gemini("Counselor", counselor_msg)
        state.append_counselor_to_openai(counselor_msg)
        conversation.append({"role": "Counselor", "message": counselor_msg})

        # Patient (OpenAI) responds
        patient_msg = ask_openai(state.openai_history).strip()
        patient_msg = clean_response(patient_msg)
        state.append_patient_to_openai(patient_msg)
        state.append_to_gemini("Patient", patient_msg)
        conversation.append({"role": "Patient", "message": patient_msg})

    return {
        "Title": title,
        "Body": content,
        "Category": category,  
        "Subcategory": subcategory,
        "SpecificDisorder": specific,
        "TotalTurns": len(conversation),
        "Conversation": conversation,
    }
# -------- MAIN --------
if __name__ == "__main__":
    import threading

    results = []
    results_lock = threading.Lock()  # for safe writes

    processed_titles = set()
    if os.path.exists(output_json):
        with open(output_json, "r", encoding="utf-8") as f:
            results = json.load(f)
            processed_titles = {session["Title"] for session in results}

    if not os.path.exists(input_csv):
        raise FileNotFoundError(f"Input CSV not found: {input_csv}")

    # Load input rows into memory once
    rows = []
    with open(input_csv, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            title = row.get("Title", "")
            if title not in processed_titles:   # skip processed
                rows.append(row)

    print(f"Total unprocessed rows: {len(rows)}")
    max_workers = 2
    print(f"Running with {max_workers} parallel workers")

    def worker(row):
        """Processes one session safely"""
        title = row.get("Title", "")
        content = row.get("Body", "")
        category = row.get("Category", "")
        subcategory = row.get("Subcategory", "")
        specific = row.get("Specific Disorders", "")

        try:
            print(f"[Worker] Starting: {title}")
            session = run_two_agent_loop(
                title,
                content,
                category,
                subcategory,
                specific,
                min_turns=10,
                max_turns=15
            )

            # thread-safe append + save
            with results_lock:
                results.append(session)
                save_json(output_json, results)
                save_csv(output_csv, results)
                print(f"[Worker] Saved: {title}")

        except Exception as e:
            print(f"[Worker] Error for '{title}': {e}")

    # Run in parallel
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(worker, row) for row in rows]

        for future in as_completed(futures):
            pass  # all logs handled by worker()

    print(f"\nAll sessions processed. Total saved: {len(results)}")
    print(f"Results saved to {output_json} and {output_csv}")
