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
OUTPUT_CSV = "gemini_oneshot_results.csv"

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
# --- 3. ONE-SHOT EXAMPLE (ID: 9766 — excluded from eval loop)
# ============================================================
ONE_SHOT_EXAMPLE = """EXAMPLE:

Title: diagnosed with ad but is this normal?
Body: i had a huge panic attack for two weeks after mistakenly taking thc for the first time, never have done drugs, etc i thought i was having a heart attack and had to go to er, everything was fine and most of my physical symptoms calmed down, but i have mental affects lingering it feels like a switch was flipped on my consciousness and it and my perceptions from inside myself feel altered and not like they used to be. i thought it might be dpdr or anxiety induced dissociation , but i didn't meet the criteria for dpdr... psychiatrist said i had adjustment disorder and gave me sssris which i haven't tried yet i've heard that this isn't a real diagnose, just a placeholder from different forums, does my symptom sound similar to anyones experiences here?? because i don't know...even when i can tell i'm not anxious, i feel off and not me...i have some anxiety and depression undiagnosed but nothing too crazy, it's average...no trauma in my life either, other than this recent weed scare. but i don't think it's ptsd because i'm not being triggered by memories of the drug trip or anything...it's like i'm locked in this altered consciousness and version of myself...any help, advice??

Transcript:
Patient: Hi. Um, I guess I'm here because… something happened a few weeks ago and I just don't feel like myself anymore.
Counselor: Thank you so much for coming in and for sharing that. It takes a lot of courage to reach out, especially when you're feeling so unsettled. That phrase, 'I just don't feel like myself anymore,' is a really powerful one, and it sounds incredibly difficult to be living with that feeling. Can you tell me a little more about what that's been like for you?
Patient: It's like… I'm watching my life happen from the outside. I go through the motions at work, I talk to my friends, but it all feels distant, like there's a thick pane of glass between me and everything else.
Counselor: That's a really powerful image, the pane of glass. It sounds incredibly isolating to feel like you're on the outside looking in, even when you're doing all the things you normally do. I'm wondering, are there moments when that feeling of distance is stronger, or is it a pretty constant presence for you right now?
Patient: It's pretty much constant, but it gets way worse when I'm trying to fall asleep. That's when my mind just… replays things. The event, I mean. It's like a movie stuck on a loop. Is it normal to feel this detached from everything because of one bad night?
Counselor: That sounds incredibly difficult, to have a frightening experience keep replaying when you're most trying to find rest. It's a very understandable response for our minds to get 'stuck' on something that felt so overwhelming, almost like it's trying to make sense of it. I can only imagine how exhausting that loop must be, and how that exhaustion could feed into the sense of detachment you feel during the day.
Patient: Yeah, exhausting is the right word. I'm so tired, but I'm scared to close my eyes because I know the movie will just start again. It's not just the memory, it's the feeling that comes with it—this cold dread that just washes over me. Why can't I just… let it go?
Counselor: That's such a heavy burden to carry, being caught between complete exhaustion and the fear of what happens when you close your eyes. Please know that it's not a matter of willpower; you can't simply decide to 'let go' of something that your mind and body are still treating as a threat. When that cold dread washes over you, I'm curious, where do you feel it in your body?
Patient: It starts in my chest, like a tightness that makes it hard to breathe, and then it just spreads out to my arms and legs until I feel completely frozen. My heart starts pounding so hard I can hear it in my ears. It's like my body is screaming that I'm in danger, even when I'm just lying in my own bed. Is there a way to make my body understand that it's safe now?
Counselor: Thank you for walking me through that; it's a very clear and powerful description of what's happening inside you. It makes perfect sense that your body would feel like it's screaming when it's flooded with such intense physical sensations, even when you're in a completely safe place. To answer your question—yes, that is exactly what we can work on together. A big part of this process is about finding ways to gently help your body catch up to what your mind knows, and learn that the danger has passed.
Patient: That's what I want more than anything, to feel safe in my own skin again. I've tried everything I can think of—deep breathing, going for a run, even just trying to distract myself with a book. But it feels like the panic is always stronger. What else can I even try?
Counselor: It sounds incredibly frustrating to be putting so much effort into trying to feel better, only to have the panic feel like it wins every time. It makes perfect sense that you'd be wondering what else is even possible. Sometimes when our internal alarm system is ringing that loudly, the usual strategies aren't quite enough to turn it down, and that's not your fault at all. We can absolutely work together on finding approaches that help your nervous system hear a different message.
Patient: I guess I just feel so defeated when nothing I do seems to work. I used to be able to handle stress, you know? I was the person my friends came to for advice. Now I can't even calm myself down. Do you think that person is gone for good?
Counselor: I hear that so clearly, and it makes perfect sense why you'd feel so defeated and even scared that a part of you is gone. It's incredibly painful to feel like a stranger to yourself, especially when you remember so vividly being that strong, capable person for others. From where I'm sitting, that person isn't gone at all—they're just being overshadowed by a body and mind that are working tirelessly to protect you. That strength you had for others is the same strength that's getting you through this right now, even if it feels completely different.
Patient: No, I don't think that person is gone for good. It sounds like you're grieving the version of yourself that felt strong and in control, and that grief is completely valid. But I believe that person is still in there, just temporarily overwhelmed. The skills you used to help others are still a part of you. Do you think we could work on finding a way to turn some of that care and attention inward, to help the part of you that's hurting right now?
Counselor: I think that's a beautiful way to frame it, and yes, that is absolutely what we can do here. It sounds like you're connecting with that idea—that the same strength and care you offered so freely to others is exactly what's needed for yourself right now. How does it feel to think about directing that compassion inward, toward the part of you that is hurting?
Patient: It feels… strange, honestly. A little selfish, maybe? But also like a relief, like maybe I don't have to fight this all by myself. How do you even start doing that? How do you learn to be kind to yourself when you feel so broken?
Counselor: That is such an honest and important question to ask. It's completely understandable that it would feel strange, or even selfish, after being so used to focusing your care on others. I want to hold onto that feeling of relief you mentioned, because it's a powerful guide. Maybe we don't start by trying to fix what feels broken, but simply by asking: what would be the very smallest, kindest thing you could offer yourself in this moment?
Patient: That's a really good question. I guess the smallest thing would be to just… stop telling myself I should be over this by now. To just let myself feel tired without feeling guilty about it. Is that the kind of thing you mean?
Counselor: Yes, that is exactly, precisely what I mean. What you just described is an incredibly powerful and compassionate first step. Giving yourself permission to feel what you're feeling—without that extra layer of guilt or judgment—is a huge act of kindness. How does it feel in your body, just to consider letting go of that 'should'?
Patient: It feels… lighter, somehow. Like I've been carrying a heavy bag and just put it down for a minute. Is it really that simple? Just letting myself be where I am?
Counselor: That's a beautiful way to describe it—putting down a heavy bag. I want you to know that feeling of lightness is real, and it's so important. The idea is simple, yes, but it isn't easy, and what you just did is profound. Allowing yourself to be where you are is one of the most powerful and kindest things you can do.
Patient: Yeah, it's a relief to hear that. I think… I think I'd like to try and hold onto that feeling a little more. Thank you for helping me see that. I guess my hope is that I can learn to carry less and feel that lightness more often.
Counselor: I'm so glad you can feel that relief, and your hope to carry less and feel that lightness more often is a beautiful goal for us to hold. You did some incredibly brave and insightful work here today, moving from such a heavy place to finding this small moment of ease. Thank you for your trust and openness—I'm already looking forward to exploring this more with you next time.
Patient: Thank you. I really appreciate you saying that. I think I'll try to remember this feeling when things get hard again. I'm looking forward to working on this together.

Expected Output:
Category: Trauma & Stressor-Related Disorders
Subcategory: Ptsd Spectrum
Specific Disorder: Adjustment Disorder

---
NOW CLASSIFY THE FOLLOWING:"""

# ============================================================
# --- 4. MODEL SETUP ---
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
# --- 5. SYSTEM PROMPT & VALIDATION ---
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
Specific Disorder: <label>

{ONE_SHOT_EXAMPLE}"""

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

    cat_map = {v.lower(): v for v in CAT_LIST}
    sub_map = {v.lower(): v for v in SUB_LIST}
    spec_map = {v.lower(): v for v in SPEC_LIST}

    final_cat = cat_map.get(p_cat.lower(), f"INVALID: {p_cat}")
    final_sub = sub_map.get(p_sub.lower(), f"INVALID: {p_sub}")
    final_spec = spec_map.get(p_spec.lower(), f"INVALID: {p_spec}")

    return final_cat, final_sub, final_spec

# ============================================================
# --- 6. RESUME LOGIC ---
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
# --- 7. EXECUTION LOOP ---
# ============================================================
for item in tqdm(data, desc="Gemini-2.5-Flash One-Shot"):
    current_id = str(item.get("ID", "Unknown")).strip()

    # Skip the one-shot example sample
    if current_id == "9766":
        continue

    if current_id in processed_ids:
        continue

    try:
        title = item.get("Title", "N/A")
        body = item.get("Body", "N/A")

        # Generous body truncation — Gemini has 1M token context window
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