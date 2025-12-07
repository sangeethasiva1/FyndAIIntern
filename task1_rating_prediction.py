import os
import json
import time
from typing import Callable, Tuple, List, Dict, Any
import pandas as pd
import requests
from tqdm import tqdm


GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "AIzaSyCMA6qZD8SIp-pe1eTPJNLB-7uGib-7QEc")
GEMINI_MODEL = "gemini-2.5-flash"
GEMINI_ENDPOINT = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"
DATA_PATH = "yelp.csv"
N_SAMPLES = 40 
RUNS_PER_REVIEW = 1   


def call_gemini(prompt: str) -> str:
    if not GEMINI_API_KEY:
        raise ValueError("Please set your Gemini API key in GEMINI_API_KEY or environment variable GEMINI_API_KEY.")
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": GEMINI_API_KEY,
    }
    body = {
        "contents": [
            {
                "parts": [
                    {"text": prompt}
                ]
            }
        ]
    }
    last_error = None
    for attempt in range(5):
        resp = requests.post(GEMINI_ENDPOINT, headers=headers, json=body, timeout=60)
        if resp.status_code in (429, 503):
            wait_seconds = 5 * (attempt + 1)
            print(f"Got {resp.status_code} from Gemini. Backing off for {wait_seconds} seconds...")
            time.sleep(wait_seconds)
            last_error = resp
            continue

        try:
            resp.raise_for_status()
        except requests.HTTPError as e:
            last_error = e
            break
        data = resp.json()
        try:
            text = data["candidates"][0]["content"]["parts"][0]["text"]
        except (KeyError, IndexError):
            raise RuntimeError(f"Unexpected Gemini response format: {data}")
        time.sleep(1)
        return text
    if isinstance(last_error, requests.Response):
        raise RuntimeError(
            f"Gemini API failed after retries. "
            f"Last status: {last_error.status_code}, body: {last_error.text}"
        )
    else:
        raise RuntimeError(f"Gemini API failed after retries: {last_error}")


def build_prompt_v1(review_text: str) -> str:
    """
    Prompt Version 1 – Simple Zero-Shot
    """
    return f"""You are an assistant that reads Yelp reviews and predicts the star rating from 1 to 5.

Given the review text, decide how many stars the user most likely gave.

Output ONLY valid JSON in this exact format:

{{
  "predicted_stars": <integer from 1 to 5>,
  "explanation": "Brief reasoning for the assigned rating."
}}

Review:
\"\"\"{review_text}\"\"\"
"""


def build_prompt_v2(review_text: str) -> str:
    """
    Prompt Version 2 – With Rating Guidelines
    """
    return f"""You are a rating assistant for Yelp reviews.

Task:
Given a user review, assign a star rating from 1 to 5 using these rules:

- 1 star: Very negative, strong complaints, would not return.
- 2 stars: Mostly negative, some minor positives, but overall unhappy.
- 3 stars: Mixed or neutral, both pros and cons, might or might not return.
- 4 stars: Mostly positive, minor issues only.
- 5 stars: Very positive, highly satisfied, would strongly recommend.

Instructions:
- Use ONLY the content of the review.
- Do NOT invent details.
- Follow the rating rules strictly.

Output:
Return ONLY valid JSON with this schema:

{{
  "predicted_stars": <integer from 1 to 5>,
  "explanation": "Brief reasoning for the assigned rating."
}}

Do NOT include extra text like markdown or comments.

Review:
\"\"\"{review_text}\"\"\"
"""


def build_prompt_v3(review_text: str) -> str:
    """
    Prompt Version 3 – Few-shot with Reasoning Examples
    """
    return f"""You are an assistant that converts Yelp reviews into star ratings from 1 to 5.

Use this rubric:
- 1 star: Very negative, strong complaints, clearly bad experience.
- 2 stars: Mostly negative, some small positives.
- 3 stars: Mixed, neutral, or average.
- 4 stars: Mostly positive, small issues.
- 5 stars: Extremely positive, highly satisfied.

First think about the sentiment, then map it to the star rating.

Here are examples:

Example 1:
Review:
\"\"\"
The food was cold, the waiter was rude, and we waited an hour. Never coming back.
\"\"\"
Reasoning: Very negative, strong complaints, clearly bad experience → 1 star.
JSON:
{{
  "predicted_stars": 1,
  "explanation": "Very negative experience with rude service and long wait."
}}

Example 2:
Review:
\"\"\"
The burger was good but the fries were soggy. Service was okay, but nothing special.
\"\"\"
Reasoning: Mixed positives and negatives → 3 stars.
JSON:
{{
  "predicted_stars": 3,
  "explanation": "Mixed review with both good food and noticeable issues."
}}

Example 3:
Review:
\"\"\"
Amazing food, quick service, and friendly staff! Will definitely be back.
\"\"\"
Reasoning: Strongly positive → 5 stars.
JSON:
{{
  "predicted_stars": 5,
  "explanation": "Very positive review with praise for food and service."
}}

Now analyze this new review.

Return ONLY valid JSON in the exact same format.

Review:
\"\"\"{review_text}\"\"\"
"""


def extract_json_text(raw: str) -> str:
    """
    Try to clean markdown fences and extract pure JSON string.
    """
    if "```" in raw:
        parts = raw.split("```")
        for part in parts:
            part = part.strip()
            if part.startswith("{") and part.endswith("}"):
                return part
        if len(parts) >= 2:
            return parts[1].strip()
    return raw.strip()


def parse_prediction(raw_response: str) -> Tuple[int, bool]:
    """
    Returns (predicted_stars, is_valid_json).
    If parsing fails or stars outside 1-5, returns (None, False).
    """
    cleaned = extract_json_text(raw_response)
    try:
        data = json.loads(cleaned)
        stars = int(data.get("predicted_stars"))
        if 1 <= stars <= 5:
            return stars, True
        else:
            return None, False
    except Exception:
        return None, False


def evaluate_prompt(prompt_builder: Callable[[str], str],
                    df: pd.DataFrame,
                    runs: int = 1) -> Dict[str, Any]:
    records: List[Dict[str, Any]] = []

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Evaluating"):
        review = str(row["text"])
        true_stars = int(row["stars"])

        all_preds: List[int] = []
        json_valid_list: List[bool] = []

        for _ in range(runs):
            try:
                prompt = prompt_builder(review)
                raw = call_gemini(prompt)
                pred_stars, is_valid = parse_prediction(raw)
            except Exception as e:
                print(f"\n[WARN] Skipping one review due to error: {e}")
                pred_stars, is_valid = None, False
            all_preds.append(pred_stars)
            json_valid_list.append(is_valid)
        pred = None
        for s, v in zip(all_preds, json_valid_list):
            if v and s is not None:
                pred = s
                break
        records.append({
            "true_stars": true_stars,
            "predicted_stars": pred,
            "json_valid_any_run": any(json_valid_list),
            "all_runs": all_preds,
        })
    valid_rows = [r for r in records if r["predicted_stars"] is not None]
    accuracy = (
        sum(r["true_stars"] == r["predicted_stars"] for r in valid_rows) / len(valid_rows)
        if valid_rows else 0.0
    )
    json_valid_rate = (
        sum(r["json_valid_any_run"] for r in records) / len(records)
        if records else 0.0
    )
    reliability = None
    if runs > 1:
        same_count = 0
        for r in records:
            preds = [p for p in r["all_runs"] if p is not None]
            if preds and len(set(preds)) == 1:
                same_count += 1
        reliability = same_count / len(records) if records else 0.0

    return {
        "accuracy": accuracy,
        "json_valid_rate": json_valid_rate,
        "reliability": reliability,
        "records": records,
    }


def main():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Could not find {DATA_PATH}. Please download the Kaggle Yelp Reviews dataset "
            f"and save it as '{DATA_PATH}' in this folder."
        )
    df = pd.read_csv(DATA_PATH)
    if "text" not in df.columns or "stars" not in df.columns:
        raise KeyError("CSV must contain 'text' and 'stars' columns.")
    df = df.dropna(subset=["text", "stars"])
    if len(df) > N_SAMPLES:
        df_sample = df.sample(N_SAMPLES, random_state=42)
    else:
        df_sample = df
    print(f"Using {len(df_sample)} reviews for evaluation.")
    for name, builder in [
        ("V1_simple_zero_shot", build_prompt_v1),
        ("V2_guided_rubric", build_prompt_v2),
        ("V3_few_shot", build_prompt_v3),
    ]:
        print(f"\n=== Evaluating {name} ===")
        results = evaluate_prompt(builder, df_sample, runs=RUNS_PER_REVIEW)
        print(f"Accuracy:        {results['accuracy']:.3f}")
        print(f"JSON valid rate: {results['json_valid_rate']:.3f}")
        if results["reliability"] is not None:
            print(f"Reliability:     {results['reliability']:.3f}")
    print("\nDone. You can copy these numbers into your comparison table.")


if __name__ == "__main__":
    main()
