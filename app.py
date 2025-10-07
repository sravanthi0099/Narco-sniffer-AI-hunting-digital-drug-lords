from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from ultralytics import YOLO
import spacy
from spacy.matcher import PhraseMatcher
from PIL import Image
import io
import keywords
import clip
import torch
import easyocr
import numpy as np
from typing import List
import logging
import os
import re
import base64
import unicodedata
import emoji
from fuzzywuzzy import fuzz
from collections import Counter

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app.mount("/static", StaticFiles(directory="."), name="static")

# Global variables for models
nlp = None
yolo_model = None
clip_model = None
preprocess = None
reader = None
matcher = None
slang_matcher = None
transaction_matcher = None
DRUG_EMOJIS = set()
DRUG_THRESHOLD = 0.3
DRUG_KEYWORD_WEIGHT = 0.9
models_loaded = False

def load_models():
    global nlp, yolo_model, clip_model, preprocess, reader, matcher, slang_matcher, transaction_matcher, DRUG_EMOJIS, models_loaded
    try:
        logger.info("Loading models...")
        if nlp is None:
            nlp = spacy.load("en_core_web_sm")
        if yolo_model is None:
            yolo_model = YOLO("models/yolov8n.pt")
        if clip_model is None or preprocess is None:
            device = "cpu"
            clip_model, preprocess = clip.load("ViT-B/32", device=device)
        if reader is None:
            reader = easyocr.Reader(['en'])
        if matcher is None:
            matcher = PhraseMatcher(nlp.vocab, attr="LOWER")
            for phrase in keywords.suspicious_phrases:
                matcher.add("SUSPICIOUS", [nlp(phrase.lower())])
        if slang_matcher is None:
            slang_matcher = PhraseMatcher(nlp.vocab, attr="LOWER")
            for slang in keywords.coded_slang.keys():
                slang_matcher.add("SLANG", [nlp(slang.lower())])
        if transaction_matcher is None:
            transaction_matcher = PhraseMatcher(nlp.vocab, attr="LOWER")
            for phrase in keywords.transaction_phrases:
                transaction_matcher.add("TRANSACTION", [nlp(phrase.lower())])
        if not DRUG_EMOJIS:
            for emoji_key, emoji_data in keywords.emojis.items():
                if isinstance(emoji_data, list):
                    for emoji_dict in emoji_data:
                        DRUG_EMOJIS.add(emoji_dict["emoji"])
                else:
                    DRUG_EMOJIS.add(emoji_data["emoji"])
        models_loaded = True
        logger.info("Models loaded successfully")
    except Exception as e:
        logger.error(f"Model initialization failed: {e}")
        models_loaded = False

load_models()

@app.get("/health")
async def health_check():
    if models_loaded:
        return {"status": "healthy"}
    return JSONResponse(status_code=500, content={"status": "error", "message": "Models not loaded"})

@app.get("/")
async def serve_index():
    if not models_loaded:
        load_models()
    return FileResponse("index.html")

def normalize_text(text):
    try:
        if not isinstance(text, str) or not text.strip():
            logger.warning("Invalid or empty input text")
            return ""
        text = unicodedata.normalize('NFC', text.strip())
        text = text.lower()
        text = re.sub(r'\s+', ' ', text)
        return text
    except Exception as e:
        logger.error(f"Error normalizing text: {e}")
        return ""

def is_safe_context(text, keyword):
    try:
        if not isinstance(text, str) or not isinstance(keyword, str):
            return False
        safe_words = keywords.safe_context.get(keyword, [])
        for safe_word in safe_words:
            if safe_word.lower() in text.lower():
                return True
        return False
    except Exception as e:
        logger.error(f"Error checking safe context for keyword '{keyword}': {e}")
        return False

def extract_emojis(text):
    try:
        if not isinstance(text, str):
            logger.warning("Invalid input for emoji extraction")
            return []
        emojis = emoji.distinct_emoji_list(text)
        return [e for e in emojis if e in DRUG_EMOJIS]
    except Exception as e:
        logger.error(f"Error extracting emojis: {e}")
        return []

def fuzzy_match(term, text, threshold=95):
    try:
        words = text.split()
        for word in words:
            if word.startswith('#') or len(word) < 5:
                continue
            if fuzz.ratio(term.lower(), word.lower()) >= threshold:
                return True
        return False
    except Exception as e:
        logger.error(f"Error in fuzzy matching: {e}")
        return False

def fuzzy_match_hashtag(hashtag, all_hashtags, threshold=95):
    try:
        hashtag_clean = hashtag[1:].lower()
        matches = []
        for known_hashtag in all_hashtags:
            if hashtag_clean == known_hashtag.lower():
                matches.append(known_hashtag)
            elif len(known_hashtag) >= 5 and fuzz.ratio(hashtag_clean, known_hashtag.lower()) >= threshold:
                matches.append(known_hashtag)
        return matches
    except Exception as e:
        logger.error(f"Error in fuzzy hashtag matching: {e}")
        return []

@app.post("/text")
async def analyze_text(texts: List[str] = Form(...)):
    if not models_loaded:
        load_models()
    try:
        results = []
        drug_related_count = 0

        for text in texts:
            normalized_text = normalize_text(text)
            if not normalized_text:
                results.append({
                    "text": text,
                    "is_drug_related": False,
                    "confidence_score": 0.0,
                    "drug_categories": [],
                    "matched_keywords": [],
                    "matched_phrases": [],
                    "matched_slang": [],
                    "matched_hashtags": [],
                    "matched_emojis": [],
                    "details": ["Empty or invalid text"]
                })
                continue

            doc = nlp(normalized_text)
            confidence_score = 0.0
            matched_keywords = []
            matched_phrases = []
            matched_slang = []
            matched_hashtags = []
            matched_emojis = []
            drug_categories = []
            details = []

            # Drug keywords
            for keyword, category in keywords.drug_keywords.items():
                if len(keyword) >= 3 and re.search(rf'\b{re.escape(keyword)}\b', normalized_text):
                    if is_safe_context(normalized_text, keyword):
                        details.append(f"Safe Context for Keyword: {keyword}")
                    else:
                        confidence_score += DRUG_KEYWORD_WEIGHT
                        matched_keywords.append(keyword)
                        if category not in drug_categories:
                            drug_categories.append(category)
                        details.append(f"Keyword: {keyword} ({category}, weight: {DRUG_KEYWORD_WEIGHT})")

            # Ambiguous keywords
            for keyword, entries in keywords.ambiguous_keywords.items():
                if len(keyword) >= 3 and re.search(rf'\b{re.escape(keyword)}\b', normalized_text):
                    if is_safe_context(normalized_text, keyword):
                        details.append(f"Safe Context for Keyword: {keyword}")
                    else:
                        entry = entries[0]  # Drug context
                        confidence_score += entry["weight"]
                        matched_keywords.append(keyword)
                        if entry["category"] not in drug_categories:
                            drug_categories.append(entry["category"])
                        details.append(f"Ambiguous Keyword: {keyword} ({entry['category']}, weight: {entry['weight']})")

            # Slang
            for slang, info in keywords.coded_slang.items():
                if len(slang) >= 3 and re.search(rf'\b{re.escape(slang)}\b', normalized_text):
                    if is_safe_context(normalized_text, slang):
                        details.append(f"Safe Context for Slang: {slang}")
                    else:
                        confidence_score += info["weight"]
                        matched_slang.append(slang)
                        if info["category"] not in drug_categories:
                            drug_categories.append(info["category"])
                        details.append(f"Slang: {slang} ({info['category']}, weight: {info['weight']})")

            # Hashtags
            hashtags = re.findall(r'#[\w\d]+', text, re.IGNORECASE)
            for hashtag in hashtags:
                hashtag_clean = hashtag[1:].lower()
                if hashtag_clean in keywords.drug_hashtags:
                    if is_safe_context(normalized_text, hashtag_clean):
                        details.append(f"Safe Context for Hashtag: {hashtag}")
                    else:
                        category = keywords.drug_hashtags[hashtag_clean]["category"]
                        weight = keywords.drug_hashtags[hashtag_clean]["weight"]
                        matched_hashtags.append(hashtag)
                        confidence_score += weight
                        if category not in drug_categories:
                            drug_categories.append(category)
                        details.append(f"Hashtag: {hashtag} ({category}, weight: {weight})")

            # Emojis
            emojis = extract_emojis(text)
            for emoji_char in emojis:
                emoji_data = keywords.emojis.get(emoji_char)
                if emoji_data:
                    emoji_dicts = emoji_data if isinstance(emoji_data, list) else [emoji_data]
                    for emoji_dict in emoji_dicts:
                        if emoji_dict["emoji"] == emoji_char:
                            if is_safe_context(normalized_text, emoji_char):
                                details.append(f"Safe Context for Emoji: {emoji_char}")
                            else:
                                category = emoji_dict["category"]
                                weight = emoji_dict["weight"]
                                matched_emojis.append(emoji_char)
                                confidence_score += weight
                                if category not in drug_categories:
                                    drug_categories.append(category)
                                details.append(f"Emoji: {emoji_char} ({category}, weight: {weight})")

            # Suspicious and transaction phrases
            for match_id, start, end in matcher(doc):
                phrase = doc[start:end].text.lower()
                if phrase in keywords.suspicious_phrases:
                    if is_safe_context(normalized_text, phrase):
                        details.append(f"Safe Context for Phrase: {phrase}")
                    else:
                        matched_phrases.append(phrase)
                        confidence_score += 0.5
                        if "suspicious" not in drug_categories:
                            drug_categories.append("suspicious")
                        details.append(f"Suspicious Phrase: {phrase} (weight: 0.5)")

            for match_id, start, end in transaction_matcher(doc):
                phrase = doc[start:end].text.lower()
                if phrase in keywords.transaction_phrases:
                    if is_safe_context(normalized_text, phrase):
                        details.append(f"Safe Context for Phrase: {phrase}")
                    else:
                        matched_phrases.append(phrase)
                        confidence_score += 0.3
                        if "transaction" not in drug_categories:
                            drug_categories.append("transaction")
                        details.append(f"Transaction Phrase: {phrase} (weight: 0.3)")

            # Fuzzy matching
            for keyword, category in keywords.drug_keywords.items():
                if len(keyword) >= 5 and keyword not in matched_keywords and fuzzy_match(keyword, normalized_text):
                    if is_safe_context(normalized_text, keyword):
                        details.append(f"Safe Context for Fuzzy Keyword: {keyword}")
                    else:
                        matched_keywords.append(keyword)
                        confidence_score += DRUG_KEYWORD_WEIGHT * 0.9
                        if category not in drug_categories:
                            drug_categories.append(category)
                        details.append(f"Fuzzy Keyword: {keyword} ({category}, weight: {DRUG_KEYWORD_WEIGHT * 0.9})")

            for slang, info in keywords.coded_slang.items():
                if len(slang) >= 5 and slang not in matched_slang and fuzzy_match(slang, normalized_text):
                    if is_safe_context(normalized_text, slang):
                        details.append(f"Safe Context for Fuzzy Slang: {slang}")
                    else:
                        matched_slang.append(slang)
                        confidence_score += info["weight"] * 0.9
                        if info["category"] not in drug_categories:
                            drug_categories.append(info["category"])
                        details.append(f"Fuzzy Slang: {slang} ({info['category']}, weight: {info['weight'] * 0.9})")

            for hashtag in hashtags:
                for matched in fuzzy_match_hashtag(hashtag, keywords.drug_hashtags):
                    if is_safe_context(normalized_text, matched):
                        details.append(f"Safe Context for Fuzzy Hashtag: {hashtag}")
                    else:
                        category = keywords.drug_hashtags[matched]["category"]
                        weight = keywords.drug_hashtags[matched]["weight"] * 0.9
                        matched_hashtags.append(hashtag)
                        confidence_score += weight
                        if category not in drug_categories:
                            drug_categories.append(category)
                        details.append(f"Fuzzy Hashtag: {hashtag} ({category}, weight: {weight})")

            is_drug_related = confidence_score >= DRUG_THRESHOLD
            if is_drug_related:
                drug_related_count += 1

            if not (matched_keywords or matched_slang or matched_hashtags or matched_phrases or matched_emojis):
                is_drug_related = False
                confidence_score = 0.0
                drug_categories = []

            results.append({
                "text": text,
                "is_drug_related": is_drug_related,
                "confidence_score": confidence_score,
                "drug_categories": drug_categories,
                "matched_keywords": matched_keywords,
                "matched_phrases": matched_phrases,
                "matched_slang": matched_slang,
                "matched_hashtags": matched_hashtags,
                "matched_emojis": matched_emojis,
                "details": details
            })

        return {
            "status": "success",
            "results": results,
            "summary": {
                "total_messages": len(texts),
                "drug_related_count": drug_related_count,
                "non_drug_count": len(texts) - drug_related_count
            }
        }
    except Exception as e:
        logger.error(f"Error in analyze_text: {e}")
        return JSONResponse(
            status_code=500,
            content={"status": "error", "message": f"Internal server error: {str(e)}"}
        )

@app.post("/image")
async def analyze_image(images: List[UploadFile] = File(...)):
    if not models_loaded:
        load_models()
    try:
        results = []
        drug_related_count = 0

        for index, image in enumerate(images, 1):
            try:
                image_data = await image.read()
                img = Image.open(io.BytesIO(image_data)).convert("RGB")

                buffered = io.BytesIO()
                img.save(buffered, format="PNG")
                img_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')

                yolo_results = yolo_model(img)
                yolo_objects = []
                for result in yolo_results:
                    for box in result.boxes:
                        class_name = result.names[int(box.cls)]
                        confidence = float(box.conf)
                        yolo_objects.append({"class": class_name, "confidence": confidence})

                clip_img = preprocess(img).unsqueeze(0).to("cpu")
                clip_text = clip.tokenize(["pills", "drugs", "bottle", "sneakers", "chocolate", "groceries"]).to("cpu")
                with torch.no_grad():
                    text_features = clip_model.encode_text(clip_text)
                    logits_per_image, _ = clip_model(clip_img, clip_text)
                    probs = logits_per_image.softmax(dim=-1).cpu().numpy()
                clip_matches = {
                    "drug": float(probs[0][0]) + float(probs[0][1]),
                    "non_drug": float(probs[0][3]) + float(probs[0][4]) + float(probs[0][5])
                }

                ocr_results = reader.readtext(image_data)
                detected_keywords = []
                for (bbox, ocr_text, prob) in ocr_results:
                    ocr_text_lower = ocr_text.lower()
                    for keyword in keywords.drug_keywords:
                        if re.search(rf'\b{re.escape(keyword)}\b', ocr_text_lower) and not is_safe_context(ocr_text_lower, keyword):
                            detected_keywords.append(keyword)
                    for emoji_char in extract_emojis(ocr_text):
                        emoji_data = keywords.emojis.get(emoji_char)
                        if emoji_data and not is_safe_context(ocr_text_lower, emoji_char):
                            emoji_dicts = emoji_data if isinstance(emoji_data, list) else [emoji_data]
                            for emoji_dict in emoji_dicts:
                                if emoji_dict["emoji"] == emoji_char:
                                    detected_keywords.append(emoji_char)

                is_drug_related = (clip_matches["drug"] > clip_matches["non_drug"] or detected_keywords) and not any(obj["class"] in ["sneakers", "chocolate"] for obj in yolo_objects)
                score = clip_matches["drug"] + len(yolo_objects) * 0.5 + len(detected_keywords)
                confidence = min(clip_matches["drug"] / (clip_matches["drug"] + clip_matches["non_drug"] + 1e-10), 1.0)
                accuracy = 0.0 if confidence == 0 else 1.0

                details = {
                    "yolo_objects": yolo_objects,
                    "clip_matches": {"drug": clip_matches["drug"], "non_drug": clip_matches["non_drug"]},
                    "keywords": detected_keywords,
                    "accuracy": accuracy,
                    "accuracy_percent": f"{accuracy * 100:.2f}%"
                }

                result = {
                    "index": index,
                    "is_drug_related": "RELATED TO DRUGS 🔥" if is_drug_related else "NOT RELATED TO DRUGS ✅",
                    "score": score,
                    "confidence": confidence,
                    "confidence_percent": f"{confidence * 100:.2f}%",
                    "details": details,
                    "image_base64": img_base64,
                    "status": "success"
                }
                results.append(result)
                if is_drug_related:
                    drug_related_count += 1
            except Exception as e:
                logger.error(f"Error processing image {index}: {e}")
                results.append({
                    "index": index,
                    "status": "error",
                    "error": str(e)
                })

        return {
            "status": "success",
            "results": results,
            "summary": {
                "total_images": len(images),
                "drug_related_count": drug_related_count,
                "non_drug_count": len(images) - drug_related_count
            }
        }
    except Exception as e:
        logger.error(f"Error in analyze_image: {e}")
        return JSONResponse(
            status_code=500,
            content={"status": "error", "message": f"Internal server error: {str(e)}"}
        )