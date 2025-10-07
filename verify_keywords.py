# verify_keywords.py
import keywords

print("Drug Keywords:", len(keywords.drug_keywords))
print("Coded Slang:", len(keywords.coded_slang))
print("Drug Hashtags:", len(keywords.drug_hashtags))
print("Suspicious Phrases:", len(keywords.suspicious_phrases))
print("Transaction Phrases:", len(keywords.transaction_phrases))
print("Drug Emoji Map:", len(keywords.drug_emoji_map))
print("Safe Context Words:", len(keywords.safe_context_words))
print("Ambiguous Keywords:", len(keywords.ambiguous_keywords))