"""Language detection for user queries and fixed bilingual UI strings.

Static safety notices are templated, not LLM-generated, so the wording of warnings is reviewed
once and never drifts.
"""

from __future__ import annotations

import re

from app.ingestion.enrichment.classifier import detect_language

_ROMAN_HINDI = re.compile(
    r"\b(kya|kaise|kab|kitna|kitni|kaun|konsa|kis|mein|me|ka|ki|ke|ko|hai|hain|karein|karen|"
    r"dalna|daalna|dalein|chhidkav|chidkav|kheti|fasal|khad|beej|rog|keet|upay|dawai|dawa)\b",
    re.IGNORECASE,
)


def detect_query_language(text: str) -> str:
    """'hi' for Devanagari or clearly romanised Hindi (Hinglish), else 'en'."""
    if detect_language(text) == "hi":
        return "hi"
    words = re.findall(r"[A-Za-z]+", text)
    if words and len(_ROMAN_HINDI.findall(text)) / len(words) >= 0.2:
        return "hi"
    return "en"


STRINGS: dict[str, dict[str, str]] = {
    "en": {
        "answer": "Answer",
        "what_to_do": "What to do",
        "information": "Information",
        "precautions": "Safety precautions",
        "applies_to": "Applies to",
        "crop": "Crop",
        "region": "Region",
        "season": "Season",
        "not_covered": "Not covered / uncertain",
        "sources": "Sources",
        "pesticide_notice": (
            "Use only pesticides registered by CIBRC for this crop and pest. Follow the dose, "
            "dilution and waiting period printed on the product label, wear gloves, mask and full "
            "clothing while spraying, and consult your nearest Krishi Vigyan Kendra (KVK) or "
            "agriculture officer before use."
        ),
        "non_cibrc_notice": (
            "This chemical recommendation comes from ICAR/KVK guidance, not from the CIBRC "
            "registration database. Confirm its current registration for your crop before use."
        ),
        "regional_notice": (
            "No guidance specific to your location was found; the information below is general "
            "or from another region. Check with your local KVK."
        ),
        "insufficient": (
            "I could not find verified information in the available ICAR, KVK or CIBRC documents "
            "to answer this safely. Please contact your nearest Krishi Vigyan Kendra (KVK) or the "
            "Kisan Call Centre."
        ),
        "removed_claims": (
            "Some generated statements were removed because they could not be verified against "
            "the sources."
        ),
        "out_of_scope": "I can only answer questions about agriculture using verified Indian agricultural sources.",
        "clarify_default": "Which crop is affected, and what problem or symptom do you see?",
        "summary_withheld": "See the verified points below.",
    },
    "hi": {
        "answer": "उत्तर",
        "what_to_do": "क्या करें",
        "information": "जानकारी",
        "precautions": "सावधानियाँ",
        "applies_to": "किस पर लागू",
        "crop": "फसल",
        "region": "क्षेत्र",
        "season": "मौसम",
        "not_covered": "जो जानकारी उपलब्ध नहीं है / अनिश्चित",
        "sources": "स्रोत",
        "pesticide_notice": (
            "केवल वही कीटनाशक प्रयोग करें जो इस फसल और कीट के लिए CIBRC द्वारा पंजीकृत हों। "
            "उत्पाद के लेबल पर लिखी मात्रा, घोल और प्रतीक्षा अवधि का पालन करें, छिड़काव के समय "
            "दस्ताने, मास्क और पूरे कपड़े पहनें, और प्रयोग से पहले अपने नज़दीकी कृषि विज्ञान केंद्र "
            "(KVK) या कृषि अधिकारी से सलाह लें।"
        ),
        "non_cibrc_notice": (
            "यह रासायनिक सलाह ICAR/KVK दिशानिर्देशों से है, CIBRC पंजीकरण सूची से नहीं। प्रयोग से "
            "पहले अपनी फसल के लिए इसका वर्तमान पंजीकरण अवश्य जाँच लें।"
        ),
        "regional_notice": (
            "आपके क्षेत्र के लिए विशेष जानकारी नहीं मिली; नीचे दी गई जानकारी सामान्य या किसी अन्य "
            "क्षेत्र की है। अपने स्थानीय KVK से पुष्टि करें।"
        ),
        "insufficient": (
            "उपलब्ध ICAR, KVK या CIBRC दस्तावेज़ों में इस प्रश्न का सुरक्षित उत्तर देने के लिए सत्यापित "
            "जानकारी नहीं मिली। कृपया अपने नज़दीकी कृषि विज्ञान केंद्र (KVK) या किसान कॉल सेंटर से "
            "संपर्क करें।"
        ),
        "removed_claims": "कुछ कथन हटा दिए गए क्योंकि स्रोतों से उनकी पुष्टि नहीं हो सकी।",
        "out_of_scope": "मैं केवल सत्यापित भारतीय कृषि स्रोतों के आधार पर खेती से जुड़े प्रश्नों के उत्तर दे सकता हूँ।",
        "clarify_default": "कौन सी फसल प्रभावित है, और आपको क्या समस्या या लक्षण दिख रहे हैं?",
        "summary_withheld": "नीचे दिए गए सत्यापित बिंदु देखें।",
    },
}


def t(lang: str, key: str) -> str:
    return STRINGS.get(lang, STRINGS["en"]).get(key, STRINGS["en"][key])
