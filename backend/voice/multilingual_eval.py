"""Curated multilingual evaluation dataset for English, Hindi, and Hinglish.

Provides at least 30 English, 30 Hindi (Devanagari), 40 Hinglish, 20 code-switched,
and 20 Hindi/Hinglish desktop action command samples covering short commands, noisy
inputs, Indian English phrasing, technical vocabulary, Romanized spelling variations,
and English app names embedded inside Hindi sentences.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

DatasetCategory = Literal[
    "english",
    "hindi",
    "hinglish",
    "code_switched",
    "desktop_command",
]


@dataclass(frozen=True)
class MultilingualSample:
    """Single labeled evaluation sample."""

    sample_id: str
    category: DatasetCategory
    text: str
    expected_language: Literal["en", "hi", "hinglish"]
    expected_code_switched: bool = False
    expected_intent: str | None = None
    expected_entities: dict[str, object] | None = None
    difficulty_tag: str = "standard"


ENGLISH_SAMPLES: tuple[MultilingualSample, ...] = (
    MultilingualSample("en-01", "english", "Good morning Jarvis, what is the weather today?", "en"),
    MultilingualSample("en-02", "english", "Explain recursion in English.", "en"),
    MultilingualSample(
        "en-03", "english", "Open Google Chrome.", "en", expected_intent="open_desktop_app"
    ),
    MultilingualSample(
        "en-04",
        "english",
        "Search Python tutorials on YouTube.",
        "en",
        expected_intent="youtube_search",
    ),
    MultilingualSample(
        "en-05", "english", "What time is it right now?", "en", expected_intent="time"
    ),
    MultilingualSample(
        "en-06", "english", "Play the next song.", "en", expected_intent="media_control"
    ),
    MultilingualSample(
        "en-07", "english", "Turn the volume up a bit.", "en", expected_intent="media_control"
    ),
    MultilingualSample(
        "en-08",
        "english",
        "Take a screenshot of the screen.",
        "en",
        expected_intent="screenshot",
    ),
    MultilingualSample(
        "en-09",
        "english",
        "Find my resume PDF on this computer.",
        "en",
        expected_intent="file_search",
    ),
    MultilingualSample("en-10", "english", "Open my downloads folder.", "en"),
    MultilingualSample(
        "en-11", "english", "Can you explain how async await works in Python?", "en"
    ),
    MultilingualSample(
        "en-12", "english", "Pause the video please.", "en", expected_intent="media_control"
    ),
    MultilingualSample(
        "en-13", "english", "Resume playback now.", "en", expected_intent="media_control"
    ),
    MultilingualSample("en-14", "english", "Start the camera.", "en", expected_intent="camera"),
    MultilingualSample("en-15", "english", "Stop the camera.", "en", expected_intent="webcam_stop"),
    MultilingualSample(
        "en-16", "english", "Lower the volume.", "en", expected_intent="media_control"
    ),
    MultilingualSample(
        "en-17", "english", "Play the previous track.", "en", expected_intent="media_control"
    ),
    MultilingualSample("en-18", "english", "What is today's date?", "en", expected_intent="date"),
    MultilingualSample("en-19", "english", "Open VS Code and prepare my workspace.", "en"),
    MultilingualSample(
        "en-20", "english", "Summarize the last three bullet points concisely.", "en"
    ),
    MultilingualSample(
        "en-21",
        "english",
        "Please revert back on that GitHub pull request today.",
        "en",
        difficulty_tag="indian_english",
    ),
    MultilingualSample(
        "en-22",
        "english",
        "Kindly do the needful and check my internet connection.",
        "en",
        difficulty_tag="indian_english",
    ),
    MultilingualSample(
        "en-23",
        "english",
        "Open Calculator.",
        "en",
        expected_intent="open_desktop_app",
        difficulty_tag="short_command",
    ),
    MultilingualSample(
        "en-24",
        "english",
        "Check system status.",
        "en",
        expected_intent="system_info",
        difficulty_tag="short_command",
    ),
    MultilingualSample(
        "en-25",
        "english",
        "Search Groq Whisper documentation on Google.",
        "en",
        expected_intent="search_web",
    ),
    MultilingualSample(
        "en-26",
        "english",
        "Remember that my favorite IDE is VS Code.",
        "en",
        expected_intent="memory_save",
    ),
    MultilingualSample(
        "en-27",
        "english",
        "What do you remember about my project?",
        "en",
        expected_intent="memory_retrieve",
    ),
    MultilingualSample(
        "en-28",
        "english",
        "Set a reminder for tomorrow at 9 AM.",
        "en",
        expected_intent="reminder",
    ),
    MultilingualSample(
        "en-29", "english", "Compare JavaScript promises and callbacks clearly.", "en"
    ),
    MultilingualSample("en-30", "english", "What is on my screen right now?", "en"),
)


HINDI_SAMPLES: tuple[MultilingualSample, ...] = (
    MultilingualSample("hi-01", "hindi", "नमस्ते जार्विस, आज आप कैसे हैं?", "hi"),
    MultilingualSample(
        "hi-02",
        "hindi",
        "मुझे रिकर्शन हिंदी में समझाओ।",
        "hi",
        difficulty_tag="hindi_technical_vocab",
    ),
    MultilingualSample("hi-03", "hindi", "आज मौसम कैसा है?", "hi", expected_intent="weather"),
    MultilingualSample("hi-04", "hindi", "अभी समय क्या हुआ है?", "hi", expected_intent="time"),
    MultilingualSample("hi-05", "hindi", "आज की तारीख क्या है?", "hi", expected_intent="date"),
    MultilingualSample(
        "hi-06", "hindi", "कृपया अगला गाना चलाओ।", "hi", expected_intent="media_control"
    ),
    MultilingualSample(
        "hi-07", "hindi", "पिछला गाना चलाओ।", "hi", expected_intent="media_control"
    ),
    MultilingualSample(
        "hi-08", "hindi", "आवाज़ थोड़ा बढ़ा दो।", "hi", expected_intent="media_control"
    ),
    MultilingualSample("hi-09", "hindi", "आवाज़ कम करो।", "hi", expected_intent="media_control"),
    MultilingualSample(
        "hi-10", "hindi", "वीडियो रोक दो।", "hi", expected_intent="media_control"
    ),
    MultilingualSample(
        "hi-11", "hindi", "वीडियो दोबारा चलाओ।", "hi", expected_intent="media_control"
    ),
    MultilingualSample(
        "hi-12", "hindi", "स्क्रीनशॉट ले लो।", "hi", expected_intent="screenshot"
    ),
    MultilingualSample(
        "hi-13", "hindi", "दूसरी फ़ाइल खोलो।", "hi", expected_intent="context_select"
    ),
    MultilingualSample("hi-14", "hindi", "भारत के इतिहास पर एक संक्षिप्त टिप्पणी लिखो।", "hi"),
    MultilingualSample(
        "hi-15",
        "hindi",
        "डेटाबेस क्या होता है और यह कैसे काम करता है?",
        "hi",
        difficulty_tag="hindi_technical_vocab",
    ),
    MultilingualSample(
        "hi-16",
        "hindi",
        "कृत्रिम बुद्धिमत्ता के मुख्य लाभ बताइए।",
        "hi",
        difficulty_tag="hindi_technical_vocab",
    ),
    MultilingualSample("hi-17", "hindi", "तुम मेरी कौन-कौन सी मदद कर सकते हो?", "hi"),
    MultilingualSample("hi-18", "hindi", "सुबह उठने के लिए तीन अच्छे सुझाव दो।", "hi"),
    MultilingualSample(
        "hi-19",
        "hindi",
        "कंप्यूटर की मेमोरी और स्टोरेज में क्या अंतर है?",
        "hi",
        difficulty_tag="hindi_technical_vocab",
    ),
    MultilingualSample("hi-20", "hindi", "मुझे ध्यान लगाने का आसान तरीका बताओ।", "hi"),
    MultilingualSample("hi-21", "hindi", "प्रोग्रामिंग सीखने की शुरुआत कैसे करनी चाहिए?", "hi"),
    MultilingualSample(
        "hi-22",
        "hindi",
        "मशीन लर्निंग और डीप लर्निंग में मुख्य अंतर क्या है?",
        "hi",
        difficulty_tag="hindi_technical_vocab",
    ),
    MultilingualSample("hi-23", "hindi", "सुरक्षित पासवर्ड बनाने के पांच नियम बताओ।", "hi"),
    MultilingualSample("hi-24", "hindi", "आज के लिए एक छोटा कार्य सूची बनाओ।", "hi"),
    MultilingualSample(
        "hi-25",
        "hindi",
        "ऑपरेटिंग सिस्टम का मुख्य कार्य क्या होता है?",
        "hi",
        difficulty_tag="hindi_technical_vocab",
    ),
    MultilingualSample("hi-26", "hindi", "कृपया इसे सरल हिंदी में समझाओ।", "hi"),
    MultilingualSample(
        "hi-27",
        "hindi",
        "नेटवर्किंग में आईपी एड्रेस का क्या महत्व है?",
        "hi",
        difficulty_tag="hindi_technical_vocab",
    ),
    MultilingualSample("hi-28", "hindi", "मुझे यात्रा की तैयारी के लिए एक सूची बनाकर दो।", "hi"),
    MultilingualSample(
        "hi-29",
        "hindi",
        "क्लाउड कंप्यूटिंग का उपयोग क्यों किया जाता है?",
        "hi",
        difficulty_tag="hindi_technical_vocab",
    ),
    MultilingualSample("hi-30", "hindi", "इस विषय पर तीन मुख्य बिंदु बताओ।", "hi"),
)


HINGLISH_SAMPLES: tuple[MultilingualSample, ...] = (
    MultilingualSample(
        "hg-01", "hinglish", "Jarvis, aaj weather kaisa hai?", "hinglish", expected_intent="weather"
    ),
    MultilingualSample("hg-02", "hinglish", "Mujhe Python ka code explain karo.", "hinglish"),
    MultilingualSample(
        "hg-03", "hinglish", "Jarvis, mujhe recursion simple way mein samjha.", "hinglish"
    ),
    MultilingualSample(
        "hg-04",
        "hinglish",
        "Kal ke liye reminder set kar do.",
        "hinglish",
        expected_intent="reminder",
    ),
    MultilingualSample(
        "hg-05", "hinglish", "Abhi kitna baj raha hai?", "hinglish", expected_intent="time"
    ),
    MultilingualSample(
        "hg-06", "hinglish", "Aaj kaun si tarikh hai?", "hinglish", expected_intent="date"
    ),
    MultilingualSample(
        "hg-07", "hinglish", "Yaar, JavaScript aur TypeScript mein difference batao.", "hinglish"
    ),
    MultilingualSample(
        "hg-08",
        "hinglish",
        "Mera laptop volume thoda kam kar do.",
        "hinglish",
        expected_intent="media_control",
    ),
    MultilingualSample(
        "hg-09",
        "hinglish",
        "Thoda volume increase kar.",
        "hinglish",
        expected_intent="media_control",
    ),
    MultilingualSample(
        "hg-10", "hinglish", "Awaaz zyada kar do.", "hinglish", expected_intent="media_control"
    ),
    MultilingualSample(
        "hg-11",
        "hinglish",
        "Awaz kam kardo bhai.",
        "hinglish",
        expected_intent="media_control",
        difficulty_tag="romanized_spelling_variation",
    ),
    MultilingualSample(
        "hg-12",
        "hinglish",
        "Krom khol do.",
        "hinglish",
        difficulty_tag="romanized_spelling_variation",
    ),
    MultilingualSample(
        "hg-13", "hinglish", "Mujhe API aur REST ka matlab simple Hindi mein batao.", "hinglish"
    ),
    MultilingualSample(
        "hg-14", "hinglish", "GitHub par pull request kaise banate hain?", "hinglish"
    ),
    MultilingualSample(
        "hg-15", "hinglish", "VS Code mein debugging shortcut kaun se hote hain?", "hinglish"
    ),
    MultilingualSample(
        "hg-16",
        "hinglish",
        "Aaj ka schedule thoda tight hai, plan banane mein madad karo.",
        "hinglish",
    ),
    MultilingualSample("hg-17", "hinglish", "Ek mast chai banane ki recipe batao.", "hinglish"),
    MultilingualSample(
        "hg-18", "hinglish", "Subah jaldi uthne ke liye kya karna chahiye?", "hinglish"
    ),
    MultilingualSample(
        "hg-19", "hinglish", "Interview ke liye Python questions tayyar karwa do.", "hinglish"
    ),
    MultilingualSample(
        "hg-20", "hinglish", "ChatGPT aur Groq mein speed ka kya farq hai?", "hinglish"
    ),
    MultilingualSample(
        "hg-21", "hinglish", "Yeh error kyun aa raha hai, zara check karke batao.", "hinglish"
    ),
    MultilingualSample(
        "hg-22", "hinglish", "Kya tum meri file dhundne mein help kar sakte ho?", "hinglish"
    ),
    MultilingualSample(
        "hg-23", "hinglish", "Is topic ko 3 bullet points mein samjhao.", "hinglish"
    ),
    MultilingualSample(
        "hg-24", "hinglish", "Mujhe database indexing ka concept clear karo.", "hinglish"
    ),
    MultilingualSample(
        "hg-25",
        "hinglish",
        "Docker container aur virtual machine mein kya antar hai?",
        "hinglish",
    ),
    MultilingualSample(
        "hg-26", "hinglish", "Thoda fast reply do yaar, time kam hai.", "hinglish"
    ),
    MultilingualSample(
        "hg-27",
        "hinglish",
        "Kal subah 8 baje gym jaane ka alarm yaad dilana.",
        "hinglish",
        expected_intent="reminder",
    ),
    MultilingualSample(
        "hg-28", "hinglish", "Mujhko machine learning roadmap step by step batao.", "hinglish"
    ),
    MultilingualSample(
        "hg-29", "hinglish", "Nahi bhai, itna lamba answer mat do, short mein batao.", "hinglish"
    ),
    MultilingualSample(
        "hg-30",
        "hinglish",
        "Ye note save kar lo ki kal client call 4 PM par hai.",
        "hinglish",
        expected_intent="note",
    ),
    MultilingualSample(
        "hg-31",
        "hinglish",
        "Kya tumhe yaad hai maine pichhli baar kya kaha tha?",
        "hinglish",
        expected_intent="memory_retrieve",
    ),
    MultilingualSample(
        "hg-32",
        "hinglish",
        "Yaad rakhna mujhe dark mode pasand hai.",
        "hinglish",
        expected_intent="memory_save",
    ),
    MultilingualSample(
        "hg-33", "hinglish", "Pehli file open karo.", "hinglish", expected_intent="context_select"
    ),
    MultilingualSample(
        "hg-34",
        "hinglish",
        "Teesri wali PDF kholo.",
        "hinglish",
        expected_intent="context_select",
        difficulty_tag="romanized_spelling_variation",
    ),
    MultilingualSample(
        "hg-35", "hinglish", "Aakhri result dikhao.", "hinglish", expected_intent="context_select"
    ),
    MultilingualSample(
        "hg-36", "hinglish", "Internet speed slow lag rahi hai, kya check karun?", "hinglish"
    ),
    MultilingualSample(
        "hg-37", "hinglish", "Aaj kaam zyada hai, ek focus timer suggest karo.", "hinglish"
    ),
    MultilingualSample(
        "hg-38", "hinglish", "Agar code crash ho raha ho toh logs kaise padhte hain?", "hinglish"
    ),
    MultilingualSample(
        "hg-39", "hinglish", "Bhai ek motivating quote sunao Hinglish mein.", "hinglish"
    ),
    MultilingualSample(
        "hg-40", "hinglish", "Is weekend Delhi ghumne ke best places batao.", "hinglish"
    ),
    MultilingualSample(
        "hg-41", "hinglish", "Kuch naya seekhne ke liye YouTube channels suggest karo.", "hinglish"
    ),
)


CODE_SWITCHED_SAMPLES: tuple[MultilingualSample, ...] = (
    MultilingualSample(
        "cs-01",
        "code_switched",
        "आज मुझे artificial intelligence समझाओ।",
        "hi",
        expected_code_switched=True,
        difficulty_tag="devanagari_plus_english",
    ),
    MultilingualSample(
        "cs-02",
        "code_switched",
        "मुझे Python और JavaScript का difference समझाओ।",
        "hi",
        expected_code_switched=True,
        difficulty_tag="devanagari_plus_english",
    ),
    MultilingualSample(
        "cs-03",
        "code_switched",
        "YouTube par machine learning tutorial search karo.",
        "hinglish",
        expected_code_switched=True,
        expected_intent="youtube_search",
    ),
    MultilingualSample(
        "cs-04",
        "code_switched",
        "मेरा Google Chrome open कर दो।",
        "hi",
        expected_code_switched=True,
        expected_intent="open_desktop_app",
        difficulty_tag="english_app_in_hindi",
    ),
    MultilingualSample(
        "cs-05",
        "code_switched",
        "VS Code में मेरी current project file खोलो।",
        "hi",
        expected_code_switched=True,
        difficulty_tag="english_app_in_hindi",
    ),
    MultilingualSample(
        "cs-06",
        "code_switched",
        "GitHub पर नया repository kaise create करते हैं?",
        "hi",
        expected_code_switched=True,
        difficulty_tag="tri_script_or_mixed",
    ),
    MultilingualSample(
        "cs-07",
        "code_switched",
        "Please is PDF को summarize कर दो।",
        "hi",
        expected_code_switched=True,
        expected_intent="document_analyze",
    ),
    MultilingualSample(
        "cs-08",
        "code_switched",
        "Check करो कि मेरा WhatsApp खुला है या नहीं।",
        "hi",
        expected_code_switched=True,
        difficulty_tag="english_app_in_hindi",
    ),
    MultilingualSample(
        "cs-09",
        "code_switched",
        "ChatGPT और Groq Whisper में कौन सा faster है?",
        "hi",
        expected_code_switched=True,
    ),
    MultilingualSample(
        "cs-10",
        "code_switched",
        "मेरा laptop volume थोड़ा कम कर दो।",
        "hi",
        expected_code_switched=True,
        expected_intent="media_control",
    ),
    MultilingualSample(
        "cs-11",
        "code_switched",
        "Actually मुझे React hooks का example चाहिए।",
        "hi",
        expected_code_switched=True,
    ),
    MultilingualSample(
        "cs-12",
        "code_switched",
        "Basically आज का deployment pipeline थोड़ा slow है।",
        "hi",
        expected_code_switched=True,
    ),
    MultilingualSample(
        "cs-13",
        "code_switched",
        "Wait, पहले Downloads folder खोलो फिर आगे बात करते हैं।",
        "hi",
        expected_code_switched=True,
    ),
    MultilingualSample(
        "cs-14",
        "code_switched",
        "Google पर Python async programming search करो।",
        "hi",
        expected_code_switched=True,
        expected_intent="search_web",
    ),
    MultilingualSample(
        "cs-15",
        "code_switched",
        "Camera बंद करो और screenshot ले लो।",
        "hi",
        expected_code_switched=True,
    ),
    MultilingualSample(
        "cs-16",
        "code_switched",
        "Jarvis, इस image में kya दिख रहा है explain please.",
        "hi",
        expected_code_switched=True,
    ),
    MultilingualSample(
        "cs-17",
        "code_switched",
        "Today's meeting के लिए quick agenda तैयार करो।",
        "hi",
        expected_code_switched=True,
    ),
    MultilingualSample(
        "cs-18",
        "code_switched",
        "System status बताओ, CPU aur memory usage कितना है?",
        "hi",
        expected_code_switched=True,
        expected_intent="system_info",
    ),
    MultilingualSample(
        "cs-19",
        "code_switched",
        "Mera background noise ignore करके सिर्फ main command सुनो।",
        "hi",
        expected_code_switched=True,
        difficulty_tag="background_noise_context",
    ),
    MultilingualSample(
        "cs-20",
        "code_switched",
        "File path D:\\python\\jarvis 3.0 में README check करो।",
        "hi",
        expected_code_switched=True,
        difficulty_tag="path_preservation",
    ),
    MultilingualSample(
        "cs-21",
        "code_switched",
        "Reminder set करो for tomorrow morning 7 AM.",
        "hi",
        expected_code_switched=True,
        expected_intent="reminder",
    ),
)


DESKTOP_COMMAND_SAMPLES: tuple[MultilingualSample, ...] = (
    MultilingualSample(
        "cmd-01",
        "desktop_command",
        "Chrome kholo",
        "hinglish",
        expected_intent="open_desktop_app",
        difficulty_tag="short_command",
    ),
    MultilingualSample(
        "cmd-02",
        "desktop_command",
        "Calculator chalao",
        "hinglish",
        expected_intent="open_desktop_app",
        difficulty_tag="short_command",
    ),
    MultilingualSample(
        "cmd-03",
        "desktop_command",
        "Google par Python search karo",
        "hinglish",
        expected_intent="search_web",
    ),
    MultilingualSample(
        "cmd-04",
        "desktop_command",
        "YouTube kholo",
        "hinglish",
        expected_intent="open_platform",
        difficulty_tag="short_command",
    ),
    MultilingualSample(
        "cmd-05",
        "desktop_command",
        "Agla gaana chalao",
        "hinglish",
        expected_intent="media_control",
    ),
    MultilingualSample(
        "cmd-06",
        "desktop_command",
        "Pichhla gaana chalao",
        "hinglish",
        expected_intent="media_control",
    ),
    MultilingualSample(
        "cmd-07",
        "desktop_command",
        "Video rok do",
        "hinglish",
        expected_intent="media_control",
        difficulty_tag="short_command",
    ),
    MultilingualSample(
        "cmd-08",
        "desktop_command",
        "Video dobara chalao",
        "hinglish",
        expected_intent="media_control",
    ),
    MultilingualSample(
        "cmd-09",
        "desktop_command",
        "Volume badha do",
        "hinglish",
        expected_intent="media_control",
        difficulty_tag="short_command",
    ),
    MultilingualSample(
        "cmd-10",
        "desktop_command",
        "Awaaz kam karo",
        "hinglish",
        expected_intent="media_control",
        difficulty_tag="short_command",
    ),
    MultilingualSample(
        "cmd-11",
        "desktop_command",
        "Screenshot le lo",
        "hinglish",
        expected_intent="screenshot",
        difficulty_tag="short_command",
    ),
    MultilingualSample(
        "cmd-12",
        "desktop_command",
        "Resume dhoondo",
        "hinglish",
        expected_intent="file_search",
    ),
    MultilingualSample(
        "cmd-13",
        "desktop_command",
        "Dusri file kholo",
        "hinglish",
        expected_intent="context_select",
        expected_entities={"index": 2},
    ),
    MultilingualSample(
        "cmd-14",
        "desktop_command",
        "Camera on karo",
        "hinglish",
        expected_intent="camera",
        difficulty_tag="short_command",
    ),
    MultilingualSample(
        "cmd-15",
        "desktop_command",
        "Camera band karo",
        "hinglish",
        expected_intent="webcam_stop",
        difficulty_tag="short_command",
    ),
    MultilingualSample(
        "cmd-16",
        "desktop_command",
        "Thoda volume increase kar.",
        "hinglish",
        expected_intent="media_control",
    ),
    MultilingualSample(
        "cmd-17",
        "desktop_command",
        "Awaaz zyada kar do.",
        "hinglish",
        expected_intent="media_control",
    ),
    MultilingualSample(
        "cmd-18",
        "desktop_command",
        "Google pe Python search kar.",
        "hinglish",
        expected_intent="search_web",
    ),
    MultilingualSample(
        "cmd-19",
        "desktop_command",
        "Meri downloads folder kholo.",
        "hinglish",
        expected_intent="file_open",
    ),
    MultilingualSample(
        "cmd-20",
        "desktop_command",
        "Is image mein kya hai?",
        "hinglish",
        expected_intent="image_question_answer",
    ),
    MultilingualSample(
        "cmd-21",
        "desktop_command",
        "Is PDF ko summarize karo.",
        "hinglish",
        expected_intent="document_analyze",
    ),
    MultilingualSample(
        "cmd-22",
        "desktop_command",
        "Kal ke liye reminder set kar do.",
        "hinglish",
        expected_intent="reminder",
    ),
    MultilingualSample(
        "cmd-23",
        "desktop_command",
        "यूट्यूब पर python tutorial खोजो।",
        "hi",
        expected_intent="youtube_search",
        expected_code_switched=True,
    ),
    MultilingualSample(
        "cmd-24",
        "desktop_command",
        "क्रोम खोलो।",
        "hi",
        expected_intent="open_desktop_app",
        difficulty_tag="short_command",
    ),
)


ALL_MULTILINGUAL_SAMPLES: tuple[MultilingualSample, ...] = (
    ENGLISH_SAMPLES
    + HINDI_SAMPLES
    + HINGLISH_SAMPLES
    + CODE_SWITCHED_SAMPLES
    + DESKTOP_COMMAND_SAMPLES
)


def dataset_summary() -> dict[str, int]:
    """Return counts per dataset category plus total size."""
    return {
        "english": len(ENGLISH_SAMPLES),
        "hindi": len(HINDI_SAMPLES),
        "hinglish": len(HINGLISH_SAMPLES),
        "code_switched": len(CODE_SWITCHED_SAMPLES),
        "desktop_command": len(DESKTOP_COMMAND_SAMPLES),
        "total": len(ALL_MULTILINGUAL_SAMPLES),
    }


__all__ = [
    "ALL_MULTILINGUAL_SAMPLES",
    "CODE_SWITCHED_SAMPLES",
    "DESKTOP_COMMAND_SAMPLES",
    "DatasetCategory",
    "ENGLISH_SAMPLES",
    "HINGLISH_SAMPLES",
    "HINDI_SAMPLES",
    "MultilingualSample",
    "dataset_summary",
]
