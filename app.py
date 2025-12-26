# app.py (Updated for 7 categories + in-session history + TXT download)
import os
import re
import joblib
import json
import nltk
import io
from datetime import datetime
from flask import Flask, render_template, request, jsonify, send_file
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import sent_tokenize

app = Flask(__name__)

# ------------------- SESSION STATE --------------------
SERVER_START_TIME = datetime.now()
# All sentences classified in THIS server session only
# Each item: {timestamp, category, sentence}
SESSION_SENTENCES = []

# ------------------- NLTK SETUP --------------------
nltk.download("stopwords", quiet=True)
nltk.download("punkt", quiet=True)
english_stopwords = set(stopwords.words("english"))
# ✅ Keep stopwords consistent with training
extra_stopwords = {
    "said",
    "says",
    "say",
    "report",
    "reported",
    "breaking",
    "video",
    "live",
    "update",
}
english_stopwords |= extra_stopwords
stemmer = PorterStemmer()


# ------------------- MODEL LOADING --------------------
def load_model_and_config():
    """Load model, classes, and configuration"""
    MODEL_PATH = os.path.join("models", "news_classifier.pkl")
    MAPPING_PATH = os.path.join("models", "label_mapping.json")

    if not os.path.exists(MODEL_PATH):
        print(f"❌ Model not found at {MODEL_PATH}")
        print("   Please run train_model.py first to create the model")
        return None, [], {}, {}, {}

    try:
        # Load model
        model = joblib.load(MODEL_PATH)
        print(f"✅ Model loaded successfully")

        # Get classes directly from model
        model_classes = list(model.classes_)
        print(f"   Found {len(model_classes)} classes in model")
        print(f"   Sample classes: {model_classes[:10]}")

        # Try to load label mapping if exists
        label_mapping = {}
        if os.path.exists(MAPPING_PATH):
            with open(MAPPING_PATH, "r") as f:
                label_mapping = json.load(f)
            print(f"   Label mapping loaded with {len(label_mapping)} entries")
        else:
            print("   No label mapping found, using default mapping")

        # ✅ Load training metadata if available
        metadata = {}
        METADATA_PATH = os.path.join("models", "training_metadata.json")
        if os.path.exists(METADATA_PATH):
            with open(METADATA_PATH, "r") as f:
                metadata = json.load(f)
            print("   Training metadata loaded")
        else:
            print("   No training metadata found")

        # ✅ Load classification report if available
        classification_report_data = {}
        REPORT_PATH = os.path.join("models", "classification_report.json")
        if os.path.exists(REPORT_PATH):
            with open(REPORT_PATH, "r") as f:
                classification_report_data = json.load(f)
            print("   Classification report loaded")
        else:
            print("   No classification report found")

        return model, model_classes, label_mapping, metadata, classification_report_data

    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return None, [], {}, {}, {}


# Load model on startup
try:
    model, MODEL_CLASSES, LABEL_MAPPING, TRAINING_METADATA, CLASSIFICATION_REPORT = (
        load_model_and_config()
    )
    if model is None:
        print("⚠️ Model not loaded. The application will not work properly.")
        print("   Please run: python train_model.py")
except Exception as e:
    print(f"❌ Fatal error during model loading: {e}")
    model = None
    MODEL_CLASSES = []
    LABEL_MAPPING = {}
    TRAINING_METADATA = {}
    CLASSIFICATION_REPORT = {}


# ------------------- TEXT PROCESSING --------------------
def preprocess_text(text: str) -> str:
    """Clean + lowercase + remove stopwords + stemming."""
    if not isinstance(text, str):
        return ""

    # Remove URLs and special characters
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)
    text = re.sub(r"[^a-zA-Z\s.!?]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    if not text:
        return ""

    text = text.lower().split()
    filtered = [
        stemmer.stem(t) for t in text if t not in english_stopwords and len(t) > 2
    ]
    return " ".join(filtered)


def split_sentences(text: str):
    """Improved sentence splitting using NLTK's sent_tokenize."""
    text = str(text).strip()
    if not text:
        return []

    sentences = sent_tokenize(text)
    return [s.strip() for s in sentences if s.strip()]


# ------------------- TOPIC MAPPING (7 CATEGORIES) --------------------
DEFAULT_MAPPING = {
    # POLITICS
    "POLITICS": "Politics",
    "POLITICAL": "Politics",
    "GOVERNMENT": "Politics",
    "ELECTION": "Politics",
    "CONGRESS": "Politics",
    # ENTERTAINMENT
    "ENTERTAINMENT": "Entertainment",
    "COMEDY": "Entertainment",
    "ARTS": "Entertainment",
    "ARTS & CULTURE": "Entertainment",
    "CULTURE": "Entertainment",
    "MOVIES": "Entertainment",
    "TELEVISION": "Entertainment",
    "CELEBRITY": "Entertainment",
    "MUSIC": "Entertainment",
    # WORLD NEWS
    "WORLD NEWS": "World News",
    "WORLDPOST": "World News",
    "THE WORLDPOST": "World News",
    "U.S. NEWS": "World News",
    "INTERNATIONAL": "World News",
    "GLOBAL": "World News",
    "FOREIGN": "World News",
    # BUSINESS
    "BUSINESS": "Business",
    "MONEY": "Business",
    "ECONOMY": "Business",
    "FINANCE": "Business",
    "STOCK": "Business",
    "MARKET": "Business",
    "INVESTMENT": "Business",
    "COMPANY": "Business",
    "CORPORATE": "Business",
    # SCIENCE/TECH
    "SCIENCE": "Science/Tech",
    "TECH": "Science/Tech",
    "TECHNOLOGY": "Science/Tech",
    "SCI/TECH": "Science/Tech",
    "INNOVATION": "Science/Tech",
    "RESEARCH": "Science/Tech",
    "DIGITAL": "Science/Tech",
    "AI": "Science/Tech",
    "ARTIFICIAL INTELLIGENCE": "Science/Tech",
    # SPORTS
    "SPORTS": "Sports",
    "SPORT": "Sports",
    "FOOTBALL": "Sports",
    "BASKETBALL": "Sports",
    "BASEBALL": "Sports",
    "TENNIS": "Sports",
    "OLYMPICS": "Sports",
    "ATHLETE": "Sports",
    "GAME": "Sports",
    "CHAMPIONSHIP": "Sports",
    # OTHERS
    "WELLNESS": "Others",
    "HEALTH": "Others",
    "TRAVEL": "Others",
    "STYLE": "Others",
    "BEAUTY": "Others",
    "FASHION": "Others",
    "PARENTING": "Others",
    "FOOD": "Others",
    "DRINK": "Others",
    "RECIPE": "Others",
    "HOME": "Others",
    "LIVING": "Others",
    "EDUCATION": "Others",
    "SCHOOL": "Others",
    "RELIGION": "Others",
    "ENVIRONMENT": "Others",
    "GREEN": "Others",
    "CLIMATE": "Others",
    "IMPACT": "Others",
    "SOCIAL": "Others",
    "CRIME": "Others",
    "LAW": "Others",
    "WEDDINGS": "Others",
    "DIVORCE": "Others",
    "RELATIONSHIPS": "Others",
}


def map_to_main_topic(label: str) -> str:
    """Map dataset label -> one of 7 categories."""
    if not label:
        return "Others"

    label_upper = str(label).upper()

    # First check the loaded mapping
    if label_upper in LABEL_MAPPING:
        return LABEL_MAPPING[label_upper]

    # Check default mapping (exact matches)
    if label_upper in DEFAULT_MAPPING:
        return DEFAULT_MAPPING[label_upper]

    # Partial matches
    politics_keywords = [
        "POLITIC",
        "GOVERN",
        "ELECT",
        "SENATE",
        "PARLIAMENT",
        "MINISTER",
        "PRESIDENT",
        "CONGRESS",
    ]
    if any(keyword in label_upper for keyword in politics_keywords):
        return "Politics"

    entertainment_keywords = [
        "ENTERTAIN",
        "MOVIE",
        "FILM",
        "TV",
        "CELEB",
        "ACTOR",
        "ACTRESS",
        "MUSIC",
        "SHOW",
        "THEATER",
    ]
    if any(keyword in label_upper for keyword in entertainment_keywords):
        return "Entertainment"

    world_keywords = [
        "WORLD",
        "INTERNATIONAL",
        "GLOBAL",
        "FOREIGN",
        "NATION",
        "COUNTRY",
    ]
    if any(keyword in label_upper for keyword in world_keywords):
        return "World News"

    business_keywords = [
        "BUSINESS",
        "ECONOM",
        "FINANC",
        "STOCK",
        "MARKET",
        "TRADE",
        "INDUSTRY",
        "COMPANY",
        "CORPORATION",
    ]
    if any(keyword in label_upper for keyword in business_keywords):
        return "Business"

    tech_keywords = [
        "SCIENCE",
        "TECH",
        "DIGITAL",
        "COMPUTER",
        "SOFTWARE",
        "INTERNET",
        "MOBILE",
        "ROBOT",
        "AI",
        "DATA",
    ]
    if any(keyword in label_upper for keyword in tech_keywords):
        return "Science/Tech"

    sports_keywords = [
        "SPORT",
        "FOOTBALL",
        "BASKETBALL",
        "BASEBALL",
        "TENNIS",
        "GOLF",
        "ATHLET",
        "COACH",
        "TEAM",
        "PLAYER",
    ]
    if any(keyword in label_upper for keyword in sports_keywords):
        return "Sports"

    return "Others"


CATEGORIES = [
    "Politics",
    "Entertainment",
    "World News",
    "Business",
    "Science/Tech",
    "Sports",
    "Others",
]


# ------------------- FLASK ROUTES --------------------
@app.route("/", methods=["GET", "POST"])
def index():
    global SESSION_SENTENCES

    grouped = {cat: [] for cat in CATEGORIES}
    error_message = None
    total_sentences = 0
    model_status = "Loaded" if model else "Not Loaded"
    last_run = None  # details for this request only

    # Debug: Show what categories the model knows
    if model and MODEL_CLASSES:
        print(f"\n🔍 Model knows these {len(MODEL_CLASSES)} categories:")
        print("   " + ", ".join(MODEL_CLASSES[:15]) + "...")

    if request.method == "POST":
        if model is None:
            error_message = """
            ❌ Model not loaded. Please train the model first.<br>
            Run this command in your terminal: <code>python train_model.py</code>
            """
        else:
            text_input = request.form.get("news_text", "").strip()
            file = request.files.get("file")

            sentences = []

            # Process textarea input
            if text_input:
                sentences.extend(split_sentences(text_input))

            # Process file input
            if file and file.filename:
                if file.filename.endswith(".txt"):
                    try:
                        content = file.read().decode("utf-8", errors="ignore")
                        sentences.extend(split_sentences(content))
                    except Exception as e:
                        error_message = f"Error reading file: {str(e)}"
                else:
                    error_message = "Please upload only .txt files"

            # Filter and process sentences
            sentences = [s for s in sentences if s.strip()]
            total_sentences = len(sentences)

            if sentences and not error_message:
                try:
                    cleaned = [preprocess_text(s) for s in sentences]
                    preds = model.predict(cleaned)

                    print(f"\n🔍 Processing {total_sentences} sentences:")
                    print("-" * 60)

                    history_items = []
                    category_counts = {cat: 0 for cat in CATEGORIES}
                    timestamp_str = datetime.now().isoformat(timespec="seconds")

                    for sent, raw_label in zip(sentences, preds):
                        main_topic = map_to_main_topic(raw_label)
                        grouped[main_topic].append(sent)
                        category_counts[main_topic] += 1

                        print(f"📝 '{sent[:60]}...'")
                        print(f"   → Raw prediction: {raw_label}")
                        print(f"   → Mapped to: {main_topic}")
                        print()

                        history_items.append(
                            {
                                "sentence": sent,
                                "raw_label": str(raw_label),
                                "main_category": main_topic,
                            }
                        )

                        # 🔹 Append to session history (all runs in one list)
                        SESSION_SENTENCES.append(
                            {
                                "timestamp": timestamp_str,
                                "category": main_topic,
                                "sentence": sent,
                            }
                        )

                    print("✅ Classification complete!")

                    last_run = {
                        "timestamp": timestamp_str,
                        "total_sentences": total_sentences,
                        "items": history_items,
                        "category_counts": category_counts,
                    }

                except Exception as e:
                    error_message = f"Prediction error: {str(e)}"
                    print(f"❌ Prediction error: {e}")

    return render_template(
        "dashboard.html",
        grouped=grouped,
        categories=CATEGORIES,
        error_message=error_message,
        total_sentences=total_sentences,
        model_status=model_status,
        metadata=TRAINING_METADATA,
        classification_report=CLASSIFICATION_REPORT,
        last_run=last_run,
        session_sentences=SESSION_SENTENCES,
    )


@app.route("/download-txt", methods=["GET"])
def download_txt():
    """Download ALL classified sentences for this server session as TXT."""
    global SESSION_SENTENCES

    if not SESSION_SENTENCES:
        return "No classification history in this session yet.", 404

    # Group sentences by timestamp (one block per run)
    runs = []
    current_ts = None
    current_items = []

    for item in SESSION_SENTENCES:
        ts = item["timestamp"]
        if current_ts is None:
            current_ts = ts
        if ts != current_ts:
            # close previous run
            runs.append({"timestamp": current_ts, "items": current_items})
            current_ts = ts
            current_items = []
        current_items.append(item)

    # add last run
    if current_ts is not None and current_items:
        runs.append({"timestamp": current_ts, "items": current_items})

    lines = []
    lines.append(
        f"News Classification Session (started at {SERVER_START_TIME.isoformat(timespec='seconds')})"
    )
    lines.append("-" * 80)

    for idx, run in enumerate(runs, 1):
        ts = run["timestamp"]
        items = run["items"]
        lines.append(f"=== Run at {ts} | total sentences: {len(items)} ===")
        for it in items:
            lines.append(f"[{it['category']}] {it['sentence']}")
        if idx != len(runs):
            lines.append("")  # blank line between runs

    text_content = "\n".join(lines)
    buf = io.BytesIO(text_content.encode("utf-8"))

    return send_file(
        buf,
        mimetype="text/plain",
        as_attachment=True,
        download_name="news_classifications_session.txt",
    )


@app.route("/train", methods=["GET"])
def train_model():
    """Route to train the model from the web interface"""
    try:
        import subprocess

        result = subprocess.run(
            ["python", "train_model.py"], capture_output=True, text=True
        )

        if result.returncode == 0:
            global model, MODEL_CLASSES, LABEL_MAPPING, TRAINING_METADATA, CLASSIFICATION_REPORT
            (
                model,
                MODEL_CLASSES,
                LABEL_MAPPING,
                TRAINING_METADATA,
                CLASSIFICATION_REPORT,
            ) = load_model_and_config()
            return jsonify(
                {
                    "success": True,
                    "message": "Model trained successfully!",
                    "output": result.stdout,
                }
            )
        else:
            return jsonify(
                {"success": False, "message": "Training failed", "error": result.stderr}
            )
    except Exception as e:
        return jsonify({"success": False, "message": f"Error: {str(e)}"})


@app.route("/model-info", methods=["GET"])
def model_info():
    """Get information about the loaded model"""
    info = {
        "loaded": model is not None,
        "num_classes": len(MODEL_CLASSES) if model else 0,
        "categories": CATEGORIES,
        "sample_classes": MODEL_CLASSES[:10] if MODEL_CLASSES else [],
    }
    if TRAINING_METADATA:
        info["accuracy"] = TRAINING_METADATA.get("accuracy")
        info["model_version"] = TRAINING_METADATA.get("model_version")
        info["training_date"] = TRAINING_METADATA.get("training_date")
    return jsonify(info)


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("📰 NEWS CLASSIFIER - 7 CATEGORIES")
    print("=" * 60)
    print(
        "Categories: Politics, Entertainment, World News, Business, Science/Tech, Sports, Others"
    )
    print("-" * 60)

    if model:
        print(f"✅ Model Status: LOADED")
        print(f"   Number of classes: {len(MODEL_CLASSES)}")
        print(f"   Target categories: {', '.join(CATEGORIES)}")
    else:
        print("❌ Model Status: NOT LOADED")
        print("   To train the model, run: python train_model.py")
        print("   Make sure 'News_Category_Dataset_v3.json' is in the project folder")

    print("\n🌐 Starting web server...")
    print("   Open http://localhost:5000 in your browser")
    print("=" * 60)

    app.run(host="0.0.0.0", port=5000, debug=True)
