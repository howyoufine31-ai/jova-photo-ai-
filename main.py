"""Jova Photo AI - Telegram image editing bot.

Flow:
1. Send a photo with a caption describing the edit, OR
2. Send a photo first, then send the editing instruction as text.
3. Send more text instructions to keep editing the latest result.

Commands:
  /start    - instructions
  /new      - forget the current photo
  /original - go back to the original photo
  /file     - receive the latest image as a document/file

Required environment variables:
  TELEGRAM_BOT_TOKEN
  GEMINI_API_KEY

Optional environment variables:
  GEMINI_IMAGE_MODEL   (default: gemini-nano-banana-2.1)
  ALLOWED_USER_IDS     (comma-separated Telegram user IDs; empty = everyone)
"""

from __future__ import annotations

import base64
import io
import logging
import os
import threading
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import telebot
from google import genai
from google.genai import types
from PIL import Image, ImageOps, UnidentifiedImageError


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("jova-photo-ai")

TELEGRAM_BOT_TOKEN = (
    os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    or os.getenv("TELEGRAM_TOKEN", "").strip()
)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_IMAGE_MODEL = os.getenv(
    "GEMINI_IMAGE_MODEL", "gemini-nano-banana-2.1"
).strip()

MAX_INPUT_BYTES = 15 * 1024 * 1024
MAX_IMAGE_SIDE = 2048


def parse_allowed_user_ids() -> set[int]:
    raw = os.getenv("ALLOWED_USER_IDS", "").strip()
    if not raw:
        return set()

    allowed: set[int] = set()
    for item in raw.split(","):
        item = item.strip()
        if item.isdigit():
            allowed.add(int(item))
    return allowed


ALLOWED_USER_IDS = parse_allowed_user_ids()


@dataclass
class ChatState:
    original_image: bytes | None = None
    current_image: bytes | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)


states: dict[int, ChatState] = {}
states_lock = threading.Lock()


def get_state(chat_id: int) -> ChatState:
    with states_lock:
        if chat_id not in states:
            states[chat_id] = ChatState()
        return states[chat_id]


def user_is_allowed(message: telebot.types.Message) -> bool:
    if not ALLOWED_USER_IDS:
        return True
    return bool(message.from_user and message.from_user.id in ALLOWED_USER_IDS)


def normalize_image(data: bytes) -> bytes:
    """Validate an uploaded image and return PNG bytes.

    EXIF rotation is applied. Very large images are reduced so the request
    stays within practical API limits while keeping good quality.
    """
    if not data:
        raise ValueError("Empty image")
    if len(data) > MAX_INPUT_BYTES:
        raise ValueError("Image is larger than 15 MB")

    try:
        with Image.open(io.BytesIO(data)) as image:
            image = ImageOps.exif_transpose(image)
            image.load()

            if max(image.size) > MAX_IMAGE_SIDE:
                image.thumbnail(
                    (MAX_IMAGE_SIDE, MAX_IMAGE_SIDE),
                    Image.Resampling.LANCZOS,
                )

            if image.mode not in ("RGB", "RGBA"):
                image = image.convert("RGBA" if "A" in image.getbands() else "RGB")

            output = io.BytesIO()
            image.save(output, format="PNG", optimize=True)
            return output.getvalue()
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("The uploaded file is not a valid image") from exc


def extract_image_from_response(response) -> bytes | None:
    """Extract the first inline image returned by Gemini."""
    candidates = getattr(response, "candidates", None) or []

    for candidate in candidates:
        content = getattr(candidate, "content", None)
        parts = getattr(content, "parts", None) or []

        for part in parts:
            inline_data = getattr(part, "inline_data", None)
            data = getattr(inline_data, "data", None) if inline_data else None

            if not data:
                continue
            if isinstance(data, str):
                try:
                    return base64.b64decode(data)
                except (ValueError, TypeError):
                    continue
            if isinstance(data, (bytes, bytearray)):
                return bytes(data)

    return None


def extract_text_from_response(response) -> str:
    texts: list[str] = []
    candidates = getattr(response, "candidates", None) or []

    for candidate in candidates:
        content = getattr(candidate, "content", None)
        parts = getattr(content, "parts", None) or []
        for part in parts:
            text = getattr(part, "text", None)
            if text:
                texts.append(str(text).strip())

    return "\n".join(texts).strip()


class ImageEditor:
    def __init__(self, api_key: str, model: str) -> None:
        self.client = genai.Client(api_key=api_key)
        self.model = model

    def edit(self, image_bytes: bytes, instruction: str) -> bytes:
        prompt = f"""
Edit the provided image according to the user's instruction.

User instruction:
{instruction}

Rules:
- Follow the user's instruction as exactly as possible.
- Keep every part of the image that the user did not ask to change.
- Preserve the identity, face, body proportions, pose, and clothing of people
  unless the user explicitly asks to change them.
- Do not add text, logos, borders, or watermarks unless the user asks for them.
- Return one finished edited image.
""".strip()

        response = self.client.models.generate_content(
            model=self.model,
            contents=[
                prompt,
                types.Part.from_bytes(data=image_bytes, mime_type="image/png"),
            ],
            config=types.GenerateContentConfig(
                response_modalities=["TEXT", "IMAGE"],
            ),
        )

        output = extract_image_from_response(response)
        if output:
            return normalize_image(output)

        text = extract_text_from_response(response)
        if text:
            raise RuntimeError(f"Gemini returned text instead of an image: {text[:500]}")
        raise RuntimeError("Gemini did not return an image")

    def generate(self, instruction: str) -> bytes:
        prompt = f"""
Create one image according to the user's instruction.

User instruction:
{instruction}

Do not add text, logos, borders, or watermarks unless the user asks for them.
Return one finished image.
""".strip()

        response = self.client.models.generate_content(
            model=self.model,
            contents=[prompt],
            config=types.GenerateContentConfig(
                response_modalities=["TEXT", "IMAGE"],
            ),
        )

        output = extract_image_from_response(response)
        if output:
            return normalize_image(output)

        text = extract_text_from_response(response)
        if text:
            raise RuntimeError(f"Gemini returned text instead of an image: {text[:500]}")
        raise RuntimeError("Gemini did not return an image")


if not TELEGRAM_BOT_TOKEN:
    raise RuntimeError("TELEGRAM_BOT_TOKEN environment variable is missing")
if not GEMINI_API_KEY:
    raise RuntimeError("GEMINI_API_KEY environment variable is missing")

bot = telebot.TeleBot(TELEGRAM_BOT_TOKEN, threaded=True)
editor = ImageEditor(GEMINI_API_KEY, GEMINI_IMAGE_MODEL)


START_TEXT = """আসসালামু আলাইকুম! আমি Jova Photo AI।

ছবি edit করতে:
1. ছবি পাঠাও এবং caption-এ লেখো কী edit করতে চাও।
অথবা
2. আগে ছবি পাঠাও, তারপর আলাদা message-এ edit-এর নির্দেশ লেখো।

Edit করা ছবির ওপর আবার edit করতে শুধু নতুন নির্দেশ লিখে পাঠাও।

উদাহরণ:
• পেছনের background বদলে সমুদ্রের পাড় করে দাও
• আমার শার্টটা কালো করে দাও, মুখ একদম বদলাবে না
• ছবিটা আরও পরিষ্কার ও উজ্জ্বল করো
• পাশে একটা লাল গাড়ি বসাও

Commands:
/new - নতুন ছবি শুরু করা
/original - আসল ছবিতে ফিরে যাওয়া
/file - সর্বশেষ ছবি file হিসেবে নেওয়া
"""


def reject_if_not_allowed(message: telebot.types.Message) -> bool:
    if user_is_allowed(message):
        return False
    bot.reply_to(message, "দুঃখিত, এই bot ব্যবহারের অনুমতি তোমার নেই।")
    return True


def friendly_error(exc: Exception) -> str:
    text = str(exc).lower()

    if "429" in text or "quota" in text or "resource_exhausted" in text:
        return (
            "Gemini API-এর quota/limit শেষ হয়ে গেছে অথবা billing চালু নেই। "
            "Google AI Studio-তে API key-এর project ও billing/quota check করো।"
        )
    if "api key" in text or "401" in text or "403" in text or "permission" in text:
        return (
            "Gemini API key কাজ করছে না। Hosting-এর environment variable-এ "
            "GEMINI_API_KEY ঠিকভাবে বসানো হয়েছে কিনা check করো।"
        )
    if "model" in text and ("not found" in text or "404" in text):
        return (
            "Gemini image model পাওয়া যাচ্ছে না। GEMINI_IMAGE_MODEL-এর নাম "
            "অথবা তোমার API project-এ model access check করো।"
        )
    if "safety" in text or "blocked" in text:
        return "এই edit-টা Gemini-এর safety নিয়মে আটকে গেছে। নির্দেশটা বদলে আবার চেষ্টা করো।"
    if "larger than 15" in text:
        return "ছবিটা অনেক বড়। 15 MB-এর ছোট ছবি পাঠাও।"
    if "not a valid image" in text:
        return "এই file-টা ঠিকমতো ছবি হিসেবে পড়া যাচ্ছে না। অন্য ছবি পাঠাও।"

    return "দুঃখিত, edit করতে সমস্যা হয়েছে। একটু পরে আবার চেষ্টা করো।"


def send_result(chat_id: int, image_bytes: bytes) -> None:
    image_file = io.BytesIO(image_bytes)
    image_file.name = "jova-edited.png"
    bot.send_photo(
        chat_id,
        image_file,
        caption="হয়ে গেছে ✅\nআরও edit করতে নতুন নির্দেশ লিখে পাঠাও।",
    )


def process_instruction(
    message: telebot.types.Message,
    instruction: str,
    image_bytes: bytes | None,
) -> None:
    state = get_state(message.chat.id)

    if not state.lock.acquire(blocking=False):
        bot.reply_to(message, "আগের edit-টা এখনো চলছে। একটু অপেক্ষা করো।")
        return

    status_message = None
    try:
        status_message = bot.reply_to(message, "এডিট করতেছি… একটু অপেক্ষা করো ⏳")
        bot.send_chat_action(message.chat.id, "upload_photo")

        if image_bytes:
            result = editor.edit(image_bytes, instruction)
        else:
            result = editor.generate(instruction)

        state.current_image = result
        if state.original_image is None:
            state.original_image = result

        send_result(message.chat.id, result)
    except Exception as exc:  # Keep the bot alive after API/network errors.
        logger.exception("Image processing failed")
        bot.reply_to(message, friendly_error(exc))
    finally:
        if status_message is not None:
            try:
                bot.delete_message(message.chat.id, status_message.message_id)
            except Exception:
                pass
        state.lock.release()


def download_telegram_file(file_id: str) -> bytes:
    file_info = bot.get_file(file_id)
    return bot.download_file(file_info.file_path)


def handle_new_image(
    message: telebot.types.Message,
    raw_image: bytes,
) -> None:
    try:
        image_bytes = normalize_image(raw_image)
    except Exception as exc:
        bot.reply_to(message, friendly_error(exc))
        return

    state = get_state(message.chat.id)
    state.original_image = image_bytes
    state.current_image = image_bytes

    caption = (message.caption or "").strip()
    if caption:
        process_instruction(message, caption, image_bytes)
    else:
        bot.reply_to(
            message,
            "ছবি পেয়েছি ✅\nএখন লেখো ছবিটায় কী edit করতে চাও।",
        )


@bot.message_handler(commands=["start", "help"])
def start(message: telebot.types.Message) -> None:
    if reject_if_not_allowed(message):
        return
    bot.reply_to(message, START_TEXT)


@bot.message_handler(commands=["new"])
def new_photo(message: telebot.types.Message) -> None:
    if reject_if_not_allowed(message):
        return

    state = get_state(message.chat.id)
    state.original_image = None
    state.current_image = None
    bot.reply_to(message, "ঠিক আছে, আগের ছবি মুছে দিলাম। নতুন ছবি পাঠাও।")


@bot.message_handler(commands=["original"])
def original_photo(message: telebot.types.Message) -> None:
    if reject_if_not_allowed(message):
        return

    state = get_state(message.chat.id)
    if not state.original_image:
        bot.reply_to(message, "এখনো কোনো ছবি পাঠাওনি। আগে একটা ছবি পাঠাও।")
        return

    state.current_image = state.original_image
    bot.reply_to(
        message,
        "আসল ছবিতে ফিরে গেলাম। এখন নতুন edit-এর নির্দেশ লেখো।",
    )


@bot.message_handler(commands=["file"])
def send_file(message: telebot.types.Message) -> None:
    if reject_if_not_allowed(message):
        return

    state = get_state(message.chat.id)
    if not state.current_image:
        bot.reply_to(message, "এখনো কোনো ছবি নেই। আগে ছবি পাঠাও।")
        return

    image_file = io.BytesIO(state.current_image)
    image_file.name = "jova-photo-ai.png"
    bot.send_document(message.chat.id, image_file)


@bot.message_handler(content_types=["photo"])
def photo_message(message: telebot.types.Message) -> None:
    if reject_if_not_allowed(message):
        return

    try:
        largest_photo = message.photo[-1]
        raw_image = download_telegram_file(largest_photo.file_id)
    except Exception:
        logger.exception("Could not download Telegram photo")
        bot.reply_to(message, "ছবিটা download করতে পারলাম না। আবার পাঠাও।")
        return

    handle_new_image(message, raw_image)


@bot.message_handler(content_types=["document"])
def document_message(message: telebot.types.Message) -> None:
    if reject_if_not_allowed(message):
        return

    document = message.document
    mime_type = (document.mime_type or "").lower()
    if not mime_type.startswith("image/"):
        bot.reply_to(message, "শুধু ছবির file পাঠাও।")
        return

    try:
        raw_image = download_telegram_file(document.file_id)
    except Exception:
        logger.exception("Could not download Telegram document")
        bot.reply_to(message, "ছবির file-টা download করতে পারলাম না। আবার পাঠাও।")
        return

    handle_new_image(message, raw_image)


@bot.message_handler(content_types=["text"])
def text_message(message: telebot.types.Message) -> None:
    if reject_if_not_allowed(message):
        return

    instruction = (message.text or "").strip()
    if not instruction:
        return

    state = get_state(message.chat.id)
    process_instruction(message, instruction, state.current_image)


class HealthHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802 - required by BaseHTTPRequestHandler
        body = b"Jova Photo AI is running"
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args) -> None:
        return


def start_health_server() -> None:
    """Open Render's web port while Telegram polling runs in this process."""
    port_text = os.getenv("PORT", "").strip()
    if not port_text:
        return

    try:
        port = int(port_text)
    except ValueError:
        logger.warning("Ignoring invalid PORT value")
        return

    server = ThreadingHTTPServer(("0.0.0.0", port), HealthHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    logger.info("Health server listening on port %s", port)


def main() -> None:
    logger.info("Starting Jova Photo AI with model %s", GEMINI_IMAGE_MODEL)
    start_health_server()

    # Polling and webhook cannot run at the same time for one bot.
    try:
        bot.remove_webhook()
    except Exception:
        logger.exception("Could not remove existing webhook")

    bot.infinity_polling(
        timeout=30,
        long_polling_timeout=30,
        skip_pending=True,
    )


if __name__ == "__main__":
    main()
