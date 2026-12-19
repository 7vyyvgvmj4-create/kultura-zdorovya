"""Telegram-бот на Claude: «Живиця» або «Консультант» (обирається змінною PERSONA).

Запуск:
    export TELEGRAM_BOT_TOKEN=...
    export ANTHROPIC_API_KEY=...
    export PERSONA=zhyvytsia        # або consultant
    export OWNER_CHAT_ID=...        # куди пересилати запитання «Особисто з Аллою»
    python bot.py
"""

from __future__ import annotations

import asyncio
import datetime as dt
import html
import json
import logging
import os
import re
from collections import defaultdict
from pathlib import Path

import anthropic
from telegram import (
    BotCommand,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    KeyboardButton,
    ReplyKeyboardMarkup,
    Update,
)
from telegram.constants import ChatAction, ParseMode
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

BASE_DIR = Path(__file__).resolve().parent

TELEGRAM_BOT_TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
PERSONA = os.environ.get("PERSONA", "zhyvytsia")
MODEL = os.environ.get("CLAUDE_MODEL", "claude-opus-5-5")
DAILY_LIMIT = int(os.environ.get("DAILY_LIMIT", "40"))
OWNER_CHAT_ID = int(os.environ["OWNER_CHAT_ID"]) if os.environ.get("OWNER_CHAT_ID") else None
ADMIN_IDS = {int(x) for x in os.environ.get("ADMIN_IDS", "").split(",") if x.strip()}
if OWNER_CHAT_ID:
    ADMIN_IDS.add(OWNER_CHAT_ID)

MAX_HISTORY_MESSAGES = 20  # скільки останніх повідомлень діалогу пам'ятати
TELEGRAM_LIMIT = 4000  # Telegram дозволяє до 4096 символів в одному повідомленні
USER_TAG = re.compile(r"#user(\d+)")

logging.basicConfig(
    format="%(asctime)s %(levelname)s %(name)s: %(message)s", level=logging.INFO
)
for _name in ("httpx", "httpx2"):
    logging.getLogger(_name).setLevel(logging.WARNING)
log = logging.getLogger("bot")

client = anthropic.AsyncAnthropic()  # бере ключ із ANTHROPIC_API_KEY

# ---------- Налаштування персонажа ----------

PERSONA_DIR = BASE_DIR / "personas" / PERSONA
CONFIG = json.loads((PERSONA_DIR / "config.json").read_text(encoding="utf-8"))
SYSTEM_PROMPT = (PERSONA_DIR / "system_prompt.md").read_text(encoding="utf-8")
MENU: dict[str, dict] = {item["label"]: item for item in CONFIG.get("menu") or []}
HANDOFF = CONFIG.get("handoff")


def load_knowledge() -> str:
    """Читає всі .md з папки knowledge/ (крім README і файлів, що починаються з '_')."""
    root = BASE_DIR / "knowledge"
    parts = []
    for path in sorted(root.rglob("*.md")):
        if path.name.startswith("_") or path.name == "README.md":
            continue
        rel = path.relative_to(root)
        parts.append(f'<document path="{rel}">\n{path.read_text(encoding="utf-8").strip()}\n</document>')
    if not parts:
        return "База знань поки порожня. Перевірених даних про склад продуктів FitLine немає."
    return "\n\n".join(parts)


KNOWLEDGE = load_knowledge()

# Інструкція і база знань не змінюються між запитами, тому кешуються
# (це суттєво здешевлює кожну відповідь).
SYSTEM_BLOCKS = [
    {"type": "text", "text": SYSTEM_PROMPT},
    {
        "type": "text",
        "text": "# База знань\n\n" + KNOWLEDGE,
        "cache_control": {"type": "ephemeral"},
    },
]


def build_keyboard() -> ReplyKeyboardMarkup | None:
    labels = list(MENU)
    if not labels:
        return None
    rows = [[KeyboardButton(labels[0])]]
    rows += [[KeyboardButton(x) for x in labels[i : i + 2]] for i in range(1, len(labels), 2)]
    return ReplyKeyboardMarkup(rows, resize_keyboard=True, is_persistent=True)


KEYBOARD = build_keyboard()


def build_welcome_links() -> InlineKeyboardMarkup | None:
    """Кнопки-посилання під привітанням (порожні url пропускаються)."""
    rows = [
        [InlineKeyboardButton(link["text"], url=link["url"])]
        for link in CONFIG.get("welcome_links") or []
        if link.get("url")
    ]
    return InlineKeyboardMarkup(rows) if rows else None


WELCOME_LINKS = build_welcome_links()

# ---------- Стан (у пам'яті; після перезапуску очищується) ----------

histories: dict[int, list[dict]] = defaultdict(list)
locks: dict[int, asyncio.Lock] = defaultdict(asyncio.Lock)
usage: dict[int, tuple[dt.date, int]] = {}
awaiting_handoff: set[int] = set()
anketa_state: dict[int, list[str]] = {}  # user_id -> відповіді
ANKETA = CONFIG.get("anketa")


def check_limit(user_id: int) -> bool:
    if user_id in ADMIN_IDS:
        return True
    today = dt.date.today()
    day, count = usage.get(user_id, (today, 0))
    if day != today:
        count = 0
    if count >= DAILY_LIMIT:
        return False
    usage[user_id] = (today, count + 1)
    return True


def split_message(text: str, limit: int = TELEGRAM_LIMIT) -> list[str]:
    chunks = []
    while len(text) > limit:
        cut = text.rfind("\n", 0, limit)
        if cut < limit // 2:
            cut = text.rfind(" ", 0, limit)
        if cut <= 0:
            cut = limit
        chunks.append(text[:cut].strip())
        text = text[cut:].strip()
    if text:
        chunks.append(text)
    return chunks


async def keep_typing(chat, stop: asyncio.Event) -> None:
    while not stop.is_set():
        try:
            await chat.send_action(ChatAction.TYPING)
        except Exception:  # індикатор друку не критичний
            pass
        try:
            await asyncio.wait_for(stop.wait(), timeout=4)
        except asyncio.TimeoutError:
            pass


# ---------- Claude ----------


async def ask_claude(history: list[dict]) -> str:
    response = await client.beta.messages.create(
        model=MODEL,
        max_tokens=16000,
        system=SYSTEM_BLOCKS,
        messages=history,
        thinking={"type": "adaptive"},
        output_config={"effort": "medium"},
        # Якщо модель відхилить запит через фільтри безпеки,
        # API автоматично повторить його на резервній моделі.
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )
    u = response.usage
    log.info(
        "tokens: in=%s cache_read=%s out=%s stop=%s",
        u.input_tokens, u.cache_read_input_tokens, u.output_tokens, response.stop_reason,
    )
    if response.stop_reason == "refusal":
        return (
            "Вибачте, на це запитання я не можу відповісти. "
            "Спробуйте сформулювати інакше або зверніться до фахівця."
        )
    text = "".join(b.text for b in response.content if b.type == "text").strip()
    if response.stop_reason == "max_tokens":
        text += "\n\n(Відповідь вийшла задовгою й обірвалася. Напишіть «продовж».)"
    return text or "Вибачте, не вдалося сформулювати відповідь. Спробуйте ще раз."


async def answer_with_claude(update: Update, text: str) -> None:
    chat = update.effective_chat
    if not check_limit(update.effective_user.id):
        await update.effective_message.reply_text(
            f"На сьогодні ліміт запитань ({DAILY_LIMIT}) вичерпано. Повертайтеся завтра!",
            reply_markup=KEYBOARD,
        )
        return

    async with locks[chat.id]:
        history = histories[chat.id]
        history.append({"role": "user", "content": text})

        stop = asyncio.Event()
        typing_task = asyncio.create_task(keep_typing(chat, stop))
        try:
            answer = await ask_claude(history)
        except anthropic.RateLimitError:
            history.pop()
            answer = "Зараз забагато запитів. Спробуйте, будь ласка, за хвилину."
        except anthropic.APIStatusError as e:
            history.pop()
            log.error("Claude API error %s: %s", e.status_code, e.message)
            answer = "Сталася технічна помилка. Спробуйте трохи пізніше."
        except anthropic.APIConnectionError:
            history.pop()
            log.exception("Connection error")
            answer = "Не вдалося з'єднатися з сервером. Спробуйте трохи пізніше."
        else:
            history.append({"role": "assistant", "content": answer})
            # Залишаємо лише останні повідомлення; історія має починатися з user.
            while len(history) > MAX_HISTORY_MESSAGES or (history and history[0]["role"] != "user"):
                history.pop(0)
        finally:
            stop.set()
            await typing_task

    for chunk in split_message(answer):
        await update.effective_message.reply_text(chunk, reply_markup=KEYBOARD)


# ---------- Передача запитань Аллі ----------


async def start_handoff(update: Update) -> None:
    if not OWNER_CHAT_ID:
        await update.effective_message.reply_text(HANDOFF["fallback"], reply_markup=KEYBOARD)
        return
    awaiting_handoff.add(update.effective_user.id)
    await update.effective_message.reply_text(HANDOFF["prompt"], reply_markup=KEYBOARD)


async def send_handoff(update: Update, context: ContextTypes.DEFAULT_TYPE, text: str) -> None:
    user = update.effective_user
    name = " ".join(x for x in (user.first_name, user.last_name) if x)
    username = f"@{user.username}" if user.username else "без юзернейму"
    header = (
        f"📩 Нове запитання для вас\n"
        f"Від: {name} ({username})\n"
        f"#user{user.id}\n\n"
        f"{text}\n\n"
        f"Щоб відповісти, зробіть «Відповісти» (reply) на це повідомлення."
    )
    for chunk in split_message(header):
        await context.bot.send_message(OWNER_CHAT_ID, chunk)
    await update.effective_message.reply_text(HANDOFF["sent"], reply_markup=KEYBOARD)


async def owner_reply(update: Update, context: ContextTypes.DEFAULT_TYPE) -> bool:
    """Алла відповідає (reply) на переслане запитання — надсилаємо відповідь людині."""
    msg = update.message
    replied = msg.reply_to_message
    if not replied or not replied.text:
        return False
    match = USER_TAG.search(replied.text)
    if not match:
        return False
    user_id = int(match.group(1))
    try:
        await context.bot.send_message(user_id, HANDOFF["reply_header"])
        await context.bot.copy_message(user_id, msg.chat_id, msg.message_id)
    except Exception as e:  # людина могла заблокувати бота
        log.warning("Cannot deliver owner reply to %s: %s", user_id, e)
        await msg.reply_text("❌ Не вдалося доставити: можливо, людина заблокувала бота.")
        return True
    await msg.reply_text("✅ Відповідь надіслано.")
    return True


# ---------- Обробники ----------


CARD_SETS: dict[str, dict] = CONFIG.get("card_sets") or {}
CARD_BUTTONS: list[dict] = CONFIG.get("card_buttons") or []


def card_keyboard(set_name: str, index: int) -> InlineKeyboardMarkup:
    rows = []
    if index + 1 < len(CARD_SETS[set_name]["cards"]):
        rows.append([InlineKeyboardButton("Далі ➡️", callback_data=f"card:{set_name}:{index + 1}")])
    for b in CARD_BUTTONS:
        if b.get("action") == "handoff":
            data = "handoff"
        elif b.get("start") in (CONFIG.get("start_params") or {}):
            data = f"start:{b['start']}"
        else:
            continue  # розділ ще не налаштовано
        rows.append([InlineKeyboardButton(b["text"], callback_data=data)])
    return InlineKeyboardMarkup(rows)


async def send_card(message, set_name: str, index: int) -> None:
    card_set = CARD_SETS[set_name]
    card = card_set["cards"][index]
    text = f"<b>{html.escape(card['title'])}</b>\n\n{html.escape(card['text'])}"
    await message.reply_text(
        text,
        parse_mode=ParseMode.HTML,
        reply_markup=card_keyboard(set_name, index),
        disable_web_page_preview=True,
    )
    if index + 1 == len(card_set["cards"]) and card_set.get("end"):
        await message.reply_text(card_set["end"], reply_markup=KEYBOARD)


async def on_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    await query.answer()
    data = query.data or ""
    if data.startswith("card:"):
        _, set_name, idx = data.split(":")
        if set_name in CARD_SETS and int(idx) < len(CARD_SETS[set_name]["cards"]):
            await send_card(query.message, set_name, int(idx))
    elif data.startswith("ank:") and ANKETA:
        _, step, opt = data.split(":")
        answers = anketa_state.get(update.effective_user.id)
        if answers is not None and len(answers) == int(step):
            option = ANKETA["questions"][int(step)]["options"][int(opt)]
            await query.edit_message_reply_markup(None)
            await query.message.reply_text(f"✓ {option}")
            await anketa_answer(update, context, option)
    elif data == "handoff" and HANDOFF:
        awaiting_handoff.discard(update.effective_user.id)
        await start_handoff(update)
    elif data.startswith("start:"):
        item = (CONFIG.get("start_params") or {}).get(data[6:])
        if item:
            await run_item(update, item)


# ---------- Анкета знайомства ----------


async def ask_anketa_question(message, user_id: int) -> None:
    step = len(anketa_state[user_id])
    q = ANKETA["questions"][step]
    markup = KEYBOARD
    if q.get("options"):
        markup = InlineKeyboardMarkup(
            [[InlineKeyboardButton(o, callback_data=f"ank:{step}:{i}")] for i, o in enumerate(q["options"])]
        )
    await message.reply_text(q["q"], reply_markup=markup)


async def start_anketa(update: Update) -> None:
    user_id = update.effective_user.id
    awaiting_handoff.discard(user_id)
    anketa_state[user_id] = []
    await update.effective_message.reply_text(ANKETA["intro"], reply_markup=KEYBOARD)
    await ask_anketa_question(update.effective_message, user_id)


async def anketa_answer(update: Update, context: ContextTypes.DEFAULT_TYPE, answer: str) -> None:
    user = update.effective_user
    answers = anketa_state[user.id]
    answers.append(answer)
    if len(answers) < len(ANKETA["questions"]):
        await ask_anketa_question(update.effective_message, user.id)
        return
    del anketa_state[user.id]
    if not OWNER_CHAT_ID:
        await update.effective_message.reply_text(ANKETA["done_no_owner"], reply_markup=KEYBOARD)
        return
    name = " ".join(x for x in (user.first_name, user.last_name) if x)
    username = f"@{user.username}" if user.username else "без юзернейму"
    lines = [f"📝 Нова анкета знайомства", f"Від: {name} ({username})", f"#user{user.id}", ""]
    for q, a in zip(ANKETA["questions"], answers):
        lines += [q["q"], f"➜ {a}", ""]
    lines.append("Щоб відповісти, зробіть «Відповісти» (reply) на це повідомлення.")
    for chunk in split_message("\n".join(lines)):
        await context.bot.send_message(OWNER_CHAT_ID, chunk)
    await update.effective_message.reply_text(ANKETA["done"], reply_markup=KEYBOARD)


async def run_item(update: Update, item: dict) -> None:
    """Виконує пункт меню або розділ з посилання (cards / reply / ask / handoff)."""
    if item.get("cards") in CARD_SETS:
        index = min(int(item.get("index", 0)), len(CARD_SETS[item["cards"]]["cards"]) - 1)
        await send_card(update.effective_message, item["cards"], index)
    elif item.get("action") == "handoff" and HANDOFF:
        await start_handoff(update)
    elif item.get("action") == "anketa" and ANKETA:
        await start_anketa(update)
    elif "reply" in item:
        for chunk in split_message(item["reply"]):
            await update.effective_message.reply_text(chunk, reply_markup=KEYBOARD)
    elif "ask" in item:
        await answer_with_claude(update, item["ask"])


async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    awaiting_handoff.discard(update.effective_user.id)
    anketa_state.pop(update.effective_user.id, None)
    # Посилання виду t.me/<бот>?start=<код> відкривають окремий розділ.
    param = context.args[0] if context.args else None
    section = (CONFIG.get("start_params") or {}).get(param) if param else None
    if section:
        await run_item(update, section)
        return
    histories.pop(update.effective_chat.id, None)
    if WELCOME_LINKS:
        # Telegram дозволяє одну клавіатуру на повідомлення: посилання під
        # привітанням, а меню розділів — окремим коротким повідомленням.
        await update.effective_message.reply_text(
            CONFIG["welcome"], reply_markup=WELCOME_LINKS, disable_web_page_preview=True
        )
        if KEYBOARD:
            await update.effective_message.reply_text(
                CONFIG.get("menu_hint", "Оберіть розділ у меню 👇"), reply_markup=KEYBOARD
            )
    else:
        await update.effective_message.reply_text(CONFIG["welcome"], reply_markup=KEYBOARD)


async def cmd_new(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    histories.pop(update.effective_chat.id, None)
    awaiting_handoff.discard(update.effective_user.id)
    anketa_state.pop(update.effective_user.id, None)
    await update.effective_message.reply_text(
        "Добре, починаємо нову розмову. Про що поговоримо?", reply_markup=KEYBOARD
    )


async def cmd_myid(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.effective_message.reply_text(f"Ваш Telegram ID: {update.effective_user.id}")


async def on_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    msg = update.message
    user_id = update.effective_user.id

    # Відповідь Алли на переслане запитання (будь-який тип повідомлення).
    if HANDOFF and OWNER_CHAT_ID and user_id == OWNER_CHAT_ID and await owner_reply(update, context):
        return

    text = (msg.text or "").strip()
    if not text:
        await msg.reply_text("Поки що я розумію лише текстові повідомлення.", reply_markup=KEYBOARD)
        return

    item = MENU.get(text)
    if item:
        awaiting_handoff.discard(user_id)
        anketa_state.pop(user_id, None)
        await run_item(update, item)
        return

    if user_id in anketa_state:
        await anketa_answer(update, context, text)
        return

    if user_id in awaiting_handoff:
        awaiting_handoff.discard(user_id)
        await send_handoff(update, context, text)
        return

    await answer_with_claude(update, text)


async def on_error(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    log.error("Unhandled error", exc_info=context.error)


async def post_init(app: Application) -> None:
    # Команди в синій кнопці «Меню» Telegram.
    await app.bot.set_my_commands(
        [BotCommand("start", "Головне меню"), BotCommand("new", "Почати нову розмову")]
    )


def main() -> None:
    log.info(
        "Persona: %s; model: %s; knowledge: %d chars; owner chat: %s",
        PERSONA, MODEL, len(KNOWLEDGE), OWNER_CHAT_ID or "не задано",
    )
    app = Application.builder().token(TELEGRAM_BOT_TOKEN).post_init(post_init).build()
    private = filters.ChatType.PRIVATE
    app.add_handler(CommandHandler("start", cmd_start, filters=private))
    app.add_handler(CommandHandler("new", cmd_new, filters=private))
    app.add_handler(CommandHandler("myid", cmd_myid, filters=private))
    app.add_handler(MessageHandler(private & ~filters.COMMAND, on_message))
    app.add_handler(CallbackQueryHandler(on_callback))
    app.add_error_handler(on_error)
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
