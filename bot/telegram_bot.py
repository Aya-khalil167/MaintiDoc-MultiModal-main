"""Étape 4 – Bot Telegram relié à l'API FastAPI.

Variables d'environnement (jamais dans le code ni sur GitHub) :
    TELEGRAM_BOT_TOKEN   jeton donné par @BotFather
    BOT_SERVICE_KEY      clé partagée avec l'API (la même que celle de l'API)
    API_URL              adresse de l'API (défaut http://127.0.0.1:8080)
Lancement :   python -m bot.telegram_bot
"""
import asyncio
import base64
import logging
import os

from dotenv import load_dotenv
import httpx
from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

from bot.commandes import ApiClient, traiter

COMMANDES = ["start", "help", "ask", "analyze", "history", "tickets", "create_ticket", "approve", "cancel"]
logging.basicConfig(level=logging.WARNING)          # journalisation minimale : jamais le contenu des messages
log = logging.getLogger("bot")
MAX_IMAGE = 5 * 1024 * 1024
load_dotenv()


def construire_api() -> ApiClient:
    http = httpx.Client(base_url=os.getenv("API_URL", "http://127.0.0.1:8080"), timeout=600)   # /ask peut durer plusieurs minutes avec un modèle local
    return ApiClient(http, os.environ["BOT_SERVICE_KEY"])


async def repondre(update: Update, context: ContextTypes.DEFAULT_TYPE):
    msg = update.effective_message
    texte = msg.text or msg.caption or ""
    commande, _, args = texte.partition(" ")
    commande = commande.lstrip("/").split("@")[0].lower()
    image = None
    if msg.photo:
        photo = await msg.photo[-1].get_file()
        if photo.file_size and photo.file_size > MAX_IMAGE:
            await msg.reply_text("Image trop volumineuse (5 Mo maximum).")
            return
        image = base64.b64encode(bytes(await photo.download_as_bytearray())).decode()
    if commande in ("ask", "analyze", "create_ticket"):   # commandes lentes (modèles locaux)
        await msg.reply_text("⏳ Traitement en cours, cela peut prendre quelques minutes…")
    try:
        reponse = await asyncio.to_thread(traiter, context.bot_data["api"], commande, args,
                                          update.effective_user.id, image)
    except Exception as e:                       # API arrêtée, délai dépassé, etc. : toujours répondre
        log.warning("erreur commande=%s : %s", commande, type(e).__name__)
        reponse = f"⚠️ Échec de la commande ({type(e).__name__}). Vérifiez que l'API est lancée, puis réessayez."
    log.info("commande=%s utilisateur_telegram=%s", commande, update.effective_user.id)
    await msg.reply_text(reponse[:4000])


def main():
    app = Application.builder().token(os.environ["TELEGRAM_BOT_TOKEN"]).build()
    app.bot_data["api"] = construire_api()
    app.add_handler(CommandHandler(COMMANDES, repondre))
    app.add_handler(MessageHandler(filters.PHOTO & filters.CaptionRegex(r"^/analyze"), repondre))
    print("Bot Telegram démarré (Ctrl+C pour arrêter)")
    app.run_polling()


if __name__ == "__main__":
    main()
