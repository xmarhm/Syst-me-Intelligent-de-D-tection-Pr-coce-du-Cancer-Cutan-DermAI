import logging
from logging.handlers import RotatingFileHandler
from datetime import datetime
import os

# ==============================
# Configuration
# ==============================
LOG_FILE = "admin_logs.log"

# Créer le fichier s'il n'existe pas
if not os.path.exists(LOG_FILE):
    open(LOG_FILE, "a", encoding="utf-8").close()

# Handler avec rotation (évite fichier trop lourd)
handler = RotatingFileHandler(
    LOG_FILE,
    maxBytes=2_000_000,   # 2 MB
    backupCount=3,
    encoding="utf-8"
)

# Format lisible (date FR, niveau clair)
formatter = logging.Formatter(
    fmt="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)

handler.setFormatter(formatter)

logger = logging.getLogger("ADMIN_LOGGER")
logger.setLevel(logging.INFO)
logger.addHandler(handler)
logger.propagate = False

# ==============================
# Fonctions utilitaires
# ==============================
def log_info(message: str):
    logger.info(message)

def log_error(message: str):
    logger.error(message)
