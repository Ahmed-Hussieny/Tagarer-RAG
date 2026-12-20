from fastapi import APIRouter

router = APIRouter()

from app.api import library, chat, export, intelligence, qa, search, upload, users, voice, wallet, workspaces

router.include_router(search.router)
router.include_router(qa.router)
router.include_router(upload.router)
router.include_router(wallet.router)
router.include_router(users.router)
router.include_router(voice.router)
router.include_router(intelligence.router)
router.include_router(workspaces.router)
router.include_router(chat.router)
router.include_router(export.router)

router.include_router(library.router)
