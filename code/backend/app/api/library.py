"""The trusted admin uploads OCR text. Customer APIs expose only published metadata."""
import asyncio
from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile
from pydantic import BaseModel, Field, StrictBool
from app.api.deps import require_role
from app.core import library_store as store
from app.core.rate_limiter import limiter

router=APIRouter(tags=["library"])
admin=Depends(require_role("admin"))
writer=asyncio.Lock()

@router.get("/library",dependencies=[Depends(require_role("user"))])
@limiter.limit("90/minute")
async def browse(request:Request,q:str=Query("",max_length=160),offset:int=Query(0,ge=0)):
    return await asyncio.to_thread(store.catalog,q,offset,True)

@router.get("/admin/library",dependencies=[admin])
async def manage(q:str=Query("",max_length=160),offset:int=Query(0,ge=0)):
    return await asyncio.to_thread(store.catalog,q,offset,False)

@router.post("/admin/library/import",dependencies=[admin])
async def ingest(files:list[UploadFile]=File(...)):
    if not 1<=len(files)<=25:raise HTTPException(422,"Maximum 25 files per request")
    batch=[]
    size=0
    for f in files:
        data=await f.read(store.LIMIT+1)
        size+=len(data)
        if size>store.LIMIT:raise HTTPException(413,"Maximum 12 MiB per batch")
        batch.append((f.filename or "",data))
    async with writer:
        items=await asyncio.to_thread(store.ingest,batch)
    return {"items":items}

class Publication(BaseModel):
    id:str=Field(pattern=r"^(?:lib_[0-9a-f]{64}|all)$")
    revision:str=Field(pattern=r"^[0-9a-f]{32}$")
    published:StrictBool
    confirm_all:StrictBool=False

@router.post("/admin/library/visibility",dependencies=[admin])
async def change(payload:Publication):
    if payload.confirm_all!=(payload.id=="all"):raise HTTPException(422,"Explicit confirmation required")
    async with writer:
        n=await asyncio.to_thread(store.visibility,payload.id,payload.published,payload.revision,payload.confirm_all)
    if n is None:raise HTTPException(409,"Library changed. Review again.")
    return dict(changed=n)

