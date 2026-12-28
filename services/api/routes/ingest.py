"""Admin ingestion and document purge routes."""

import logging
import uuid

from fastapi import APIRouter, BackgroundTasks, Header, Request

from services.ingest.jobs import IngestJobStore
from services.ingest.publisher import run_ingest_job
from shared.errors import AppError
from shared.schemas import IngestAccepted, IngestJob, IngestRequest, PurgeResponse

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/v1", tags=["ingest"])
_JOB_STORE = IngestJobStore()


def _require_admin(request: Request, x_admin_key: str | None) -> None:
    expected = request.app.state.container.settings.admin_api_key
    if not x_admin_key or x_admin_key != expected:
        raise AppError(status_code=401, code="unauthorized", message="Invalid or missing admin API key.")


@router.post("/ingest", response_model=IngestAccepted, status_code=202)
async def start_ingest(
    body: IngestRequest,
    request: Request,
    background_tasks: BackgroundTasks,
    x_admin_key: str | None = Header(default=None),
) -> IngestAccepted:
    _require_admin(request, x_admin_key)
    job_id = str(uuid.uuid4())
    _JOB_STORE.create(job_id)
    container = request.app.state.container
    background_tasks.add_task(
        run_ingest_job,
        job_id=job_id,
        job_store=_JOB_STORE,
        manifest_path=body.manifest_path,
        docs_dir=body.docs_dir,
        doc_ids=body.doc_ids,
        settings=container.settings,
        embedder=container.embedder,
    )
    return IngestAccepted(job_id=job_id)


@router.get("/ingest/jobs/{job_id}", response_model=IngestJob)
async def get_ingest_job(
    job_id: str,
    request: Request,
    x_admin_key: str | None = Header(default=None),
) -> IngestJob:
    _require_admin(request, x_admin_key)
    job = _JOB_STORE.get(job_id)
    if not job:
        raise AppError(status_code=404, code="job_not_found", message=f"Ingest job {job_id} not found.")
    return job


@router.delete("/documents/{doc_id}", response_model=PurgeResponse)
async def purge_document(
    doc_id: str,
    request: Request,
    x_admin_key: str | None = Header(default=None),
) -> PurgeResponse:
    _require_admin(request, x_admin_key)
    from services.ingest.qdrant_store import QdrantKnowledgeStore

    settings = request.app.state.container.settings
    try:
        store = QdrantKnowledgeStore(settings.qdrant_url, settings.qdrant_collection, settings.embed_dim)
        purged = store.purge_doc(doc_id)
    except Exception as exc:
        logger.warning("Document purge failed for %s: %s", doc_id, exc)
        raise AppError(
            status_code=503,
            code="qdrant_unavailable",
            message="Knowledge store is currently unavailable. Please retry shortly.",
        ) from exc
    return PurgeResponse(purged=purged)
