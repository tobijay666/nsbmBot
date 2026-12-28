"""In-memory ingest job state tracker."""

from datetime import UTC, datetime

from shared.schemas import IngestJob


class IngestJobStore:
    def __init__(self) -> None:
        self._jobs: dict[str, IngestJob] = {}

    def create(self, job_id: str) -> IngestJob:
        job = IngestJob(job_id=job_id, status="queued")
        self._jobs[job_id] = job
        return job

    def get(self, job_id: str) -> IngestJob | None:
        return self._jobs.get(job_id)

    def update(
        self,
        job_id: str,
        *,
        status: str | None = None,
        docs_processed: int | None = None,
        chunks_upserted: int | None = None,
        error: str | None = None,
    ) -> IngestJob | None:
        job = self._jobs.get(job_id)
        if not job:
            return None
        data = job.model_dump()
        if status is not None:
            data["status"] = status
        if docs_processed is not None:
            data["docs_processed"] = docs_processed
        if chunks_upserted is not None:
            data["chunks_upserted"] = chunks_upserted
        if error is not None:
            data["error"] = error
        data["updated_at"] = datetime.now(UTC)
        updated = IngestJob.model_validate(data)
        self._jobs[job_id] = updated
        return updated
