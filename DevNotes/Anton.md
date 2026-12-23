Issue:
1. No module named 'fastembed'
2. No docker and local support.
3. Docker Issues at the image building
Fixes:
1. pip install "qdrant-client[fastembed]
2. fixed the services/web.app.js with docker and local seperate variables and seperate methods for local and docker chats. i have set the local one active simple comment and un-comment the lines as necesary.  
3. By passing image build and directly using docker main containers for the tesks.

4. Ingestion failed locally (`[WinError 10061]`) because Qdrant server was not running via Docker.

Fixes (continued):
4. Updated `services/api/retrieval/retriever.py` and `services/ingest/qdrant_store.py` to support local disk Qdrant (`QdrantClient(path=qdrant_url)`) when `QDRANT_URL` is a local path (e.g. `./qdrant_storage`), while keeping the Docker `url=` support intact. Set `QDRANT_URL=./qdrant_storage` in `.env` for local runs.

5. `POST /v1/voice/query` returned `503 Service Unavailable` locally due to `HttpSttClient` timing out (`15s`) while `faster-whisper` lazy-loaded the `small` model on the first request, and `services/stt/main.py` hardcoding `.wav` temp file suffix for `query.webm`.
6. Added Virtual Face Mode toggle switch (voice-only STT -> RAG -> TTS avatar UI) per `Instructions.md`.

Fixes (continued):
5. Preloaded `WhisperModel` at `services/stt/main.py` startup (`lifespan`), preserved uploaded audio file extension (e.g. `.webm`), and increased `HttpSttClient` default timeout to `60.0s` in `shared/clients/stt.py`.
6. Documented Virtual Face Mode in `01-architecture.md` (§11) and implemented it using TDD (`tests/unit/test_virtual_face_ui.py`, `services/web/index.html`, `services/web/styles.css`, `services/web/app.js`).
