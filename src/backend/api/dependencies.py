from fastapi import Request


async def get_chat_service(request: Request):
    return request.app.state.chat_service


async def get_execution_service(request: Request):
    return request.app.state.execution_service


async def get_ingestion_service(request: Request):
    return request.app.state.ingestion_service


async def get_reader_service(request: Request):
    return request.app.state.reader_service


async def get_transcription_service(request: Request):
    return request.app.state.transcription_service


async def get_speech_service(request: Request):
    return request.app.state.speech_service


async def get_memory_store(request: Request):
    return request.app.state.memory_store
