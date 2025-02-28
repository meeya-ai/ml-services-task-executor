from fastapi import FastAPI, Request

from fastapi.middleware.cors import CORSMiddleware

# Add CORS support for frontend integration
app = FastAPI()

origins = [
    "https://app.dev.meeya.ai",
    "http://localhost:3000"
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
