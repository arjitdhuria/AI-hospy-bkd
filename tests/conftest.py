"""Runs before any test module is imported: point every test at a temporary database and offline settings."""
import os
import tempfile

os.environ["DATABASE_URL"] = f"sqlite:///{tempfile.mkdtemp()}/test.db"
os.environ["OTP_MODE"] = "demo"
os.environ["OTP_RESEND_COOLDOWN_SECONDS"] = "0"
os.environ["OTP_MAX_PER_HOUR"] = "100"
os.environ["LLM_PROVIDER"] = "none"          # tests never call a paid/online LLM
os.environ["GOOGLE_MAPS_API_KEY"] = ""
