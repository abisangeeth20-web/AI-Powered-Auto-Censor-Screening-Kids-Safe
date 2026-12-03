"""Digital certificate PDF (ReportLab) with tamper check.

The certificate binds the rating to the exact movie file: it prints the file's
SHA-256 and an HMAC-SHA256 signature of (certificate id | rating | sha256)
made with CERT_SECRET. A QR code carries the same payload for verification.
"""
from __future__ import annotations

import hashlib
import hmac
import io
import json
import os
import uuid
from datetime import datetime, timezone

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas

from src.config import _secret
from src.utils import fmt_ts

CERT_SECRET = (_secret("CERT_SECRET") or "dev-secret-change-me").encode()
RATING_COLORS = {"U": "#1b8a3a", "UA": "#d48a00", "A": "#c0262d"}
RATING_TEXT = {"U": "Unrestricted public exhibition", "UA": "Parental guidance for children below 12/13/16",
               "A": "Restricted to adults (18+)"}


def sign(cert_id: str, rating: str, sha256: str) -> str:
    return hmac.new(CERT_SECRET, f"{cert_id}|{rating}|{sha256}".encode(), hashlib.sha256).hexdigest()


def verify_signature(cert_id: str, rating: str, sha256: str, signature: str) -> bool:
    return hmac.compare_digest(sign(cert_id, rating, sha256), signature)


def new_cert_id() -> str:
    return f"ACB-{datetime.now(timezone.utc):%Y%m%d}-{uuid.uuid4().hex[:8].upper()}"


def build_certificate_pdf(cert_id: str, title: str, rating: str, sha256: str, duration: float, version: int,
                          issued_by: str, summary_lines: list[str]) -> tuple[bytes, str]:
    import qrcode

    signature = sign(cert_id, rating, sha256)
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    W, H = A4
    col = colors.HexColor(RATING_COLORS.get(rating, "#333333"))

    c.setStrokeColor(col)
    c.setLineWidth(4)
    c.rect(12 * mm, 12 * mm, W - 24 * mm, H - 24 * mm)
    c.setFont("Helvetica-Bold", 20)
    c.drawCentredString(W / 2, H - 35 * mm, "AI AUTO CENSOR BOARD")
    c.setFont("Helvetica", 11)
    c.drawCentredString(W / 2, H - 42 * mm, "Digital Certificate of Content Rating (AI-assisted screening)")

    c.setFillColor(col)
    c.circle(W / 2, H - 80 * mm, 26 * mm, fill=1, stroke=0)
    c.setFillColor(colors.white)
    c.setFont("Helvetica-Bold", 44 if len(rating) <= 2 else 30)
    c.drawCentredString(W / 2, H - 87 * mm, rating)
    c.setFillColor(colors.black)
    c.setFont("Helvetica-Oblique", 11)
    c.drawCentredString(W / 2, H - 112 * mm, RATING_TEXT.get(rating, ""))

    y = H - 128 * mm
    rows = [("Title", title), ("Certificate ID", cert_id), ("Version", f"v{version}"),
            ("Runtime", fmt_ts(duration)), ("Issued (UTC)", datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")),
            ("Issued by", issued_by), ("File SHA-256", sha256[:32]), ("", sha256[32:]),
            ("Signature", signature[:32]), ("", signature[32:])]
    for k, v in rows:
        c.setFont("Helvetica-Bold", 10)
        c.drawString(25 * mm, y, k)
        c.setFont("Courier" if k in ("File SHA-256", "Signature", "") else "Helvetica", 10)
        c.drawString(60 * mm, y, str(v))
        y -= 6.5 * mm

    y -= 3 * mm
    c.setFont("Helvetica-Bold", 11)
    c.drawString(25 * mm, y, "Screening summary")
    c.setFont("Helvetica", 9)
    for line in summary_lines[:14]:
        y -= 5.2 * mm
        c.drawString(28 * mm, y, f"- {line}"[:110])

    payload = json.dumps({"id": cert_id, "rating": rating, "sha256": sha256, "sig": signature[:16]})
    img = qrcode.make(payload)
    qbuf = io.BytesIO()
    img.save(qbuf, format="PNG")
    qbuf.seek(0)
    from reportlab.lib.utils import ImageReader

    c.drawImage(ImageReader(qbuf), W - 62 * mm, 20 * mm, 42 * mm, 42 * mm)
    c.setFont("Helvetica", 7)
    c.drawString(25 * mm, 22 * mm, "Verify: re-hash the movie file (SHA-256) and check the signature on the Certificates page.")
    c.drawString(25 * mm, 18 * mm, "AI recommendation reviewed by a censor officer. Student project - not a legal CBFC certificate.")
    c.showPage()
    c.save()
    return buf.getvalue(), signature
