import hashlib

import pandas as pd
import streamlit as st

from src.certification.certificate_pdf import verify_signature
from src.storage import db

st.title("📜 Certificates & verification")

with db.session() as s:
    certs = s.query(db.Certificate).order_by(db.Certificate.issued_at.desc()).all()
    movies = {m.id: m for m in s.query(db.Movie).all()}
if certs:
    st.dataframe(pd.DataFrame([{"certificate_id": c.id, "title": movies[c.movie_id].title if c.movie_id in movies else "",
                                "version": movies[c.movie_id].version if c.movie_id in movies else None,
                                "rating": c.rating, "issued_at": c.issued_at, "issued_by": c.issued_by,
                                "movie_sha256": c.movie_sha256[:16] + "...", "stored_at": c.pdf_location} for c in certs]),
                 hide_index=True, width="stretch")
else:
    st.info("No certificates issued yet (Review page → Issue certificate).")

st.subheader("Verify a certificate")
st.caption("Checks that (1) the certificate exists in the database, (2) the HMAC signature matches and "
           "(3) the movie file you have is byte-identical to the certified one (SHA-256).")
cid = st.text_input("Certificate ID (e.g. ACB-20261202-1A2B3C4D)")
up = st.file_uploader("Movie file to check (optional)", type=["mp4", "mov", "mkv", "avi"])
if st.button("Verify") and cid:
    c = db.get_certificate(cid.strip())
    if not c:
        st.error("Unknown certificate ID.")
    else:
        dec = [d for d in db.get_decisions(c.movie_id) if d.action.startswith("certificate:")]
        import json as _j

        sig = next((_j.loads(d.detail).get("signature") for d in dec if d.detail and cid in d.detail), None)
        ok_sig = bool(sig) and verify_signature(c.id, c.rating, c.movie_sha256, sig)
        st.write(f"Rating **{c.rating}**, issued {c.issued_at:%Y-%m-%d %H:%M} by {c.issued_by}")
        (st.success if ok_sig else st.error)(f"Signature {'valid' if ok_sig else 'INVALID'}")
        if up is not None:
            h = hashlib.sha256(up.getbuffer()).hexdigest()
            (st.success if h == c.movie_sha256 else st.error)(
                "File matches the certified movie" if h == c.movie_sha256 else "File differs from the certified movie")
