# AWS deployment (S3 + RDS + EC2)

The code switches to AWS automatically when these environment variables are set (in `.env` on EC2):
`S3_BUCKET`, `AWS_REGION`, `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` (or an EC2 instance role) and
`DATABASE_URL=postgresql+psycopg2://USER:PASSWORD@ENDPOINT:5432/censor`. Without them it uses `storage/` + SQLite.
Use the free tier where possible and **stop the EC2 instance when idle**.

## 1. S3 bucket (media, frames, reports, manifests, certificates)
1. AWS console → S3 → *Create bucket* → name e.g. `censor-media-<yourname>`, region `ap-south-1`, keep *Block all public access* ON.
2. Folders are created automatically: `raw/ audio/ frames/ reports/ manifests/ certificates/`.

## 2. RDS PostgreSQL (metadata, segments, audit log, certificates)
1. RDS → *Create database* → PostgreSQL → **Free tier** template → `db.t4g.micro`, 20 GB.
2. Master user `censor_admin`, set a password; *Initial database name* `censor`.
3. Connectivity: same VPC as the EC2 instance, *Public access: No*; security group allows port 5432 **only from the EC2 security group**.
4. Tables are created on first start by SQLAlchemy (`src/storage/db.py`).

## 3. IAM
Create an IAM role `censor-ec2-role` with a policy allowing `s3:GetObject`, `s3:PutObject`, `s3:ListBucket`,
`s3:HeadBucket` on the bucket, and attach it to the EC2 instance (no access keys on the server).

## 4. EC2 (Streamlit app + models)
1. Launch instance: Ubuntu 24.04, `t3.large` for CPU inference (or `g4dn.xlarge` GPU for full-length movies), 40 GB gp3,
   security group: 22 from your IP, 8501 from anywhere (or put Nginx on 80/443).
2. On the instance:
   ```bash
   sudo apt update && sudo apt install -y python3-venv git ffmpeg
   git clone https://github.com/<user>/<repo>.git && cd <repo>
   python3 -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   nano .env        # GROQ_API_KEY, S3_BUCKET, AWS_REGION, DATABASE_URL, CERT_SECRET
   nohup streamlit run app.py --server.port 8501 --server.address 0.0.0.0 > app.log 2>&1 &
   ```
3. Open `http://<EC2-public-IP>:8501`. For a permanent service create a systemd unit running the same command.
4. GPU instance: install the CUDA build of torch and set `WHISPER_MODEL=large-v3` in `.env`.

## 5. Verify
*Overview* page shows **Object storage: AWS S3** and **Metadata DB: PostgreSQL (AWS RDS)**. Screen a sample movie and
check the S3 bucket (`raw/`, `manifests/`, `frames/`) and the `decisions` table in RDS.
