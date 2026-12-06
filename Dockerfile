FROM python:3.11-slim

WORKDIR /src

RUN python -m venv /opt/flower
ENV PATH="/opt/flower/bin:$PATH"

COPY requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY README.md ./README.md
COPY test.jpg ./test.jpg
COPY mo_hinh_phanloai_hoa.keras ./mo_hinh_phanloai_hoa.keras
COPY predict.py ./predict.py
COPY app.py ./app.py

CMD ["python", "app.py"]