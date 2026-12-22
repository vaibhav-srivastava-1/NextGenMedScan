FROM python:3.10-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt waitress
COPY . .
EXPOSE 5001
CMD ["waitress-serve", "--listen=0.0.0.0:5001", "wsgi:app"]
