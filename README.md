# Mini MLOps Template

## Muc tieu

- Train local bang Python
- Log MLflow
- Save model vao `my_model/model.joblib`
- Save metadata vao `my_model/meta.json`
- Serve bang FastAPI
- Docker chi dung de chay API

## Thu muc

```text
requirements.txt
Dockerfile
docker-compose.yml
train.py
app.py
my_model/
```

## Cach hieu nhanh

- `train.py`: doc data, train model, log MLflow, save model
- `app.py`: load model, tao form HTML, predict
- Docker: chi chay FastAPI, khong train
- Ho tro 3 kieu de: CSV co san, dataset thu vien, du lieu nhap tay roi luu file
- MLflow UI mo bang `mlflow ui --backend-store-uri .\mlruns --port 5000`

## Demo nhanh khong can CSV

```powershell
py -3.10 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python train.py
dir my_model
docker-compose up --build
```

MLflow UI la tuy chon. Mo o terminal khac:

```powershell
mlflow ui --backend-store-uri .\mlruns --port 5000
```

Neu `docker-compose` khong co:

```powershell
docker compose up --build
```

Dataset thu vien khac:

```powershell
python train.py --dataset wine
python train.py --dataset breast_cancer
python train.py --dataset diabetes
python train.py --dataset digits
```

## Train voi CSV

Classification:

```powershell
python train.py --csv data.csv --target target_column
python train.py --csv data.csv --target target_column --task classification
```

Regression:

```powershell
python train.py --csv data.csv --target target_column --task regression
```

Clustering:

```powershell
python train.py --csv data.csv --task clustering
```

TXT / TSV / Excel:

```powershell
python train.py --csv data.txt --target target_column
python train.py --csv data.tsv --target target_column
python train.py --csv data.xlsx --target target_column
```

Nhap tay nhanh bang inline CSV:

```powershell
python train.py --inline "x1,x2,target
1,2,0
2,3,1" --target target
```

Nhap tay ngay trong code:

```python
MANUAL_DATA_TEXT = """
col1,col2,target
1,2,0
2,3,1
3,4,0
"""
MANUAL_TARGET = "target"
```

Sau do chay:

```powershell
python train.py
```

## Neu de cho data tren giay

Cach nhanh nhat:

1. Tao file `data.csv`
2. Dan du lieu vao file
3. Chay:

```powershell
python train.py --csv data.csv --target target_column
```

Neu can tao nhanh bang tay:

```powershell
notepad data.csv
```

Hoac PowerShell:

```powershell
@"
col1,col2,target
1,2,0
2,3,1
3,4,1
"@ | Set-Content data.csv
```

## CLI co san

```text
--csv or --file
--inline
--dataset iris/wine/breast_cancer/diabetes/digits
--target
--task auto/classification/regression/clustering
--model auto/logistic/randomforest/linear/tree/kmeans
```

## Mo app

```text
http://localhost:8000
http://localhost:8000/health
http://localhost:8000/predict?sepal_length=5.1&sepal_width=3.5&petal_length=1.4&petal_width=0.2
http://localhost:5000
```

## Lenh Windows day du

```powershell
cd C:\mlops_exam
py -3.10 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python train.py
dir my_model
docker --version
docker-compose --version
docker-compose up --build
```

MLflow UI mo o terminal khac neu can xem:

```powershell
mlflow ui --backend-store-uri .\mlruns --port 5000
```

## Fallback Docker Compose moi

```powershell
docker compose version
docker compose up --build
```

## Dung app

Compose cu:

```powershell
docker-compose down
```

Compose moi:

```powershell
docker compose down
```

## Loi thuong gap

- Thieu `my_model`: chay `python train.py`
- Khong mo duoc MLflow UI: chay `mlflow ui --backend-store-uri .\mlruns --port 5000`
- Python 3.12 gay loi MLflow UI: uu tien dung `py -3.10 -m venv .venv`
- Port 8000 bi chiem: doi `"8000:8000"` thanh `"8001:8000"`
- Docker daemon chua chay: mo Docker Desktop
- `docker-compose` khong nhan: dung `docker compose`
- Compose moi bao `version is obsolete`: chi la warning
- Sua code xong ma Docker chua doi: build lai voi `--build` hoac `--no-cache`

## Checklist

- `python train.py` chay thanh cong
- Co `my_model/model.joblib`
- Co `my_model/meta.json`
- `docker-compose up --build` hoac `docker compose up --build` chay duoc
- Mo duoc `localhost:8000`
- `/health` tra `status ok`
- `/predict` tra prediction
