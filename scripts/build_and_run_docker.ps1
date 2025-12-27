param(
    [string]$Tag = "credit-default-api"
)

docker build -t $Tag .
docker run --rm -p 8000:8000 -e MODEL_PATH=models/credit_default_model.pkl $Tag
