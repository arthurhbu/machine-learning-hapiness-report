from src.model_avaliation.models_final_avaliation import main as models_final_avaliation
from src.models.model_training import main as model_training


print("Iniciando o treinamento dos modelos...")
# model_training()

print("\nIniciando a avaliação dos modelos...")
models_final_avaliation()