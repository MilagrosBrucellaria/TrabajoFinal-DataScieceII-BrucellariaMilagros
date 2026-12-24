"""Ejecuta la ingesta, transformación, persistencia y entrenamiento."""
from src.pipeline import main as preparar
from src.train import main as entrenar

if __name__ == '__main__':
    preparar()
    entrenar()
