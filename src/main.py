"""Ponto de entrada principal do projeto gerador-smiles.

Uso rápido (loop evolutivo EHT/xTB, configuração padrão):
    python src/main.py

Flags disponíveis (repassadas ao loop evolutivo):
    --geracoes N        Número máximo de gerações (padrão: ilimitado)
    --sementes N        Sementes por torneio (padrão: 150)
    --k-torneio K       Disputantes por torneio (padrão: 3)
    --rotulo NOME       Sufixo no nome da pasta de saída
    --entrada CAMINHO   Parquet de entrada (padrão: data/banco_smiles_aromatizados.parquet)
    --saida PASTA       Pasta raiz de saída (padrão: data/geracoes_eht)
    --sem-graficos      Pula os gráficos matplotlib ao final

Para gerar a base de entrada (banco de anéis), use:
    python src/pipelines/pipeline.py
"""

import sys
from main_eht import executar_geracao_eht, _argumentos, CONFIG

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    executar_geracao_eht(**{**CONFIG, **_argumentos()})
