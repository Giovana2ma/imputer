# GPImputer — Imputação de Dados Faltantes com Programação Genética

Sistema de imputação de dados faltantes baseado em **Programação Genética (GP)** utilizando a biblioteca **DEAP** (com suporte opcional a aceleração em GPU via **PyTorch/CUDA**). O `GPImputer` evolui árvores de expressão por feature para combinar múltiplos métodos de imputação base (Mean, Median, Mode, KNN, MICE, MissForest e SVD), otimizando diretamente métricas de classificação (ex.: `f1_classifier`) ou erro de reconstrução (RMSE/NRMSE).

---

## Estrutura do Projeto

```text
pocii/
├── config/                          # Arquivos de configuração YAML
│   ├── classifiers_config.yaml      # Configurações dos classificadores avaliados
│   ├── datasets_config.yaml         # Datasets UCI e regras de binarização
│   ├── gp_config_classifier.yaml    # Hiperparâmetros do GP, operadores e fitness
│   └── optuna_config.yaml           # Espaços de busca do Optuna para imputadores base
├── data/                            # Carregamento e injeção de missingness
│   ├── __init__.py
│   ├── dataset_loader.py            # Pré-processamento e carregamento de datasets UCI
│   └── missingness.py               # Geração de padrões MCAR, MAR e MNAR
├── imputers/                        # Wrappers de imputadores base
│   ├── __init__.py
│   ├── base.py                      # Interface base (fit, transform, fit_transform)
│   ├── simple.py                    # Mean, Median, Mode
│   ├── knn_imputer.py               # K-Nearest Neighbors
│   ├── mice_imputer.py              # MICE (IterativeImputer)
│   ├── missforest_imputer.py        # MissForest (Random Forest iterativo)
│   ├── svd_imputer.py               # Decomposição SVD
│   └── categorical_imputers.py      # Suporte a atributos categóricos
├── gp/                              # Núcleo de Programação Genética
│   ├── __init__.py
│   ├── gp_imputer.py                # Classe principal GPImputer (modelo de ilhas, batching, CUDA)
│   ├── primitives.py                # Conjunto de funções e terminais DEAP
│   ├── operators.py                 # Operadores aritméticos protegidos e majority_vote
│   ├── fitness.py                   # Funções de fitness (f1_classifier, RMSE, NRMSE, etc.)
│   └── utils.py                     # Utilitários do módulo GP
├── evaluation/                      # Métricas, testes estatísticos e visualização
│   ├── __init__.py
│   ├── metrics.py                   # RMSE, MAE, NRMSE, R², F1
│   ├── statistical_tests.py         # Friedman, Wilcoxon, Nemenyi
│   └── visualization.py             # Funções auxiliares de plotagem
├── experiments/                     # Scripts executáveis dos experimentos
│   ├── __init__.py
│   ├── gp_seed_experiment.py        # Experimento principal do GP com múltiplas seeds
│   ├── optimize_gp_params.py        # Otimização de hiperparâmetros do GP via Optuna
│   ├── optuna_optimization.py       # Otimização dos imputadores base via Optuna
│   ├── classifier_selection.py      # Comparação de classificadores (F1 vs. tempo)
│   ├── evaluate_imputers.py         # Avaliação rápida de imputadores simples
│   └── utils.py                     # Leitura/escrita de resultados e programas GP
├── analysis/                        # Scripts de análise, métricas de teste, gráficos e tabelas LaTeX
│   ├── calculate_test_f1.py         # Cálculo de F1 no conjunto de teste
│   ├── calculate_test_rmse.py       # Cálculo de RMSE do GP no conjunto de teste
│   ├── calculate_baselines_test_rmse.py # Cálculo de RMSE dos baselines no teste
│   ├── analyze_f1_significance.py   # Testes estatísticos de significância (Friedman/Wilcoxon)
│   ├── generate_latex_table_final.py# Geração de tabelas LaTeX comparativas
│   ├── plot_gp_evolution.py         # Curvas de evolução do GP
│   └── ...                          # Demais scripts de análise e visualização
├── download_datasets.py             # Download automático dos datasets UCI para datasets/
├── requirements.txt                 # Dependências Python
├── .gitignore                       # Exclusão de resultados, logs, datasets e saídas geradas
└── README.md
```

---

## Instalação

### 1. Clonar o repositório e criar ambiente virtual

```bash
git clone https://github.com/Giovana2ma/GPImputer.git
cd GPImputer
python3 -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows
```

### 2. Instalar dependências

```bash
pip install -r requirements.txt
```

> **Nota sobre GPU (CUDA):** O `GPImputer` utiliza PyTorch quando `device: "cuda"` está configurado em `config/gp_config_classifier.yaml`. Caso deseje usar GPU, instale o `torch` compatível com sua versão do CUDA (ou altere `device: "cpu"` para rodar em CPU). Para scripts de análise que usam `adjustText`, instale também `pip install adjustText` se necessário.

---

## Preparação dos Dados

Os datasets utilizados são obtidos do **UCI Machine Learning Repository** (via `ucimlrepo`) e configurados em `config/datasets_config.yaml`.

Para baixar todos os datasets habilitados para a pasta `datasets/`:

```bash
python download_datasets.py
```

Para habilitar ou desabilitar datasets específicos, edite `config/datasets_config.yaml`.

---

## Configuração

Os principais arquivos de configuração ficam em `config/`:

- **`config/datasets_config.yaml`**: Define os datasets UCI (IDs, nomes e regra de binarização do alvo).
- **`config/gp_config_classifier.yaml`**: Configura o `GPImputer`:
  - `device`: `"cuda"` ou `"cpu"`
  - `population`: tamanho da população, gerações e elitismo
  - `tree`: `max_depth`, `max_size`, `init_method`
  - `evolution`: taxas de crossover/mutação, `selection_method` (`double_tournament`, `tournament`, `epsilon_lexicase`), modelo de ilhas (`island_model`)
  - `fitness`: métrica (`"f1_classifier"`, `"rmse"`, `"nrmse"`), `parsimony_coefficient` e classificador usado na avaliação
  - `functions` / `terminals`: operadores protegidos (`+`, `-`, `*`, `/`, `min`, `max`, `avg`, `step`) e imputadores base (`imp_mean`, `imp_median`, `imp_knn`, `imp_mice`, `imp_missforest`, `imp_svd`)
  - `categorical`: configuração de imputação categórica (`majority_vote`)
- **`config/optuna_config.yaml`**: Define os espaços de busca do Optuna para os imputadores base (KNN, MICE, MissForest, SVD), mecanismo de missingness (`MCAR`, `MAR`, `MNAR`) e taxas (`[0.1, 0.2, 0.3]`).
- **`config/classifiers_config.yaml`**: Define os classificadores usados na etapa de seleção de classificador.

---

## Como Executar

Execute todos os comandos a partir da raiz do repositório.

### 1. Otimizar hiperparâmetros dos imputadores base (Optuna)

```bash
python experiments/optuna_optimization.py --config config/optuna_config.yaml
```

### 2. Otimizar hiperparâmetros do GP (Optuna)

```bash
python experiments/optimize_gp_params.py --config config/gp_config_classifier.yaml
```

Argumentos opcionais:
- `--dataset <nome>`: executa apenas para um dataset específico
- `--ratio <float>`: executa para uma taxa de missing específica (ex.: `0.1`)
- `--trials <int>`: sobrescreve o número de trials do config

### 3. Executar o experimento principal do GP (múltiplas seeds)

```bash
python experiments/gp_seed_experiment.py \
    --config config/gp_config_classifier.yaml \
    --seeds 42 43 44 45 46
```

Argumentos opcionais:
- `--dataset <nome>`: dataset específico (se omitido, roda todos os configurados)
- `--missing-ratio <float>`: taxa de missing específica (se omitido, usa `0.1`, `0.2`, `0.3`)

### 4. Seleção de classificador e avaliação rápida de imputadores

```bash
python experiments/classifier_selection.py
python experiments/evaluate_imputers.py --inject-missingness 0.1
```

### 5. Scripts de análise (`analysis/`)

Após gerar os resultados dos experimentos em `results/`, os scripts em `analysis/` permitem calcular métricas finais no conjunto de teste, rodar testes estatísticos e gerar gráficos e tabelas LaTeX:

```bash
python analysis/calculate_test_f1.py
python analysis/calculate_test_rmse.py
python analysis/calculate_baselines_test_rmse.py
python analysis/analyze_f1_significance.py
python analysis/generate_latex_table_final.py
```

---

## Arquivos Ignorados no Versionamento

Conforme definido no `.gitignore`, resultados de execução, logs, datasets baixados, gráficos gerados, tabelas `.tex`, arquivos `.csv`, pickles (`.pkl`) e notebooks de análise exploratória (`*.ipynb`) **não** são enviados ao GitHub, mantendo o repositório limpo apenas com código-fonte e configurações.
