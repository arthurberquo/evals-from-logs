# Lab: evals a partir de logs

## 1. Previsão (antes de rodar)

São 100 casos de teste para um log de 900 mensagens e 77 assuntos.

| # | pergunta | meu palpite | por quê |
|---|---|---|---|
| 1 | Que porcentagem dos assuntos uma amostra aleatória cobre? E a seleção por clusters? | | |
| 2 | Uma versão que quebra 8 dos 77 assuntos: em quantas de 40 vezes cada conjunto a bloqueia? | | |
| 3 | Cobrir mais assuntos basta para bloquear mais versões ruins? | | |

## 2. Mão na massa

| ordem | função | arquivo | teste |
|---|---|---|---|
| 1 | `allocate_budget` | `src/evals_from_logs/selection.py` | `uv run pytest tests/test_selection.py` |
| 2 | `sign_test` | `src/evals_from_logs/gate.py` | `uv run pytest tests/test_gate.py` |

## 3. Experimento

`uv run python -m evaluation.selection`

## 4. Previsão x realidade

| # | palpite | real | o que eu não tinha considerado |
|---|---|---|---|
| 1 | | | |
| 2 | | | |
| 3 | | | |

## 5. Explique com suas palavras

- Por que só os casos em que as versões discordam entram no teste?
- O que se perde ao dar um caso para cada cluster, por menor que seja?
