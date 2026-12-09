# Base de Conhecimento do MBA (RAG Local em Docker)

Pipeline 100% open-source e local para ingestão, busca semântica e **RAG (Retrieval-Augmented Generation)** em **PDFs** e **transcrições de aulas** (`.pdf`, `.txt`, `.md`, `.vtt`, `.srt`), usando **Docker Compose**, **Qdrant**, **Ollama** (`bge-m3` + `qwen3.5:2b`) e **FastAPI**.

Para o mapeamento 1:1 com a arquitetura equivalente na AWS (S3 + Bedrock + Vector Store), veja [docs/architecture.md](docs/architecture.md).

![Arquitetura RAG Local — Base de Conhecimento MBA](docs/arquitetura-linkedin.jpg)

## Arquitetura e Recursos

- **Embeddings multilíngues (`bge-m3`, 1024 dimensões)** via Ollama, adequados para conteúdo em português com termos técnicos em inglês.
- **Banco vetorial Qdrant** com métrica de **similaridade de cosseno**, índices de metadados (`discipline`, `source_path`, `source_type`) e lookup rápido de disciplinas via `facet`.
- **Ingestão incremental com hash SHA-256**: evita reprocessar arquivos inalterados e suporta limpeza de removidos (`--prune`).
- **Parsing e higiene de dados**:
  - Suporte a `.pdf`, `.txt`, `.md`, `.vtt` e `.srt` preservando número de página ou timestamp inicial.
  - Remoção automática de avisos legais repetitivos e marcas d'água com padrão de CPF em PDFs antes da vetorização.
  - **Classificação automática de disciplina**: por subpasta (`data/raw/<disciplina>/`) ou pelo padrão de nome (`01 - Nome da Disciplina - Slides.pdf` / `Transcricao.txt`), além de detecção de documentos institucionais (`Contrato`, `Regimento`, `Manual`, `Ementa`, `Caderno`).
  - **Mount somente leitura (`:ro`)** da pasta de materiais e exclusão configurável de subpastas via `IGNORE_DIRS`.
- **RAG local com `qwen3.5:2b` + Query Router**:
  - Quando nenhuma disciplina é escolhida manualmente, um roteador em JSON (`temperature=0.0`, `think=False`) infere a disciplina provável e expande sinônimos da consulta antes de consultar o Qdrant — com **fallback automático** para busca global caso o filtro não retorne resultados.
  - Respostas ancoradas apenas nos trechos recuperados (`Top-K`), com citação explícita das fontes (`[1]`, `[2]`...).

## Estrutura de Pastas

Você pode organizar seus arquivos dentro de `data/raw/` (ou apontar `MBA_DATA_HOST_DIR` no `.env` para sua pasta existente de estudos):

```text
<pasta-das-notas>/
├── 01 - Fundamentos de Estatistica I - Slides.pdf
├── 01 - Fundamentos de Estatistica I - Transcricao.txt
├── Contrato do Curso.pdf
├── Materiais Complementares/   # Pode ser ignorado via IGNORE_DIRS
└── exemplo-financas/
    └── aula-01-valuation.txt
```

## Como Subir o Ambiente (Docker)

1. Crie seu arquivo `.env` a partir do modelo:

```powershell
Copy-Item .env.example .env
```

2. Ajuste no `.env`, se desejar:
   - `MBA_DATA_HOST_DIR`: caminho da sua pasta de PDFs/transcrições (montada como somente leitura `:ro` no container).
   - `IGNORE_DIRS`: pastas separadas por vírgula que devem ser ignoradas na ingestão (ex.: `Materiais Complementares`).
   - `CHUNK_SIZE` / `CHUNK_OVERLAP`: tamanho e sobreposição dos trechos (padrão `450` / `150`).

3. Suba os containers:

```powershell
docker compose up -d --build
```

Se o Docker Desktop estiver configurado com suporte à GPU NVIDIA:

```powershell
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build
```

4. Acompanhe o download automático do `bge-m3` (~1,2 GB) e baixe o modelo de geração (`qwen3.5:2b`) para o RAG:

```powershell
docker compose logs -f ollama-init
docker compose exec ollama ollama pull qwen3.5:2b
```

## Como Usar

### 1. Interface Web, API e Painel do Qdrant
- **Interface Web (Busca + Perguntar à IA + Ingestão)**: http://localhost:8000
- **Documentação Interativa da API (Swagger)**: http://localhost:8000/docs
- **Painel do Qdrant**: http://localhost:6333/dashboard

![Interface Web — Busca Semântica e RAG Local](docs/Captura%20de%20tela%202026-12-09%20093937.png)

### 2. Via CLI dentro do container

**Ingestão incremental** (indexa apenas arquivos novos ou modificados):
```powershell
docker compose exec app python -m src.cli ingest
```

**Ingestão incremental removendo arquivos apagados do disco**:
```powershell
docker compose exec app python -m src.cli ingest --prune
```

**Reindexação completa** (necessária ao alterar `CHUNK_SIZE`, `CHUNK_OVERLAP`, `EMBEDDING_MODEL` ou regras de limpeza em `src/parsers.py`):
```powershell
docker compose exec app python -m src.cli ingest --force --prune
```

**Busca semântica pura** (retorna trechos ordenados por score de cosseno):
```powershell
docker compose exec app python -m src.cli search "o que e centralidade em grafos" --discipline "Social Network Analysis"
```

**Pergunta com RAG local (`qwen3.5:2b`)**:
```powershell
# Com roteamento automático de disciplina + expansão de consulta
docker compose exec app python -m src.cli ask "o que e centralidade em grafo?"

# Desativando o roteador automático ou ativando o modo --think
docker compose exec app python -m src.cli ask "comparar grau e proximidade" --no-route
docker compose exec app python -m src.cli ask "explique centralidade" --discipline "Social Network Analysis" --think
```

**Diagnóstico dos serviços e coleção**:
```powershell
docker compose exec app python -m src.cli status
```

## Rodar Testes Unitários

```powershell
docker compose run --rm --no-deps -v "${PWD}/tests:/app/tests:ro" app pytest -v
```

## Privacidade e Segurança

- **Não exponha** as portas `8000` (API/UI), `6333` (Qdrant) ou `11434` (Ollama) diretamente para a internet pública — os serviços locais não possuem camada de autenticação. Para acesso remoto pessoal entre dispositivos, prefira uma VPN privada (como Tailscale).
- O arquivo [`.gitignore`](.gitignore) já mantém `.env`, `storage/` e notas privadas em `data/raw/` fora do controle de versão. Antes de publicar no GitHub, verifique com `git status` se nenhum arquivo pessoal foi incluído.

## Roadmap

- [x] Pipeline local em Docker (Qdrant + Ollama `bge-m3`) com ingestão incremental SHA-256
- [x] Limpeza de PDFs/legendas e classificação automática de disciplinas
- [x] Camada de RAG local (`qwen3.5:2b`) com Query Router + UI web
- [ ] Servidor **MCP (Model Context Protocol)** para conectar a base ao Antigravity e ao Claude
- [ ] Pipeline equivalente na **AWS** (Amazon S3 + Amazon Bedrock + Vector Store)
